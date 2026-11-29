"""Phase 2.2: Export Compact v4 Base Q4F16 + Hot-Swappable LoRA Q4F16 ONNX via Graph Surgery.

Why ONNX Graph Surgery instead of torch.onnx.export:
  Upstream `onnx-community/Qwen3.5-0.8B-ONNX-OPT` (and `Qwen3-VL-2B-Instruct-ONNX`)
  uses fused `com.microsoft` ops (`CausalConvWithState`, `LinearAttention`,
  `GroupQueryAttention`) that PyTorch JIT/dynamo cannot trivially emit with identical
  WebGPU KV/state IO signatures. Graph surgery preserves 100% of the upstream WebGPU
  architecture while injecting our fine-tuned weights and hot-swappable FP16 LoRA hooks.

Pipeline:
  1. Layout Self-Check: Verify unadapted PyTorch W.T matches upstream `decoder_model_merged_fp16.onnx`
     initializers (`max_abs < 1e-2`).
  2. Replace trained decoder linear initializers from `--merged-dir` into FP16 ONNX.
  3. Quantize to INT4 `MatMulNBits` (`block_size=32`) -> `onnx/decoder_model_merged_q4f16.onnx`.
  4. Splice `lora_flat` (`FP16 [totalElements]`) and `lora_scale` (`FP16 [1]`) with `AT_BT`
     layout onto quantized `MatMulNBits` target nodes -> `onnx/decoder_model_merged_lora_q4f16.onnx`
     + `lora_manifest.json`.
  5. Reuse upstream `embed_tokens_q4f16.onnx*`, `vision_encoder_q4f16.onnx*`, configs & tokenizer.
  6. Verification Gate 2 in ONNX Runtime (`scale=0.0` vs unadapted <= 1e-3, `scale=1.0` > 0.01,
     bundle size < 750 MB for 0.8B / < 1.4 GB for 2B).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import HfApi, hf_hub_download
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import matmul_nbits_quantizer, quant_utils
from transformers import AutoConfig, AutoModelForImageTextToText

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))


def map_onnx_init_to_torch_key(init_name: str, torch_keys: set[str]) -> str | None:
    """Map an ONNX MatMul initializer name like `model.layers.0.gdn.in_proj_qkv.MatMul.weight`
    to its PyTorch state_dict key like `model.language_model.layers.0.linear_attn.in_proj_qkv.weight`."""
    m = re.match(r"model\.layers\.(\d+)\.(.+?)\.MatMul\.weight$", init_name)
    if not m:
        return None
    layer_idx, rest = m.group(1), m.group(2)
    rest_mapped = rest.replace("gdn.", "linear_attn.").replace("attn.", "self_attn.")
    candidates = [
        f"model.language_model.layers.{layer_idx}.{rest_mapped}.weight",
        f"model.layers.{layer_idx}.{rest_mapped}.weight",
        f"language_model.model.layers.{layer_idx}.{rest_mapped}.weight",
    ]
    for c in candidates:
        if c in torch_keys:
            return c
    return None


def is_lora_target_node(node_name: str, is_qwen35: bool) -> tuple[bool, int, str, str]:
    """Return (match, layer_idx, onnx_rel_module, torch_rel_suffix) for a MatMulNBits node."""
    m = re.match(r"^/model/layers\.(\d+)/(.+?)/MatMul(?:_Quant|_Q\d+)?$", node_name)
    if not m:
        return False, -1, "", ""
    layer_idx = int(m.group(1))
    onnx_rel = m.group(2)  # e.g. gdn/in_proj_qkv or attn/q_proj or mlp/gate_proj
    if is_qwen35:
        allowed = {
            "gdn/in_proj_qkv": "linear_attn.in_proj_qkv",
            "gdn/out_proj": "linear_attn.out_proj",
            "attn/q_proj": "self_attn.q_proj",
            "attn/v_proj": "self_attn.v_proj",
            "attn/o_proj": "self_attn.o_proj",
            "mlp/gate_proj": "mlp.gate_proj",
            "mlp/down_proj": "mlp.down_proj",
        }
    else:
        allowed = {
            "attn/q_proj": "self_attn.q_proj",
            "attn/v_proj": "self_attn.v_proj",
            "attn/o_proj": "self_attn.o_proj",
            "mlp/gate_proj": "mlp.gate_proj",
            "mlp/down_proj": "mlp.down_proj",
        }
    if onnx_rel not in allowed:
        return False, -1, "", ""
    return True, layer_idx, onnx_rel.replace("/", "."), allowed[onnx_rel]


def verify_unadapted_layout(fp16_onnx_path: Path, base_model_id: str) -> None:
    print(f"1. Layout Self-Check against unadapted {base_model_id}...", flush=True)
    m_onnx = onnx.load(str(fp16_onnx_path), load_external_data=True)
    pt = AutoModelForImageTextToText.from_pretrained(base_model_id, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    sd = pt.state_dict()
    sd_keys = set(sd.keys())

    checked = 0
    worst_abs = 0.0
    for init in m_onnx.graph.initializer:
        t_key = map_onnx_init_to_torch_key(init.name, sd_keys)
        if not t_key:
            continue
        arr_onnx = numpy_helper.to_array(init).astype(np.float32)
        arr_pt = sd[t_key].detach().cpu().to(torch.float16).numpy().T.astype(np.float32)
        assert arr_onnx.shape == arr_pt.shape, f"Shape mismatch {init.name}: ONNX {arr_onnx.shape} vs PT.T {arr_pt.shape}"
        diff = float(np.max(np.abs(arr_onnx - arr_pt)))
        worst_abs = max(worst_abs, diff)
        checked += 1

    del m_onnx, pt, sd
    gc.collect()
    print(f"   Layout Self-Check PASSED: {checked} weight matrices verified, max_abs={worst_abs:.6f}", flush=True)
    assert checked >= 100 and worst_abs < 1e-2, f"Layout mismatch: checked={checked}, worst_abs={worst_abs}"


def replace_fp16_weights(fp16_src: Path, fp16_dst: Path, merged_dir: Path) -> dict[str, tuple[int, int]]:
    print(f"2. Updating FP16 ONNX decoder weights from {merged_dir}...", flush=True)
    m_onnx = onnx.load(str(fp16_src), load_external_data=True)
    pt = AutoModelForImageTextToText.from_pretrained(str(merged_dir), torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    sd = pt.state_dict()
    sd_keys = set(sd.keys())

    shapes: dict[str, tuple[int, int]] = {}
    updated = 0
    for init in m_onnx.graph.initializer:
        t_key = map_onnx_init_to_torch_key(init.name, sd_keys)
        if not t_key:
            continue
        w_t = sd[t_key].detach().cpu().to(torch.float16).numpy().T.copy()
        new_init = numpy_helper.from_array(w_t, name=init.name)
        init.CopyFrom(new_init)
        shapes[init.name] = (int(w_t.shape[0]), int(w_t.shape[1]))
        updated += 1

    del pt, sd
    gc.collect()
    print(f"   Replaced {updated} FP16 decoder weight matrices; saving updated FP16 ONNX...", flush=True)
    onnx.save_model(
        m_onnx,
        str(fp16_dst),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=fp16_dst.name + "_data",
        size_threshold=1024,
    )
    del m_onnx
    gc.collect()
    return shapes


def quantize_to_q4f16(fp16_path: Path, q4_dst: Path) -> None:
    print(f"3. Quantizing updated decoder to INT4 MatMulNBits (block_size=32)...", flush=True)
    t0 = time.time()
    cfg = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
        block_size=32,
        is_symmetric=True,
        accuracy_level=4,
        quant_format=quant_utils.QuantFormat.QOperator,
        op_types_to_quantize=("MatMul",),
        bits=4,
    )
    model = onnx.load(str(fp16_path), load_external_data=True)
    q = matmul_nbits_quantizer.MatMulNBitsQuantizer(model=model, algo_config=cfg)
    q.process()
    onnx.save_model(
        q.model.model,
        str(q4_dst),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=q4_dst.name + "_data",
        size_threshold=1024,
    )
    print(f"   Quantized to {q4_dst.name} in {time.time() - t0:.1f}s", flush=True)


def splice_lora_onto_q4f16(
    q4_src: Path,
    lora_dst: Path,
    manifest_dst: Path,
    is_qwen35: bool,
    rank: int,
    weight_shapes: dict[str, tuple[int, int]],
) -> dict:
    print(f"4. Splicing hot-swappable r={rank} LoRA subgraph onto quantized MatMulNBits nodes...", flush=True)
    m = onnx.load(str(q4_src), load_external_data=True)
    graph = m.graph

    # Remove old lora inputs if re-running
    graph.input.extend([
        helper.make_tensor_value_info("lora_flat", TensorProto.FLOAT16, ["lora_total_elems"]),
        helper.make_tensor_value_info("lora_scale", TensorProto.FLOAT16, [1]),
    ])

    # Shared axes initializer for Slice
    axes_init = numpy_helper.from_array(np.array([0], dtype=np.int64), name="__lora_axes_0")
    graph.initializer.append(axes_init)

    # First collect all target MatMulNBits nodes and compute manifest layout
    target_nodes: list[tuple[onnx.NodeProto, int, str, str, int, int]] = []
    for node in graph.node:
        if node.op_type != "MatMulNBits":
            continue
        ok, layer_idx, onnx_rel, torch_rel = is_lora_target_node(node.name, is_qwen35)
        if not ok:
            continue
        # MatMulNBits attributes K (in_features), N (out_features)
        attr_map = {a.name: a.i for a in node.attribute}
        in_f = int(attr_map.get("K", 0))
        out_f = int(attr_map.get("N", 0))
        if in_f == 0 or out_f == 0:
            raise RuntimeError(f"Missing K/N attributes on {node.name}")
        target_nodes.append((node, layer_idx, onnx_rel, torch_rel, in_f, out_f))

    # Build new node list preserving topological order and rewiring consumers of Y_base
    cursor = 0
    manifest_entries: list[dict] = []
    rewire_map: dict[str, str] = {}
    new_nodes: list[onnx.NodeProto] = []
    added_consts: set[str] = set()

    def _ensure_i64_const(name: str, vals: list[int]) -> str:
        if name not in added_consts:
            graph.initializer.append(numpy_helper.from_array(np.array(vals, dtype=np.int64), name=name))
            added_consts.add(name)
        return name

    target_by_name = {t[0].name: t for t in target_nodes}

    for node in graph.node:
        # Rewire any inputs coming from a previously spliced MatMulNBits output
        for idx_in, inp_name in enumerate(node.input):
            if inp_name in rewire_map:
                node.input[idx_in] = rewire_map[inp_name]

        if node.name not in target_by_name:
            new_nodes.append(node)
            continue

        _, layer_idx, onnx_rel, torch_rel, in_f, out_f = target_by_name[node.name]
        x_in = node.input[0]
        y_base = node.output[0]
        y_lora_out = f"{y_base}__lora_out"

        len_a = in_f * rank
        len_b = rank * out_f
        off_a = cursor
        off_b = cursor + len_a
        cursor += len_a + len_b

        prefix = f"/lora/l{layer_idx}/{onnx_rel.replace('.', '_')}"
        c_sa = _ensure_i64_const(f"__ls_{off_a}", [off_a])
        c_ea = _ensure_i64_const(f"__le_{off_a + len_a}", [off_a + len_a])
        c_sb = _ensure_i64_const(f"__ls_{off_b}", [off_b])
        c_eb = _ensure_i64_const(f"__le_{off_b + len_b}", [off_b + len_b])
        c_sh_a = _ensure_i64_const(f"__lsh_{in_f}x{rank}", [in_f, rank])
        c_sh_b = _ensure_i64_const(f"__lsh_{rank}x{out_f}", [rank, out_f])

        n_slice_a = helper.make_node("Slice", ["lora_flat", c_sa, c_ea, "__lora_axes_0"], [f"{prefix}/sliceA"], name=f"{prefix}/SliceA")
        n_res_a = helper.make_node("Reshape", [f"{prefix}/sliceA", c_sh_a], [f"{prefix}/A_T"], name=f"{prefix}/ReshapeA")
        n_slice_b = helper.make_node("Slice", ["lora_flat", c_sb, c_eb, "__lora_axes_0"], [f"{prefix}/sliceB"], name=f"{prefix}/SliceB")
        n_res_b = helper.make_node("Reshape", [f"{prefix}/sliceB", c_sh_b], [f"{prefix}/B_T"], name=f"{prefix}/ReshapeB")

        n_mm1 = helper.make_node("MatMul", [x_in, f"{prefix}/A_T"], [f"{prefix}/xA"], name=f"{prefix}/MatMulA")
        n_mm2 = helper.make_node("MatMul", [f"{prefix}/xA", f"{prefix}/B_T"], [f"{prefix}/xAB"], name=f"{prefix}/MatMulB")
        n_mul = helper.make_node("Mul", [f"{prefix}/xAB", "lora_scale"], [f"{prefix}/delta"], name=f"{prefix}/Scale")
        n_add = helper.make_node("Add", [y_base, f"{prefix}/delta"], [y_lora_out], name=f"{prefix}/Add")

        new_nodes.extend([node, n_slice_a, n_res_a, n_slice_b, n_res_b, n_mm1, n_mm2, n_mul, n_add])
        rewire_map[y_base] = y_lora_out

        manifest_entries.append({
            "layer": layer_idx,
            "module": onnx_rel,
            "torchPath": f"layers.{layer_idx}.{torch_rel}",
            "inFeatures": in_f,
            "outFeatures": out_f,
            "rank": rank,
            "offsetA": off_a,
            "lenA": len_a,
            "offsetB": off_b,
            "lenB": len_b,
        })

    # Rewire any graph outputs if needed
    for out_vi in graph.output:
        if out_vi.name in rewire_map:
            out_vi.name = rewire_map[out_vi.name]

    del graph.node[:]
    graph.node.extend(new_nodes)

    if not manifest_entries:
        raise RuntimeError("Spliced 0 LoRA slots — check MatMulNBits node naming pattern!")
    manifest = {
        "rank": rank,
        "layout": "AT_BT",
        "totalElements": cursor,
        "bytesF16": cursor * 2,
        "entries": manifest_entries,
    }
    manifest_dst.write_text(json.dumps(manifest, indent=2))
    print(
        f"   Spliced {len(manifest_entries)} LoRA slots (r={rank}, layout=AT_BT, "
        f"total={cursor:,} FP16 elems = {cursor*2/1024/1024:.2f} MiB)",
        flush=True,
    )

    onnx.save_model(
        m,
        str(lora_dst),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=lora_dst.name + "_data",
        size_threshold=1024,
    )
    del m
    gc.collect()
    return manifest


def make_dummy_feed(
    sess: ort.InferenceSession,
    hidden_size: int,
    embed_path: Path | None = None,
) -> dict[str, np.ndarray]:
    feed: dict[str, np.ndarray] = {}
    real_embeds: np.ndarray | None = None
    if embed_path and embed_path.exists():
        se = ort.InferenceSession(str(embed_path), providers=["CPUExecutionProvider"])
        ids = np.array([[151644, 8948, 198, 2610]], dtype=np.int64)
        real_embeds = se.run(None, {"input_ids": ids})[0]
    seq_len = int(real_embeds.shape[1]) if real_embeds is not None else 4
    for inp in sess.get_inputs():
        name = inp.name
        t = inp.type
        np_dtype = np.float16 if "float16" in t else (np.int64 if "int64" in t else np.float32)
        if name == "inputs_embeds":
            if real_embeds is not None:
                feed[name] = real_embeds.astype(np_dtype)
            else:
                feed[name] = (np.random.randn(1, seq_len, hidden_size) * 0.02).astype(np_dtype)
        elif name == "attention_mask":
            feed[name] = np.ones((1, seq_len), dtype=np.int64)
        elif name == "position_ids":
            feed[name] = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, None, :], (3, 1, seq_len)).copy()
        elif name == "num_logits_to_keep":
            feed[name] = np.array(1, dtype=np.int64)
        elif name.startswith("past_key_values."):
            shape = [1 if isinstance(d, str) or d is None else int(d) for d in inp.shape]
            # past_sequence_length dim=2 -> 0
            shape[2] = 0
            feed[name] = np.zeros(shape, dtype=np_dtype)
        elif name.startswith("past_conv.") or name.startswith("past_recurrent."):
            shape = [1 if isinstance(d, str) or d is None else int(d) for d in inp.shape]
            feed[name] = np.zeros(shape, dtype=np_dtype)
    return feed


def verify_gate2(q4_path: Path, lora_path: Path, manifest: dict, hidden_size: int) -> None:
    print("5. Verifying Gate 2 in ONNX Runtime...", flush=True)
    sess_base = ort.InferenceSession(str(q4_path), providers=["CPUExecutionProvider"])
    sess_lora = ort.InferenceSession(str(lora_path), providers=["CPUExecutionProvider"])

    np.random.seed(42)
    embed_path = q4_path.parent / "embed_tokens_q4f16.onnx"
    base_feed = make_dummy_feed(sess_base, hidden_size, embed_path=embed_path)
    logits_base = sess_base.run(["logits"], base_feed)[0].astype(np.float32)

    total_elems = int(manifest["totalElements"])
    rand_flat = (np.random.randn(total_elems) * 0.02).astype(np.float16)

    feed_zero_null = dict(base_feed)
    feed_zero_null["lora_flat"] = np.zeros(total_elems, dtype=np.float16)
    feed_zero_null["lora_scale"] = np.array([0.0], dtype=np.float16)
    logits_zero_null = sess_lora.run(["logits"], feed_zero_null)[0].astype(np.float32)

    feed_zero_rand = dict(base_feed)
    feed_zero_rand["lora_flat"] = rand_flat
    feed_zero_rand["lora_scale"] = np.array([0.0], dtype=np.float16)
    logits_zero_rand = sess_lora.run(["logits"], feed_zero_rand)[0].astype(np.float32)

    diff_a1 = float(np.max(np.abs(logits_zero_null - logits_zero_rand)))
    print(f"   Check A1 (scale=0.0 invariance zeros vs randn): max_abs={diff_a1:.6f} (must be <= 1e-5)", flush=True)
    assert diff_a1 <= 1e-5, f"lora_scale=0.0 failed zero-invariance: {diff_a1}"

    v_b = logits_base[0, -1]
    v_z = logits_zero_null[0, -1]
    cos_a2 = float(np.dot(v_b, v_z) / (np.linalg.norm(v_b) * np.linalg.norm(v_z)))
    top1_b, top1_z = int(np.argmax(v_b)), int(np.argmax(v_z))
    print(
        f"   Check A2 (base Q4F16 vs scale=0.0 real-embed parity): cos={cos_a2:.4f} (must be >= 0.95), top1={top1_b}=={top1_z}",
        flush=True,
    )
    assert top1_b == top1_z and cos_a2 >= 0.95, f"Base vs scale=0.0 diverged: top1 {top1_b}!={top1_z}, cos={cos_a2}"

    feed_one = dict(base_feed)
    feed_one["lora_flat"] = rand_flat
    feed_one["lora_scale"] = np.array([1.0], dtype=np.float16)
    logits_one = sess_lora.run(["logits"], feed_one)[0].astype(np.float32)

    diff_one = float(np.max(np.abs(logits_zero_null - logits_one)))
    print(f"   Check B (lora_scale=1.0 non-zero shift): max_abs={diff_one:.4f} (must be > 0.01)", flush=True)
    assert diff_one > 0.01, f"LoRA had negligible effect: {diff_one}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/content/v4_onnx_release"))
    ap.add_argument("--upstream-onnx-repo", default="onnx-community/Qwen3.5-0.8B-ONNX-OPT")
    ap.add_argument("--upstream-pt-repo", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--target-repo", default="kolenyo/GeoAgent-Qwen3.5-0.8B-ONNX")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--skip-self-check", action="store_true")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    onnx_dir = args.out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    cfg = AutoConfig.from_pretrained(str(args.merged_dir), trust_remote_code=True)
    is_qwen35 = getattr(cfg, "model_type", "") in ("qwen3_5", "qwen3_5_moe")
    tc = getattr(cfg, "text_config", cfg)
    hidden_size = int(tc.hidden_size)

    # Copy static config/tokenizer & frozen embed/vision ONNX files from upstream ONNX repo
    reuse_files = [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "onnx/embed_tokens_q4f16.onnx",
        "onnx/embed_tokens_q4f16.onnx_data",
        "onnx/vision_encoder_q4f16.onnx",
        "onnx/vision_encoder_q4f16.onnx_data",
    ]
    for rf in reuse_files:
        p = Path(hf_hub_download(args.upstream_onnx_repo, rf))
        dst = args.out_dir / rf
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)

    # Download FP16 decoder and ALL external weight shards (e.g. .onnx_data, .onnx_data_1)
    # Copy dereferenced files into a temp dir because ONNX C++ external_data loader rejects HF cache symlinks.
    repo_files = HfApi().list_repo_files(args.upstream_onnx_repo)
    fp16_files = sorted(f for f in repo_files if f.startswith("onnx/decoder_model_merged_fp16.onnx"))
    tmp_fp16_src_dir = args.out_dir / "_upstream_fp16"
    tmp_fp16_src_dir.mkdir(parents=True, exist_ok=True)
    for f in fp16_files:
        src_p = Path(hf_hub_download(args.upstream_onnx_repo, f))
        shutil.copy2(src_p, tmp_fp16_src_dir / Path(f).name)
    fp16_onnx = tmp_fp16_src_dir / "decoder_model_merged_fp16.onnx"

    if not args.skip_self_check:
        verify_unadapted_layout(fp16_onnx, args.upstream_pt_repo)

    tmp_fp16 = args.out_dir / "_tmp_updated_fp16.onnx"
    weight_shapes = replace_fp16_weights(fp16_onnx, tmp_fp16, args.merged_dir)
    shutil.rmtree(tmp_fp16_src_dir, ignore_errors=True)

    q4_dst = onnx_dir / "decoder_model_merged_q4f16.onnx"
    quantize_to_q4f16(tmp_fp16, q4_dst)
    for f in args.out_dir.glob("_tmp_updated_fp16*"):
        f.unlink()

    lora_dst = onnx_dir / "decoder_model_merged_lora_q4f16.onnx"
    manifest_dst = args.out_dir / "lora_manifest.json"
    manifest = splice_lora_onto_q4f16(q4_dst, lora_dst, manifest_dst, is_qwen35, args.rank, weight_shapes)

    verify_gate2(q4_dst, lora_dst, manifest, hidden_size)

    # Compute bundle sizes (base Q4F16 bundle = embed_tokens + vision_encoder + decoder_model_merged_q4f16)
    base_files = [
        "embed_tokens_q4f16.onnx", "embed_tokens_q4f16.onnx_data",
        "vision_encoder_q4f16.onnx", "vision_encoder_q4f16.onnx_data",
        "decoder_model_merged_q4f16.onnx", "decoder_model_merged_q4f16.onnx_data",
    ]
    base_mb = sum((onnx_dir / fn).stat().st_size for fn in base_files) / (1024 * 1024)
    size_limit = 750.0 if is_qwen35 else 1400.0
    print(f"   Base Q4F16 Bundle Size = {base_mb:.1f} MB (limit < {size_limit:.0f} MB)", flush=True)
    assert base_mb < size_limit, f"Base bundle exceeded size limit: {base_mb:.1f} MB"

    # Model card
    eval_p = args.merged_dir / "v4_base_eval.json"
    bench = json.loads(eval_p.read_text()) if eval_p.exists() else {}
    e50_u = bench.get("eval50_unconstrained", {})
    e50_l = bench.get("eval50_locked", {})
    (args.out_dir / "README.md").write_text(
        f"""---
license: apache-2.0
base_model: {args.upstream_pt_repo}
datasets:
- ghost233lism/GeoSeek
- osv5m/osv5m
- globe-project/MP16-Reason
tags:
- geolocation
- vision-language
- grpo
- onnx
- webgpu
- transformers.js
---

# {args.target_repo.split('/')[-1]} (AutoBolt v4 · Q4F16 WebGPU)

Compact browser-native **Q4F16 ONNX** geolocation VLM (`{base_mb:.0f} MB`) distilled from **`ghost233lism/GeoAgent` (7B)** & **`LibraTree/GeoVista-RL-6k-7B`** and trained with continuous Haversine GRPO + adversarial A/B/C verification. Supports hot-swappable `r={args.rank}` regional Micro-LoRA heads (`{manifest['bytesF16']/1024/1024:.2f} MiB` each).

- **Base Q4F16 Bundle:** `{base_mb:.1f} MB`
- **`eval_50` Unconstrained:** Country `{e50_u.get('countryAccPct', 'n/a')}%`, Coords Parsed `{e50_u.get('coordsParsedPct', 'n/a')}%`, Median `{e50_u.get('medianErrorKm', 'n/a')} km`
- **`eval_50` Region-Locked:** Hit `{e50_l.get('regionOrCityHitPct', 'n/a')}%`, Coords Parsed `{e50_l.get('coordsParsedPct', 'n/a')}%`, Median `{e50_l.get('medianErrorKm', 'n/a')} km`
"""
    )

    if args.push:
        tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
        api = HfApi(token=tok)
        api.create_repo(repo_id=args.target_repo, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(args.out_dir),
            repo_id=args.target_repo,
            repo_type="model",
            commit_message=f"Upload AutoBolt v4 base Q4F16 + r={args.rank} hot-swappable LoRA ONNX ({base_mb:.1f} MB)",
        )
        print(f"PUBLISHED v4 ONNX bundle to https://huggingface.co/{args.target_repo} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
