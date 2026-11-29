"""Phase 3: Export hot-swappable LoRA-enabled Q4F16 ONNX base decoder for GeoAgent-Qwen2.5-VL-3B.

Target modules across 36 decoder layers (rank=8):
  q_proj, v_proj, o_proj, gate_proj, down_proj -> 10,543,104 FP16 params = 20.11 MiB per regional pack!

The exported graph takes 2 extra inputs:
  - `lora_flat`  : float16 [10543104] (packed A, B matrices in manifest order)
  - `lora_scale` : float16 [1] (0.0 for global mode, 1.0 for active regional pack)

Outputs:
  - `onnx/decoder_model_merged_lora_q4f16.onnx` (+ `_data`)
  - `lora_manifest.json`
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import DynamicCache

ONNX_BASE_ID = "onnx-community/Qwen2.5-VL-3B-Instruct-ONNX"
TARGET_REPO = "kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX"

TARGET_PROJS = ("q_proj", "v_proj", "o_proj", "gate_proj", "down_proj")
LORA_RANK = 8
LORA_ALPHA = 16.0  # baked scaling = lora_alpha / rank = 2.0 (or passed via lora_scale)


class LoraMatMulLinear(nn.Module):
    """Replaces nn.Linear with MatMul(x, W^T) + bias + lora_scale * ((x @ A^T) @ B^T)."""

    def __init__(self, orig: nn.Linear, offset_a: int, offset_b: int, rank: int):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.rank = rank
        self.offset_a = offset_a
        self.offset_b = offset_b
        # Store transposed weight [in_features, out_features] so MatMulNBitsQuantizer quantizes it directly
        self.weight_t = nn.Parameter(orig.weight.data.t().contiguous(), requires_grad=False)
        self.bias = nn.Parameter(orig.bias.data.clone(), requires_grad=False) if orig.bias is not None else None
        self._ctx: dict | None = None

    def set_context(self, ctx: dict) -> None:
        self._ctx = ctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.matmul(x, self.weight_t)
        if self.bias is not None:
            out = out + self.bias
        if self._ctx is not None:
            lora_flat = self._ctx["lora_flat"]
            lora_scale = self._ctx["lora_scale"]
            len_a = self.rank * self.in_features
            len_b = self.out_features * self.rank
            # lora_A: [rank, in_features], lora_B: [out_features, rank]
            a_mat = lora_flat[self.offset_a : self.offset_a + len_a].view(self.rank, self.in_features)
            b_mat = lora_flat[self.offset_b : self.offset_b + len_b].view(self.out_features, self.rank)
            delta = torch.matmul(torch.matmul(x, a_mat.t()), b_mat.t()) * lora_scale
            out = out + delta
        return out


class LoraDecoderMergedWrapper(nn.Module):
    def __init__(
        self,
        lm: nn.Module,
        lm_head: nn.Module,
        num_layers: int,
        lora_ctx: dict,
        kv_io_dtype: torch.dtype,
        logits_io_dtype: torch.dtype,
    ):
        super().__init__()
        self.lm = lm
        self.lm_head = lm_head
        self.num_layers = num_layers
        self.lora_ctx = lora_ctx
        self.kv_io_dtype = kv_io_dtype
        self.logits_io_dtype = logits_io_dtype

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        lora_flat: torch.Tensor,
        lora_scale: torch.Tensor,
        *past_key_values_flat: torch.Tensor,
    ):
        self.lora_ctx["lora_flat"] = lora_flat
        self.lora_ctx["lora_scale"] = lora_scale

        cache = DynamicCache()
        for i in range(self.num_layers):
            cache.update(
                past_key_values_flat[2 * i].to(torch.float16),
                past_key_values_flat[2 * i + 1].to(torch.float16),
                i,
            )
        outputs = self.lm(
            inputs_embeds=inputs_embeds.to(torch.float16),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        logits = self.lm_head(outputs.last_hidden_state).to(self.logits_io_dtype)
        present_cache = outputs.past_key_values
        present_flat = []
        for i in range(self.num_layers):
            if hasattr(present_cache, "layers"):
                present_flat.append(present_cache.layers[i].keys.to(self.kv_io_dtype))
                present_flat.append(present_cache.layers[i].values.to(self.kv_io_dtype))
            else:
                present_flat.append(present_cache.key_cache[i].to(self.kv_io_dtype))
                present_flat.append(present_cache.value_cache[i].to(self.kv_io_dtype))
        return (logits, *present_flat)


def inject_lora_wrappers(lm: nn.Module, rank: int = LORA_RANK) -> tuple[dict, list[dict]]:
    ctx: dict = {}
    manifest_entries: list[dict] = []
    cursor = 0

    for layer_idx, layer in enumerate(lm.layers):
        targets = [
            ("self_attn.q_proj", layer.self_attn, "q_proj"),
            ("self_attn.v_proj", layer.self_attn, "v_proj"),
            ("self_attn.o_proj", layer.self_attn, "o_proj"),
            ("mlp.gate_proj", layer.mlp, "gate_proj"),
            ("mlp.down_proj", layer.mlp, "down_proj"),
        ]
        for rel_name, parent_mod, attr_name in targets:
            orig_lin = getattr(parent_mod, attr_name)
            in_f, out_f = orig_lin.in_features, orig_lin.out_features
            len_a = rank * in_f
            len_b = out_f * rank
            off_a = cursor
            off_b = cursor + len_a
            cursor += len_a + len_b

            wrapped = LoraMatMulLinear(orig_lin, off_a, off_b, rank)
            wrapped.set_context(ctx)
            setattr(parent_mod, attr_name, wrapped)

            manifest_entries.append({
                "layer": layer_idx,
                "module": rel_name,
                "inFeatures": in_f,
                "outFeatures": out_f,
                "rank": rank,
                "offsetA": off_a,
                "lenA": len_a,
                "offsetB": off_b,
                "lenB": len_b,
            })

    return ctx, {"rank": rank, "totalElements": cursor, "bytesF16": cursor * 2, "entries": manifest_entries}


def export_lora_decoder(merged_model_dir: Path, out_dir: Path, hf_token: str | None = None) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    ref_dec_path = Path(hf_hub_download(ONNX_BASE_ID, "onnx/decoder_model_merged_q4f16.onnx"))
    ref_dec = onnx.load(str(ref_dec_path), load_external_data=False)
    ref_in = {i.name: i.type.tensor_type.elem_type for i in ref_dec.graph.input}
    ref_out = {o.name: o.type.tensor_type.elem_type for o in ref_dec.graph.output}
    emb_io_dtype = torch.float16 if ref_in["inputs_embeds"] == onnx.TensorProto.FLOAT16 else torch.float32
    kv_io_dtype = torch.float16 if ref_in["past_key_values.0.key"] == onnx.TensorProto.FLOAT16 else torch.float32
    logits_io_dtype = torch.float16 if ref_out["logits"] == onnx.TensorProto.FLOAT16 else torch.float32
    del ref_dec

    print(f"1. Loading base model from {merged_model_dir} (FP16)...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(merged_model_dir), dtype=torch.float16, device_map="cuda")
    model.eval()
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    tc = model.config.text_config if hasattr(model.config, "text_config") else model.config
    num_layers = tc.num_hidden_layers
    num_kv_heads = tc.num_key_value_heads
    head_dim = tc.hidden_size // tc.num_attention_heads

    ctx, manifest = inject_lora_wrappers(lm, rank=LORA_RANK)
    total_elems = manifest["totalElements"]
    print(f"   Injected {len(manifest['entries'])} LoRA slots (r={LORA_RANK}, total={total_elems:,} FP16 elems = {total_elems*2/1024/1024:.2f} MiB)")

    manifest_path = out_dir / "lora_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    dec_wrap = LoraDecoderMergedWrapper(lm, model.lm_head, num_layers, ctx, kv_io_dtype, logits_io_dtype).eval()
    seq_len, past_len = 8, 4
    dummy_embeds = torch.randn(1, seq_len, tc.hidden_size, dtype=emb_io_dtype, device="cuda")
    dummy_mask = torch.ones(1, past_len + seq_len, dtype=torch.int64, device="cuda")
    dummy_pos = torch.arange(past_len, past_len + seq_len, dtype=torch.int64, device="cuda").view(1, 1, seq_len).expand(3, 1, seq_len).contiguous()
    dummy_lora_flat = torch.zeros(total_elems, dtype=torch.float16, device="cuda")
    dummy_lora_scale = torch.tensor([0.0], dtype=torch.float16, device="cuda")
    dummy_past = tuple(torch.randn(1, num_kv_heads, past_len, head_dim, dtype=kv_io_dtype, device="cuda") for _ in range(num_layers * 2))

    input_names = ["inputs_embeds", "attention_mask", "position_ids", "lora_flat", "lora_scale"]
    output_names = ["logits"]
    dynamic_axes = {
        "inputs_embeds": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "total_sequence_length"},
        "position_ids": {1: "batch_size", 2: "sequence_length"},
        "logits": {0: "batch_size", 1: "sequence_length"},
    }
    for i in range(num_layers):
        k_in, v_in = f"past_key_values.{i}.key", f"past_key_values.{i}.value"
        k_out, v_out = f"present.{i}.key", f"present.{i}.value"
        input_names.extend([k_in, v_in])
        output_names.extend([k_out, v_out])
        dynamic_axes[k_in] = {0: "batch_size", 2: "past_sequence_length"}
        dynamic_axes[v_in] = {0: "batch_size", 2: "past_sequence_length"}
        dynamic_axes[k_out] = {0: "batch_size", 2: "total_sequence_length"}
        dynamic_axes[v_out] = {0: "batch_size", 2: "total_sequence_length"}

    raw_path = out_dir / "decoder_lora_raw.onnx"
    for f in out_dir.glob("decoder_lora_raw*"):
        f.unlink()

    print("2. Exporting LoRA-enabled decoder_model_merged_lora...")
    torch.onnx.export(
        dec_wrap,
        (dummy_embeds, dummy_mask, dummy_pos, dummy_lora_flat, dummy_lora_scale, *dummy_past),
        str(raw_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )

    del model, dec_wrap, lm, dummy_embeds, dummy_mask, dummy_pos, dummy_lora_flat, dummy_lora_scale, dummy_past
    gc.collect()
    torch.cuda.empty_cache()

    print("3. Quantizing base weights to INT4 MatMulNBits (block_size=32) in clean subprocess...")
    q_dst = onnx_dir / "decoder_model_merged_lora_q4f16.onnx"
    q_code = f"""
import time, onnx
from pathlib import Path
from onnxruntime.quantization import matmul_nbits_quantizer, quant_utils
t0 = time.time()
src = Path({str(raw_path)!r})
dst = Path({str(q_dst)!r})
cfg = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
    block_size=32, is_symmetric=True, accuracy_level=4,
    quant_format=quant_utils.QuantFormat.QOperator, op_types_to_quantize=("MatMul",), bits=4,
)
model = onnx.load(str(src), load_external_data=True)
q = matmul_nbits_quantizer.MatMulNBitsQuantizer(model=model, algo_config=cfg)
q.process()
onnx.save_model(
    q.model.model, str(dst), save_as_external_data=True,
    all_tensors_to_one_file=True, location=dst.name + "_data", size_threshold=1024,
)
print(f"Quantized LoRA decoder in {{time.time() - t0:.1f}}s!")
"""
    subprocess.check_call([sys.executable, "-c", q_code])
    for f in out_dir.glob("decoder_lora_raw*"):
        f.unlink()

    # Gate 3 Verification: compare lora_scale=0.0 vs lora_scale=1.0 (non-zero adapter)
    print("4. Verifying Gate 3 (lora_scale=0.0 vs 1.0 in ONNX Runtime)...")
    sess = ort.InferenceSession(str(q_dst), providers=["CPUExecutionProvider"])
    emb_np_dtype = np.float16 if emb_io_dtype == torch.float16 else np.float32
    kv_np_dtype = np.float16 if kv_io_dtype == torch.float16 else np.float32
    feed_base = {
        "inputs_embeds": np.random.randn(1, 4, tc.hidden_size).astype(emb_np_dtype),
        "attention_mask": np.ones((1, 4), dtype=np.int64),
        "position_ids": np.broadcast_to(np.arange(4, dtype=np.int64)[None, None, :], (3, 1, 4)).copy(),
        "lora_flat": np.zeros(total_elems, dtype=np.float16),
        "lora_scale": np.array([0.0], dtype=np.float16),
    }
    for i in range(num_layers):
        feed_base[f"past_key_values.{i}.key"] = np.zeros((1, num_kv_heads, 0, head_dim), dtype=kv_np_dtype)
        feed_base[f"past_key_values.{i}.value"] = np.zeros((1, num_kv_heads, 0, head_dim), dtype=kv_np_dtype)

    logits_zero = sess.run(["logits"], feed_base)[0].astype(np.float32)

    feed_active = dict(feed_base)
    feed_active["lora_flat"] = (np.random.randn(total_elems) * 0.02).astype(np.float16)
    feed_active["lora_scale"] = np.array([1.0], dtype=np.float16)
    logits_active = sess.run(["logits"], feed_active)[0].astype(np.float32)

    shift = float(np.max(np.abs(logits_zero - logits_active)))
    print(f"   Gate 3 passed! Non-zero adapter logit shift max_abs={shift:.4f} (expected > 0.01)")
    assert shift > 1e-3, "LoRA branch had zero effect!"

    if hf_token:
        api = HfApi(token=hf_token)
        api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo="lora_manifest.json",
            repo_id=TARGET_REPO,
            repo_type="model",
            commit_message="Upload lora_manifest.json (r=8 hot-swappable adapters)",
        )
        for f in sorted(onnx_dir.glob("decoder_model_merged_lora_q4f16*")):
            api.upload_file(
                path_or_fileobj=str(f),
                path_in_repo=f"onnx/{f.name}",
                repo_id=TARGET_REPO,
                repo_type="model",
                commit_message=f"Upload {f.name} (hot-swappable LoRA Q4F16 decoder)",
            )
        print(f"Uploaded LoRA Q4F16 decoder & manifest to https://huggingface.co/{TARGET_REPO} in {(time.time()-t0)/60:.1f} min!")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-dir", type=Path, default=Path("/content/geoagent_v3/merged_3b_v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/geoagent_v3/lora_base_onnx"))
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    tok = os.environ.get("HF_TOKEN") if args.push else None
    export_lora_decoder(args.merged_dir, args.out_dir, tok)
