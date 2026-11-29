"""Rewrite the `lora_flat` LoRA decoder into per-slot inputs (topology-only, weights untouched).

Before, per slot: Slice(A) Slice(B) Reshape Reshape MatMul MatMul Mul(lora_scale) Add   -> ~6 GPU kernels
After,  per slot: ReduceSum(Unsqueeze(x,-2) * lora_At_i, -1) -> MatMul(., lora_B_i) -> Add

Why Mul+ReduceSum for the A side: on ORT-web WebGPU, MatMul([1,2048] x [2048,10]) measured 141 us/op
(long serial K reduction for tiny N; padding N to 16/32, Gemm(transB) and At@x^T were all 80-240 us),
while the equivalent Mul+ReduceSum pair is 21 us. A is fed transposed as lora_At_i [rank, in].
Packs already bake alpha/rank into B and the browser always used lora_scale=1.0, so the Mul is dropped.
External data is re-pointed at the (byte-identical) base `decoder_model_merged_q4f16.onnx_data`, so the
browser never downloads the 968 MB weights twice. Input names `lora_At_<i>` / `lora_B_<i>` follow
`lora_manifest.json` entry order; lora_At_i is the pack's A_T slice transposed to [rank, in].

Usage: python3 scripts/export/rewrite_lora_graph_inputs.py --out out/decoder_model_merged_lora2_q4f16.onnx [--push]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from huggingface_hub import HfApi, hf_hub_download
from onnx import TensorProto, helper, numpy_helper

REPO = "kolenyo/GeoAgent-Qwen3-VL-2B-ONNX"
BASE_DATA = "decoder_model_merged_q4f16.onnx_data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    src = hf_hub_download(REPO, "onnx/decoder_model_merged_lora_q4f16.onnx")
    manifest = json.load(open(hf_hub_download(REPO, "lora_manifest.json")))
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    rank = manifest["rank"]

    drop: set[str] = set()
    a_side: list[tuple[str, list]] = []
    by_name = {n.name: n for n in g.node}
    new_inputs = []
    for i, e in enumerate(manifest["entries"]):
        pre = f"/lora/l{e['layer']}/{e['module'].replace('.', '_')}"
        mm_a, mm_b, scale, add = (by_name[f"{pre}/{s}"] for s in ("MatMulA", "MatMulB", "Scale", "Add"))
        a_name, b_name = f"lora_At_{i}", f"lora_B_{i}"
        x_in, h_out = mm_a.input[0], mm_a.output[0]
        a_side.append((mm_a.name, [
            helper.make_node("Unsqueeze", [x_in, "__lora_ax_m2"], [f"{pre}/xu"], name=f"{pre}/Unsqueeze"),
            helper.make_node("Mul", [f"{pre}/xu", a_name], [f"{pre}/xA_prod"], name=f"{pre}/MulA"),
            helper.make_node("ReduceSum", [f"{pre}/xA_prod", "__lora_ax_m1"], [h_out], name=f"{pre}/ReduceA", keepdims=0),
        ]))
        mm_b.input[1] = b_name
        # Add(base_out, delta) -> Add(base_out, xAB)
        assert add.input[1] == scale.output[0]
        add.input[1] = mm_b.output[0]
        drop.update({scale.name, f"{pre}/SliceA", f"{pre}/SliceB", f"{pre}/ReshapeA", f"{pre}/ReshapeB"})
        new_inputs += [
            helper.make_tensor_value_info(a_name, TensorProto.FLOAT16, [rank, e["inFeatures"]]),
            helper.make_tensor_value_info(b_name, TensorProto.FLOAT16, [rank, e["outFeatures"]]),
        ]

    missing = drop - set(by_name)
    assert not missing, f"unexpected graph layout, missing nodes: {sorted(missing)[:5]}"
    replace = dict(a_side)
    kept = []
    for n in g.node:
        if n.name in drop:
            continue
        kept.extend(replace.get(n.name, [n]))
    del g.node[:]
    g.node.extend(kept)

    old_inputs = [x for x in g.input if x.name not in ("lora_flat", "lora_scale")]
    del g.input[:]
    g.input.extend(old_inputs + new_inputs)

    # Drop now-unused constant initializers (slice bounds / reshape shapes).
    used = {i for n in g.node for i in n.input}
    inits = [t for t in g.initializer if t.name in used]
    inits += [numpy_helper.from_array(np.array([-2], np.int64), "__lora_ax_m2"),
              numpy_helper.from_array(np.array([-1], np.int64), "__lora_ax_m1")]
    del g.initializer[:]
    g.initializer.extend(inits)

    for t in g.initializer:
        for kv in t.external_data:
            if kv.key == "location":
                kv.value = BASE_DATA

    args.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(args.out))
    print(f"nodes {len(kept)} (dropped {len(drop)}), inputs {len(g.input)}, wrote {args.out}")

    if args.push:
        HfApi().upload_file(path_or_fileobj=str(args.out), path_in_repo=f"onnx/{args.out.name}", repo_id=REPO,
                            commit_message="Add per-slot-input LoRA decoder graph (3 kernels/slot, shares base weights)")


if __name__ == "__main__":
    main()
