"""Re-quantize the StreetCLIP vision encoder several ways and measure geocell accuracy (not just cosine).

Picks on the 640-photo dev split; scores the chosen variants on the 1,920-photo test split with a paired bootstrap
vs the shipped public/models/vision_q4.onnx. Outputs go to /tmp/streetclip-work/quant/ and data/eval_runs/quant_sweep.json.

Usage: python3 scripts/eval/quant_sweep.py [--variants b32_sym b32_asym ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import matmul_nbits_quantizer, quant_utils

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.eval.retrieval_experiment import Geocells, boot_median_delta, load_items, metrics  # noqa: E402

WORK = Path("/tmp/streetclip-work/quant")
N_LAYERS = 24


def vision_fp32() -> Path:
    p = WORK / "vision_fp32.onnx"
    if not p.exists():
        WORK.mkdir(parents=True, exist_ok=True)
        full = hf_hub_download("onnx-community/StreetCLIP-ONNX", "onnx/model.onnx")
        onnx.utils.extract_model(full, str(p), ["pixel_values"], ["image_embeds"])
    return p


def matmul_names(src: Path) -> list[str]:
    return [n.name for n in onnx.load(str(src), load_external_data=False).graph.node if n.op_type == "MatMul"]


def quantize(src: Path, dst: Path, bits: int, block: int, sym: bool, keep: list[str], then4: list[str] | None = None) -> None:
    """then4: after quantizing everything except `keep` at `bits`, quantize the `keep` MatMuls at 4 bits (mixed)."""
    _quantize(src, dst, bits, block, sym, keep)
    if then4 is not None:
        _quantize(dst, dst, 4, block, sym, then4)


def _quantize(src: Path, dst: Path, bits: int, block: int, sym: bool, keep: list[str]) -> None:
    cfg = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
        block_size=block, is_symmetric=sym, accuracy_level=0, quant_format=quant_utils.QuantFormat.QOperator,
        op_types_to_quantize=("MatMul",), bits=bits)
    q = matmul_nbits_quantizer.MatMulNBitsQuantizer(model=quant_utils.load_model_with_shape_infer(src),
                                                    algo_config=cfg, nodes_to_exclude=keep)
    q.process()
    q.model.save_model_to_file(str(dst))


def kept_layers(names: list[str], layers: set[int], projection: bool) -> list[str]:
    out = [n for n in names if any(f"layers.{i}/" in n for i in layers)]
    if projection:
        out += [n for n in names if "visual_projection" in n or "layers." not in n]
    return out


def no_int8_compute(src: Path, dst: Path) -> None:
    """Copy of a MatMulNBits model with accuracy_level=0 (CPU int8 activations off, closer to WebGPU math)."""
    m = onnx.load(str(src))
    for n in m.graph.node:
        for a in n.attribute:
            if a.name == "accuracy_level":
                a.i = 0
    onnx.save(m, str(dst))


def embed(model: Path, pixels: np.ndarray, bs: int = 16) -> np.ndarray:
    so = ort.SessionOptions()
    s = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
    out = []
    for i in range(0, len(pixels), bs):
        e = s.run(["image_embeds"], {"pixel_values": pixels[i : i + bs]})[0]
        out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.concatenate(out)


def pixels_for(items: list[dict], name: str) -> np.ndarray:
    f = WORK / f"px_{name}.npy"
    if f.exists():
        return np.load(f)
    from PIL import Image
    from transformers import CLIPProcessor
    proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
    px = np.concatenate([proc(images=[Image.open(x["path"]).convert("RGB")], return_tensors="np")["pixel_values"]
                         for x in items]).astype(np.float32)
    np.save(f, px)
    return px


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-top", type=int, default=3, help="score this many best dev variants on test")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    src = vision_fp32()
    names = matmul_names(src)
    edge = {0, 1, N_LAYERS - 2, N_LAYERS - 1}
    variants = {
        "shipped": None,
        "shipped_acc0": None,
        "q4_b128_sym": dict(bits=4, block=128, sym=True, keep=[]),
        "q4_b32_sym": dict(bits=4, block=32, sym=True, keep=[]),
        "q4_b32_asym": dict(bits=4, block=32, sym=False, keep=[]),
        "q4_b32_asym_edgefp32": dict(bits=4, block=32, sym=False, keep=kept_layers(names, edge, True)),
        "q8_b32_sym": dict(bits=8, block=32, sym=True, keep=[]),
        # mixed: 8-bit for one block type, 4-bit for the other
        "q8attn_q4mlp": dict(bits=8, block=32, sym=True, keep=[n for n in names if "/mlp/" in n], then4=[]),
        "q4attn_q8mlp": dict(bits=8, block=32, sym=True, keep=[n for n in names if "/self_attn/" in n], then4=[]),
    }
    paths = {"fp32": src, "shipped": ROOT / "public/models/vision_q4.onnx", "shipped_acc0": WORK / "shipped_acc0.onnx"}
    if not paths["shipped_acc0"].exists():
        no_int8_compute(paths["shipped"], paths["shipped_acc0"])
    for k, v in variants.items():
        if v is None:
            continue
        paths[k] = WORK / f"{k}.onnx"
        if not paths[k].exists():
            print("quantizing", k, flush=True)
            quantize(src, paths[k], **v)
    sizes = {k: round(sum(f.stat().st_size for f in p.parent.glob(p.name + "*")) / 1e6, 1) for k, p in paths.items()}
    print("sizes MB", sizes, flush=True)

    dev = load_items(ROOT / "data/eval_v4/regional_eval_v4.json", ROOT / "data/eval_v4")
    test = load_items(ROOT / "data/eval_v4b/regional_test_v4b.json", ROOT / "data/eval_v4b")
    gc = Geocells()
    pdev, ptest = pixels_for(dev, "dev"), pixels_for(test, "test")
    fp_dev = embed(src, pdev)
    report = {"sizesMB": sizes, "dev": {}, "test": {}}
    for k, p in paths.items():
        e = fp_dev if k == "fp32" else embed(p, pdev)
        m, _ = metrics(dev, [gc.answer(x) for x in gc.probs(e)])
        report["dev"][k] = {**m, "cosVsFp32Mean": round(float((e * fp_dev).sum(1).mean()), 4),
                            "cosVsFp32Min": round(float((e * fp_dev).sum(1).min()), 4)}
        print("dev", k, report["dev"][k], flush=True)

    cands = sorted((k for k in paths if k not in ("fp32", "shipped", "shipped_acc0")),
                   key=lambda k: report["dev"][k]["medianKm"])[: args.test_top]
    base_m, base_km = metrics(test, [gc.answer(x) for x in gc.probs(embed(paths["shipped"], ptest))])
    report["test"]["shipped"] = base_m
    for k in ["fp32", *cands]:
        m, km = metrics(test, [gc.answer(x) for x in gc.probs(embed(paths[k], ptest))])
        report["test"][k] = {**m, "medianKmDeltaVsShippedCI90": boot_median_delta(base_km, km)}
        print("test", k, report["test"][k], flush=True)
    (ROOT / "data/eval_runs/quant_sweep.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
