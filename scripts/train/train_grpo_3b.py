"""Phase 2: Global GRPO Haversine RL Upgrade (v3) for GeoAgent-Qwen2.5-VL-3B.

Pipeline:
  1. Reconstruct deterministic 50-country held-out eval split (`eval_50`) + ~1,000 GRPO pool
     from `ghost233lism/GeoSeek` (`GeoSeek_Val.json`), strictly disjoint from `eval_50`.
  2. Clean & complete `teacher_traces_v2.jsonl` so every SFT target ends with exact coordinates.
  3. Stage 1: Fast 1-epoch SFT warm-start (decoder-only LoRA r=32, vision & embeddings frozen).
  4. Stage 2: Custom GRPO RL (G=4 rollouts/image, unconstrained + region-locked + closed-loop A/B/C)
     optimizing continuous Haversine km reward + format + country + sub-national region/city.
  5. Stage 3: Benchmark on `eval_50`, merge LoRA, save `<2GB` shards for Phase 3 & Q4F16 ONNX push.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import DynamicCache

STUDENT_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
ONNX_BASE_ID = "onnx-community/Qwen2.5-VL-3B-Instruct-ONNX"
DATASET_ID = "ghost233lism/GeoSeek"
TARGET_REPO = "kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX"

WORK_DIR = Path("/content/geoagent_v3")
TRACES_PATH = Path("/content/teacher_traces_v2.jsonl")
MERGED_DIR = WORK_DIR / "merged_3b_v3"
OUT_DIR = WORK_DIR / "release_onnx_v3"
FP16_DEC_PATH = WORK_DIR / "decoder_model_merged_raw.onnx"
BENCH_PATH = WORK_DIR / "v3_benchmark.json"

MAX_PIXELS = 336 * 336
SFT_LR = 1.2e-4
SFT_GRAD_ACCUM = 8
GRPO_LR = 3e-5
GRPO_NUM_GENS = 4
GRPO_KL_BETA = 0.02
GRPO_CLIP_EPS = 0.2

UNCONSTRAINED_PROMPT = (
    "Analyze this street-level photo for geolocation clues in 3 clear, detailed sections:\n"
    "1. Visible Text, Scripts & Codes\n"
    "2. Distinctive Road, Architecture & Scene Clues\n"
    "3. Location Assessment (Country, Region/State, City/Town, and Coordinates: lat, lng)."
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def parse_lat_lng(text: str) -> tuple[float, float] | None:
    m = re.search(
        r"(-?\d{1,2}\.\d{1,6})\s*°?\s*([NS])?\s*[,/\s]+\s*(-?\d{1,3}\.\d{1,6})\s*°?\s*([EW])?",
        text,
        re.I,
    )
    if not m:
        return None
    lat, ns, lng, ew = float(m.group(1)), m.group(2), float(m.group(3)), m.group(4)
    if ns and ns.upper() == "S" and lat > 0:
        lat = -lat
    if ew and ew.upper() == "W" and lng > 0:
        lng = -lng
    if -90 <= lat <= 90 and -180 <= lng <= 180:
        return lat, lng
    return None


def parse_solution(sol: str) -> tuple[str, str, str]:
    s = re.sub(r"</?answer>", "", str(sol or "")).strip()
    parts = [p.strip() for p in s.split(";")]
    return (
        parts[0] if len(parts) >= 1 else "",
        parts[1] if len(parts) >= 2 else "",
        parts[2] if len(parts) >= 3 else "",
    )


def resize_img(path: Path, max_pixels: int = MAX_PIXELS) -> Image.Image:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w * h > max_pixels:
        s = (max_pixels / (w * h)) ** 0.5
        img = img.resize((max(28, int(w * s)), max(28, int(h * s))), Image.Resampling.BICUBIC)
    return img


def clean_completed_trace(rec: dict) -> dict:
    """Trim mid-sentence truncation from v2 traces and append exact structured coordinates."""
    txt = str(rec["target"]).strip()
    # Keep up to the last complete sentence ending (. ! ?)
    m = list(re.finditer(r"[.!?](?:\s|$)", txt))
    if m:
        txt = txt[: m[-1].end()].strip()
    city = rec.get("city") or rec.get("region") or rec.get("country")
    footer = (
        f"\n\n### Location Assessment\n"
        f"- **Country:** {rec['country']}\n"
        f"- **Region/State:** {rec['region']}\n"
        f"- **City/Area:** {city}\n"
        f"- **Coordinates:** {rec['lat']:.3f}, {rec['lng']:.3f}"
    )
    if "coordinates:" not in txt.lower():
        txt = txt + footer
    rec = dict(rec)
    rec["target"] = txt
    return rec


def download_one(ex: dict) -> dict | None:
    try:
        local_p = Path(hf_hub_download(DATASET_ID, ex["rel_img"], repo_type="dataset"))
        with Image.open(local_p) as im:
            im.verify()
        ex["img_path"] = str(local_p)
        return ex
    except Exception:
        return None


def prepare_splits(n_grpo_target: int = 240) -> tuple[list[dict], list[dict], list[dict]]:
    print("1. Fetching GeoSeek_Val.json and building deterministic eval_50 + GRPO splits...")
    val_path = Path(hf_hub_download(DATASET_ID, "GeoSeek_Val.json", repo_type="dataset"))
    raw = json.loads(val_path.read_text())

    by_country: dict[str, list[dict]] = defaultdict(list)
    for item in raw:
        score = float(item.get("Locability Score", 0) or 0)
        if score < 3.5:
            continue
        country, region, city = parse_solution(item.get("solution", ""))
        if not country or not region:
            continue
        m = re.search(r"(images/[^/?#]+\.(?:jpg|jpeg|png))", str(item.get("image_path", "")), re.I)
        if not m:
            continue
        by_country[country].append({
            "rel_img": m.group(1),
            "country": country,
            "region": region,
            "city": city,
            "lat": float(item.get("lat", 0.0)),
            "lng": float(item.get("lng", 0.0)),
            "score": score,
        })

    rng = random.Random(42)
    for c in by_country:
        rng.shuffle(by_country[c])
    countries = sorted(by_country.keys())
    rng.shuffle(countries)

    eval_cands = []
    for c in countries:
        high = [x for x in by_country[c] if x["score"] >= 5.5]
        if high:
            chosen = high[0]
            by_country[c].remove(chosen)
            eval_cands.append(chosen)
            if len(eval_cands) >= 50:
                break

    eval_imgs = {x["rel_img"] for x in eval_cands}

    # Skip first 600 items used in v2 SFT so GRPO sees fresh images too, then gather GRPO pool
    train_pool = []
    while True:
        added = False
        for c in countries:
            if by_country[c]:
                item = by_country[c].pop()
                if item["rel_img"] not in eval_imgs:
                    train_pool.append(item)
                added = True
        if not added:
            break

    # Prefer fresh items [600:] first, then wrap if needed
    grpo_cands = (train_pool[600:] + train_pool[:600])[:n_grpo_target]

    # Download eval + grpo + ensure SFT trace images are cached locally
    sft_raw = []
    if TRACES_PATH.exists():
        sft_raw = [clean_completed_trace(json.loads(l)) for l in TRACES_PATH.read_text().splitlines() if l.strip()]

    print(f"   Downloading {len(eval_cands)} eval + {len(grpo_cands)} GRPO + {len(sft_raw)} SFT images in parallel...")
    all_jobs = (
        [("eval", x) for x in eval_cands]
        + [("grpo", x) for x in grpo_cands]
        + [("sft", x) for x in sft_raw]
    )
    eval_ready, grpo_ready, sft_ready = [], [], []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(download_one, x): tag for tag, x in all_jobs}
        for fut in as_completed(futs):
            res = fut.result()
            if res is None:
                continue
            tag = futs[fut]
            if tag == "eval":
                eval_ready.append(res)
            elif tag == "grpo":
                grpo_ready.append(res)
            else:
                sft_ready.append(res)

    print(f"   Ready: eval={len(eval_ready)}, grpo={len(grpo_ready)}, sft={len(sft_ready)}")
    return eval_ready, grpo_ready, sft_ready


def make_prompt_for_item(ex: dict, mode: str, all_pool: list[dict], rng: random.Random) -> str:
    if mode == "locked":
        return (
            f"Confirmed country: {ex['country']}. Ignore country-level identification and dig down sub-nationally:\n"
            f"1. Sub-National Visual Clues (regional signage, architecture, poles, roads, terrain, vegetation)\n"
            f"2. Regional & Local Assessment (Region/State, City/Area, and Coordinates: lat, lng)."
        )
    if mode == "closed_loop":
        # Pick 2 distractors (prefer same country or nearby coordinates)
        same_c = [p for p in all_pool if p["country"] == ex["country"] and p["region"] != ex["region"]]
        others = same_c if len(same_c) >= 2 else [p for p in all_pool if p["rel_img"] != ex["rel_img"]]
        dists = rng.sample(others, min(2, len(others)))
        cands = [ex] + dists
        rng.shuffle(cands)
        lines = []
        for idx, c in enumerate(cands):
            letter = ["A", "B", "C"][idx]
            city = c["city"] or c["region"]
            lines.append(f"({letter}) {city}, {c['region']}, {c['country']} (~{c['lat']:.2f}, {c['lng']:.2f})")
        return (
            "AutoBolt Top-3 Visual Candidates (Closed-Loop Verification Challenge):\n"
            + "\n".join(lines)
            + "\nTask: Inspect the image strictly for visible signs, scripts, poles, road markings, architecture, and climate. "
            "Confirm the best-supported candidate or reject all three, and conclude with Country, Region/State, City/Area, and Coordinates: lat, lng."
        )
    return UNCONSTRAINED_PROMPT


def compute_geo_reward(text: str, ex: dict) -> float:
    low = text.lower()
    coords = parse_lat_lng(text)
    format_ok = 1.0 if coords is not None else 0.0
    country_hit = 1.0 if ex["country"].lower() in low else 0.0
    reg_parts = [p.strip().lower() for p in re.split(r"[,/]", ex["region"]) if len(p.strip()) >= 3]
    region_hit = 1.0 if (any(p in low for p in reg_parts) or (ex["city"] and len(ex["city"]) >= 3 and ex["city"].lower() in low)) else 0.0
    dist_score = 0.0
    if coords is not None:
        d_km = haversine_km(ex["lat"], ex["lng"], coords[0], coords[1])
        dist_score = math.exp(-d_km / 250.0)
    return 0.20 * format_ok + 0.25 * country_hit + 0.30 * region_hit + 0.50 * dist_score


def eval_split(model, processor, eval_items: list[dict], region_locked: bool = False, batch_size: int = 4) -> dict:
    processor.tokenizer.padding_side = "left"
    country_hits = 0
    region_hits = 0
    errors_km = []

    for start in range(0, len(eval_items), batch_size):
        batch = eval_items[start : start + batch_size]
        imgs, texts = [], []
        for ex in batch:
            prompt = (
                f"Confirmed country: {ex['country']}. Ignore country-level identification and dig down sub-nationally:\n"
                f"1. Sub-National Visual Clues (regional signage, architecture, poles, roads, terrain, vegetation)\n"
                f"2. Regional & Local Assessment (Region/State, City/Area, and Coordinates: lat, lng)."
                if region_locked
                else UNCONSTRAINED_PROMPT
            )
            img = resize_img(Path(ex["img_path"]))
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs.append(img)

        inp = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=240, do_sample=False)
        decoded = processor.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)

        for ex, ans in zip(batch, decoded):
            low = ans.lower()
            if ex["country"].lower() in low:
                country_hits += 1
            reg_parts = [p.strip().lower() for p in re.split(r"[,/]", ex["region"]) if len(p.strip()) >= 3]
            if any(p in low for p in reg_parts) or (ex["city"] and len(ex["city"]) >= 3 and ex["city"].lower() in low):
                region_hits += 1
            coords = parse_lat_lng(ans)
            if coords is not None:
                errors_km.append(haversine_km(ex["lat"], ex["lng"], coords[0], coords[1]))

    n = max(1, len(eval_items))
    errors_km.sort()
    med_km = errors_km[len(errors_km) // 2] if errors_km else None
    return {
        "n": len(eval_items),
        "countryAccPct": round(country_hits / n * 100.0, 1),
        "regionOrCityHitPct": round(region_hits / n * 100.0, 1),
        "coordsParsedPct": round(len(errors_km) / n * 100.0, 1),
        "medianErrorKm": round(med_km, 1) if med_km is not None else None,
        "within200KmPct": round(sum(1 for d in errors_km if d <= 200) / n * 100.0, 1),
        "within750KmPct": round(sum(1 for d in errors_km if d <= 750) / n * 100.0, 1),
    }


def compute_completion_logprobs(model, full_inputs: dict, prompt_len: int, completion_ids: torch.Tensor, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-token logprobs [G, T_comp] and valid mask [G, T_comp]."""
    out = model(**full_inputs, use_cache=False)
    # logits[:, prompt_len-1 : -1] predicts full_inputs["input_ids"][:, prompt_len:]
    logits = out.logits[:, prompt_len - 1 : -1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)
    valid_mask = (completion_ids != pad_id).float()
    return tok_lp, valid_mask


class DecoderMergedWrapper(nn.Module):
    def __init__(self, lm: nn.Module, lm_head: nn.Module, num_layers: int, kv_io_dtype: torch.dtype, logits_io_dtype: torch.dtype):
        super().__init__()
        self.lm = lm
        self.lm_head = lm_head
        self.num_layers = num_layers
        self.kv_io_dtype = kv_io_dtype
        self.logits_io_dtype = logits_io_dtype

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, position_ids: torch.Tensor, *past_key_values_flat: torch.Tensor):
        cache = DynamicCache()
        for i in range(self.num_layers):
            cache.update(past_key_values_flat[2 * i].to(torch.float16), past_key_values_flat[2 * i + 1].to(torch.float16), i)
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


def export_and_push_onnx(merged_dir: Path, bench: dict, hf_token: str) -> None:
    print("\n=== EXPORTING v3 DECODER TO Q4F16 ONNX & PUSHING TO HF HUB ===")
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "onnx").mkdir(parents=True, exist_ok=True)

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
        p = Path(hf_hub_download(ONNX_BASE_ID, rf))
        dst = OUT_DIR / rf
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)

    ref_dec_path = Path(hf_hub_download(ONNX_BASE_ID, "onnx/decoder_model_merged_q4f16.onnx"))
    ref_dec = onnx.load(str(ref_dec_path), load_external_data=False)
    ref_in = {i.name: i.type.tensor_type.elem_type for i in ref_dec.graph.input}
    ref_out = {o.name: o.type.tensor_type.elem_type for o in ref_dec.graph.output}
    emb_io_dtype = torch.float16 if ref_in["inputs_embeds"] == onnx.TensorProto.FLOAT16 else torch.float32
    kv_io_dtype = torch.float16 if ref_in["past_key_values.0.key"] == onnx.TensorProto.FLOAT16 else torch.float32
    logits_io_dtype = torch.float16 if ref_out["logits"] == onnx.TensorProto.FLOAT16 else torch.float32
    del ref_dec

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(merged_dir), dtype=torch.float16, device_map="cuda")
    model.eval()
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    tc = model.config.text_config if hasattr(model.config, "text_config") else model.config
    num_layers = tc.num_hidden_layers
    num_kv_heads = tc.num_key_value_heads
    head_dim = tc.hidden_size // tc.num_attention_heads

    dec_wrap = DecoderMergedWrapper(lm, model.lm_head, num_layers, kv_io_dtype, logits_io_dtype).eval()
    seq_len, past_len = 8, 4
    dummy_embeds = torch.randn(1, seq_len, tc.hidden_size, dtype=emb_io_dtype, device="cuda")
    dummy_mask = torch.ones(1, past_len + seq_len, dtype=torch.int64, device="cuda")
    dummy_pos = torch.arange(past_len, past_len + seq_len, dtype=torch.int64, device="cuda").view(1, 1, seq_len).expand(3, 1, seq_len).contiguous()
    dummy_past = tuple(torch.randn(1, num_kv_heads, past_len, head_dim, dtype=kv_io_dtype, device="cuda") for _ in range(num_layers * 2))

    input_names = ["inputs_embeds", "attention_mask", "position_ids"]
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

    for f in WORK_DIR.glob("decoder_model_merged_raw*"):
        f.unlink()
    torch.onnx.export(
        dec_wrap,
        (dummy_embeds, dummy_mask, dummy_pos, *dummy_past),
        str(FP16_DEC_PATH),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )
    del model, dec_wrap, lm, dummy_embeds, dummy_mask, dummy_pos, dummy_past
    gc.collect()
    torch.cuda.empty_cache()

    q_code = f"""
import time, onnx
from pathlib import Path
from onnxruntime.quantization import matmul_nbits_quantizer, quant_utils
t0 = time.time()
src = Path({str(FP16_DEC_PATH)!r})
dst = Path({str(OUT_DIR / 'onnx/decoder_model_merged_q4f16.onnx')!r})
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
print(f"Quantized v3 decoder in {{time.time() - t0:.1f}}s!")
"""
    subprocess.check_call([sys.executable, "-c", q_code])
    for f in WORK_DIR.glob("decoder_model_merged_raw*"):
        f.unlink()

    total_mb = sum(f.stat().st_size for f in (OUT_DIR / "onnx").iterdir()) / (1024 * 1024)
    v_u = bench.get("eval50_v3_unconstrained", {})
    v_l = bench.get("eval50_v3_regionLocked", {})
    (OUT_DIR / "README.md").write_text(
        f"""---
license: cc-by-nc-4.0
base_model: Qwen/Qwen2.5-VL-3B-Instruct
datasets:
- ghost233lism/GeoSeek
tags:
- geolocation
- vision-language
- grpo
- onnx
- transformers.js
- webgpu
- qwen2_5_vl
---

# GeoAgent-Qwen2.5-VL-3B-ONNX (v3 · GRPO Haversine RL · Q4F16 WebGPU)

Browser-native **Q4F16 ONNX** geolocation Vision-Language Model distilled from **`ghost233lism/GeoAgent` (7B)** and upgraded via **GRPO Haversine Reinforcement Learning** (`SFT warm-start + GRPO` with continuous `exp(-d_km / 250)` + sub-national + closed-loop verification prompts).

- **Total Q4F16 Size:** `{total_mb/1024:.2f} GB` (`{total_mb:.0f} MB`), every shard `< 2 GB`.
- **v3 50-Country Held-Out (`GeoSeek_Val`):** Unconstrained Country Acc `{v_u.get('countryAccPct', 'n/a')}%`, Coords Parsed `{v_u.get('coordsParsedPct', 'n/a')}%`, Region-Locked Sub-National Hit `{v_l.get('regionOrCityHitPct', 'n/a')}%`, Median Locked Error `{v_l.get('medianErrorKm', 'n/a')} km`.
"""
    )

    api = HfApi(token=hf_token)
    api.upload_folder(
        folder_path=str(OUT_DIR),
        repo_id=TARGET_REPO,
        repo_type="model",
        commit_message="Upload GeoAgent-Qwen2.5-VL-3B v3 (SFT + GRPO Haversine RL, Q4F16 WebGPU)",
    )
    print(f"PUBLISHED v3 to https://huggingface.co/{TARGET_REPO} ({total_mb/1024:.2f} GB)")


def main():
    t_start = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN", "")
    assert hf_token, "HF_TOKEN env var required"

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    n_grpo = 240 if vram_gb >= 22.0 else 120
    eval_bs = 8 if vram_gb >= 35.0 else 4
    print(f"GPU VRAM: {vram_gb:.1f} GB | dtype={dtype} | n_grpo={n_grpo}")

    eval_items, grpo_items, sft_items = prepare_splits(n_grpo_target=n_grpo)

    processor = AutoProcessor.from_pretrained(STUDENT_ID)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(STUDENT_ID, dtype=dtype, device_map="cuda")

    for p in model.parameters():
        p.requires_grad = False
    lm_targets = [
        name for name, mod in model.named_modules()
        if "visual" not in name and isinstance(mod, nn.Linear)
        and any(name.endswith(s) for s in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    ]
    model = get_peft_model(
        model,
        LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", target_modules=lm_targets),
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    # --- STAGE 1: 1-EPOCH SFT WARM-START ON CLEANED TRACES ---
    if sft_items:
        print(f"\n2. Stage 1 SFT Warm-Start on {len(sft_items)} completed GeoAgent CoT traces (1 epoch)...")
        model.config.use_cache = False
        model.train()
        processor.tokenizer.padding_side = "right"
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=SFT_LR, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
        total_sft_steps = max(1, len(sft_items) // SFT_GRAD_ACCUM)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_sft_steps, eta_min=2e-5)

        rng = random.Random(42)
        rng.shuffle(sft_items)
        t_sft = time.time()
        opt.zero_grad()
        step = 0
        run_l, n_l = 0.0, 0
        for i, ex in enumerate(sft_items):
            img = resize_img(Path(ex["img_path"]))
            p_msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ex["prompt"]}]}]
            f_msgs = p_msgs + [{"role": "assistant", "content": [{"type": "text", "text": ex["target"]}]}]
            p_txt = processor.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
            f_txt = processor.apply_chat_template(f_msgs, tokenize=False, add_generation_prompt=False)
            p_len = processor(text=[p_txt], images=[img], return_tensors="pt")["input_ids"].shape[1]
            f_inp = {k: v.to("cuda") for k, v in processor(text=[f_txt], images=[img], return_tensors="pt").items()}
            labels = f_inp["input_ids"].clone()
            labels[:, :p_len] = -100
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(**f_inp, labels=labels)
                loss = out.loss / SFT_GRAD_ACCUM
            if use_bf16:
                loss.backward()
            else:
                scaler.scale(loss).backward()
            run_l += float(out.loss.item())
            n_l += 1
            if (i + 1) % SFT_GRAD_ACCUM == 0 or (i + 1) == len(sft_items):
                if use_bf16:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                else:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 25 == 0 or step == total_sft_steps:
                    print(f"   SFT step {step}/{total_sft_steps} | loss={run_l/max(1,n_l):.4f} | {(time.time()-t_sft)/60:.1f}m")
                    run_l, n_l = 0.0, 0
        del opt, scaler, sched
        torch.cuda.empty_cache()

    # --- STAGE 2: CUSTOM GRPO HAVERSINE RL ---
    print(f"\n3. Stage 2 GRPO Haversine RL on {len(grpo_items)} GeoSeek images (G={GRPO_NUM_GENS})...")
    opt_rl = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=GRPO_LR, weight_decay=0.01)
    scaler_rl = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    rng = random.Random(101)
    t_rl = time.time()
    reward_hist = []

    for step_idx, ex in enumerate(grpo_items):
        mode = ["unconstrained", "locked", "closed_loop"][step_idx % 3]
        prompt = make_prompt_for_item(ex, mode, grpo_items, rng)
        img = resize_img(Path(ex["img_path"]))
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        p_txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        # 1) Rollout G=4 completions
        model.eval()
        model.config.use_cache = True
        processor.tokenizer.padding_side = "left"
        batch_texts = [p_txt] * GRPO_NUM_GENS
        batch_imgs = [img] * GRPO_NUM_GENS
        gen_inp = processor(text=batch_texts, images=batch_imgs, padding=True, return_tensors="pt").to("cuda")
        prompt_len = gen_inp["input_ids"].shape[1]

        with torch.no_grad():
            seq_ids = model.generate(
                **gen_inp,
                max_new_tokens=190,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                pad_token_id=pad_id,
            )

        comp_ids = seq_ids[:, prompt_len:]
        if comp_ids.shape[1] < 4:
            continue
        texts_out = processor.batch_decode(comp_ids, skip_special_tokens=True)
        rewards = torch.tensor([compute_geo_reward(t, ex) for t in texts_out], dtype=torch.float32, device="cuda")
        reward_hist.append(float(rewards.mean().item()))

        r_std = rewards.std()
        if r_std < 1e-4:
            continue
        advantages = (rewards - rewards.mean()) / (r_std + 1e-4)

        # Build full_inputs for forward pass (update attention_mask for generated tokens)
        comp_mask = (comp_ids != pad_id).long()
        full_attn = torch.cat([gen_inp["attention_mask"], comp_mask], dim=1)
        full_inputs = {
            "input_ids": seq_ids,
            "attention_mask": full_attn,
            "pixel_values": gen_inp["pixel_values"],
            "image_grid_thw": gen_inp["image_grid_thw"],
        }

        # 2) Reference logprobs (adapter disabled) and old policy logprobs
        with torch.no_grad():
            with model.disable_adapter():
                ref_lp, valid_mask = compute_completion_logprobs(model, full_inputs, prompt_len, comp_ids, pad_id)
            old_lp, _ = compute_completion_logprobs(model, full_inputs, prompt_len, comp_ids, pad_id)

        # 3) Policy update (micro-batched across G=4 in pairs of 2 to keep T4/L4 VRAM safe)
        model.train()
        model.config.use_cache = False
        opt_rl.zero_grad()
        micro = 2 if vram_gb < 28.0 else GRPO_NUM_GENS
        for mb_start in range(0, GRPO_NUM_GENS, micro):
            mb_end = mb_start + micro
            # Slice pixel_values per image cleanly
            p_per_img = gen_inp["pixel_values"].shape[0] // GRPO_NUM_GENS
            mb_inputs = {
                "input_ids": seq_ids[mb_start:mb_end],
                "attention_mask": full_attn[mb_start:mb_end],
                "pixel_values": gen_inp["pixel_values"][mb_start * p_per_img : mb_end * p_per_img],
                "image_grid_thw": gen_inp["image_grid_thw"][mb_start:mb_end],
            }
            with torch.amp.autocast("cuda", dtype=dtype):
                new_lp, _ = compute_completion_logprobs(
                    model, mb_inputs, prompt_len, comp_ids[mb_start:mb_end], pad_id
                )
            mb_old = old_lp[mb_start:mb_end]
            mb_ref = ref_lp[mb_start:mb_end]
            mb_mask = valid_mask[mb_start:mb_end]
            mb_adv = advantages[mb_start:mb_end].unsqueeze(1)

            ratio = torch.exp(new_lp - mb_old)
            clipped = torch.clamp(ratio, 1.0 - GRPO_CLIP_EPS, 1.0 + GRPO_CLIP_EPS)
            pg_loss = -torch.min(ratio * mb_adv, clipped * mb_adv)
            kl = torch.exp(mb_ref - new_lp) - (mb_ref - new_lp) - 1.0
            tok_loss = (pg_loss + GRPO_KL_BETA * kl) * mb_mask
            loss = (tok_loss.sum() / mb_mask.sum().clamp(min=1.0)) * (micro / GRPO_NUM_GENS)

            if use_bf16:
                loss.backward()
            else:
                scaler_rl.scale(loss).backward()

        if use_bf16:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_rl.step()
        else:
            scaler_rl.unscale_(opt_rl)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler_rl.step(opt_rl)
            scaler_rl.update()
        opt_rl.zero_grad()

        if (step_idx + 1) % 20 == 0 or (step_idx + 1) == len(grpo_items):
            avg_r = sum(reward_hist[-20:]) / max(1, len(reward_hist[-20:]))
            print(f"   GRPO {step_idx+1}/{len(grpo_items)} | mean_reward={avg_r:.3f} | {(time.time()-t_rl)/60:.1f}m")

    # --- STAGE 3: MERGE, BENCHMARK ON EVAL_50, SAVE <2GB SHARDS & PUSH ---
    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    model = model.merge_and_unload()
    del opt_rl, scaler_rl
    gc.collect()
    torch.cuda.empty_cache()

    print("\n4. Evaluating v3 on 50 held-out GeoSeek_Val images...")
    v3_u = eval_split(model, processor, eval_items, region_locked=False, batch_size=eval_bs)
    v3_l = eval_split(model, processor, eval_items, region_locked=True, batch_size=eval_bs)
    bench = {
        "trainSft": len(sft_items),
        "trainGrpo": len(grpo_items),
        "eval50_v3_unconstrained": v3_u,
        "eval50_v3_regionLocked": v3_l,
    }
    BENCH_PATH.write_text(json.dumps(bench, indent=2))
    print("=== v3 HELD-OUT 50-IMAGE BENCHMARK ===")
    print(json.dumps(bench, indent=2))

    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    # Use max_shard_size="2GB" so T4 12 GB RAM never spikes!
    model.save_pretrained(MERGED_DIR, max_shard_size="2GB")
    processor.save_pretrained(MERGED_DIR)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    export_and_push_onnx(MERGED_DIR, bench, hf_token)
    print(f"\nPhase 2 v3 complete in {(time.time() - t_start)/60:.1f} min!")


if __name__ == "__main__":
    main()
