"""Phase 4: Train a compact Macro-Region GRPO Micro-LoRA Pack (rank=8, ~20.1 MiB FP16)
on top of the GeoAgent-3B base checkpoint and pack it into `<pack_id>.lora.f16.bin`.

Usage:
  python scripts/train/train_regional_lora.py \
    --pack east-asia \
    --base-model /content/geoagent_v3/merged_3b_v3 \
    --manifest /content/geoagent_v3/lora_base_onnx/lora_manifest.json \
    --samples 250 \
    --reward-scale-km 50 \
    --push
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

DATASET_ID = "ghost233lism/GeoSeek"
TARGET_REPO = "kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX"
MAX_PIXELS = 336 * 336

MACRO_REGIONS = {
    "east-asia": {
        "title": "East Asia",
        "countries": {"JP", "KR", "TW", "HK", "MO", "CN", "MN"},
        "names": {"japan", "south korea", "north korea", "korea", "taiwan", "hong kong", "macau", "china", "mongolia"},
    },
    "north-america": {
        "title": "North America",
        "countries": {"US", "CA", "GL", "BM"},
        "names": {"united states", "usa", "canada", "greenland", "bermuda"},
    },
    "west-central-eu": {
        "title": "Western & Central Europe",
        "countries": {"FR", "DE", "GB", "IE", "ES", "PT", "IT", "CH", "AT", "NL", "BE", "LU", "DK", "NO", "SE", "FI", "IS", "AD", "MC", "LI", "SM", "MT"},
        "names": {
            "france", "germany", "united kingdom", "uk", "ireland", "spain", "portugal", "italy",
            "switzerland", "austria", "netherlands", "belgium", "luxembourg", "denmark", "norway",
            "sweden", "finland", "iceland", "andorra", "monaco", "liechtenstein", "san marino",
            "malta", "faroe islands", "gibraltar", "isle of man", "jersey",
        },
    },
    "east-eu-cis": {
        "title": "Eastern Europe, Balkans & CIS",
        "countries": {"PL", "CZ", "SK", "HU", "RO", "BG", "GR", "HR", "SI", "RS", "BA", "ME", "MK", "AL", "EE", "LV", "LT", "UA", "BY", "MD", "RU", "GE", "AM", "AZ", "KZ", "KG", "UZ", "CY"},
        "names": {
            "poland", "czechia", "czech republic", "slovakia", "hungary", "romania", "bulgaria",
            "greece", "croatia", "slovenia", "serbia", "bosnia", "bosnia and herzegovina",
            "montenegro", "north macedonia", "albania", "kosovo", "estonia", "latvia", "lithuania",
            "ukraine", "belarus", "moldova", "russia", "abkhazia", "georgia", "armenia",
            "azerbaijan", "kazakhstan", "kyrgyzstan", "uzbekistan", "tajikistan", "cyprus",
            "northern cyprus / cyprus", "sovereign base areas of akrotiri and dhekelia",
        },
    },
    "latam": {
        "title": "Latin America & Caribbean",
        "countries": {"MX", "GT", "BZ", "HN", "SV", "NI", "CR", "PA", "CU", "JM", "HT", "DO", "PR", "BR", "AR", "CL", "CO", "PE", "EC", "BO", "UY", "PY", "VE"},
        "names": {
            "mexico", "guatemala", "belize", "honduras", "el salvador", "nicaragua", "costa rica",
            "panama", "cuba", "jamaica", "haiti", "dominican republic", "puerto rico", "bahamas",
            "barbados", "dominica", "grenada", "saint kitts and nevis", "saint lucia", "anguilla",
            "british virgin islands", "turks and caicos islands", "curacao", "brazil", "argentina",
            "chile", "colombia", "peru", "ecuador", "bolivia", "uruguay", "paraguay", "venezuela",
            "guyana", "suriname", "falkland islands",
        },
    },
    "sea-oceania": {
        "title": "SE Asia & Oceania",
        "countries": {"TH", "VN", "ID", "MY", "PH", "SG", "KH", "LA", "MM", "AU", "NZ"},
        "names": {
            "thailand", "vietnam", "indonesia", "malaysia", "philippines", "singapore", "brunei",
            "east timor", "cambodia", "laos", "myanmar", "australia", "new zealand",
            "papua new guinea", "fiji", "samoa", "solomon islands", "vanuatu", "kiribati",
        },
    },
    "south-asia": {
        "title": "South Asia",
        "countries": {"IN", "LK", "BD", "NP", "BT", "PK"},
        "names": {"india", "sri lanka", "bangladesh", "nepal", "bhutan", "pakistan", "maldives", "afghanistan"},
    },
    "mena-africa": {
        "title": "MENA & Africa",
        "countries": {"TR", "IL", "PS", "JO", "AE", "SA", "QA", "OM", "LB", "MA", "TN", "EG", "ZA", "KE", "NG", "GH", "SN", "BW", "SZ", "LS", "NA", "UG", "TZ", "RW", "ET", "MG"},
        "names": {
            "turkey", "israel", "palestinian", "palestinian territory", "jordan",
            "united arab emirates", "saudi arabia", "qatar", "bahrain", "kuwait", "oman",
            "lebanon", "iran", "morocco", "tunisia", "algeria", "libya", "egypt", "sudan",
            "south africa", "kenya", "nigeria", "niger", "ghana", "senegal", "the gambia",
            "mali", "mauritania", "cape verde", "guinea-bissau", "sierra leone", "liberia",
            "burkina faso", "benin", "togo", "equatorial guinea", "gabon", "congo-brazzaville",
            "democratic republic of the congo", "chad", "central african republic",
            "são tomé and príncipe", "eritrea", "djibouti", "somalia", "comoros", "mauritius",
            "botswana", "eswatini", "lesotho", "namibia", "uganda", "tanzania", "rwanda",
            "burundi", "ethiopia", "madagascar", "malawi", "mozambique", "zambia", "zimbabwe",
        },
    },
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def parse_lat_lng(text: str) -> tuple[float, float] | None:
    m = re.search(r"(-?\d{1,2}\.\d{1,6})\s*°?\s*([NS])?\s*[,/\s]+\s*(-?\d{1,3}\.\d{1,6})\s*°?\s*([EW])?", text, re.I)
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


def download_one(ex: dict) -> dict | None:
    try:
        local_p = Path(hf_hub_download(DATASET_ID, ex["rel_img"], repo_type="dataset"))
        with Image.open(local_p) as im:
            im.verify()
        ex["img_path"] = str(local_p)
        return ex
    except Exception:
        return None


def load_regional_split(pack_id: str, max_samples: int) -> tuple[list[dict], list[dict]]:
    meta = MACRO_REGIONS[pack_id]
    val_path = Path(hf_hub_download(DATASET_ID, "GeoSeek_Val.json", repo_type="dataset"))
    raw = json.loads(val_path.read_text())

    matches = []
    for item in raw:
        country, region, city = parse_solution(item.get("solution", ""))
        if not country or not region:
            continue
        cl = country.lower().strip()
        if cl not in meta["names"]:
            continue
        m = re.search(r"(images/[^/?#]+\.(?:jpg|jpeg|png))", str(item.get("image_path", "")), re.I)
        if not m:
            continue
        matches.append({
            "rel_img": m.group(1),
            "country": country,
            "region": region,
            "city": city,
            "lat": float(item.get("lat", 0.0)),
            "lng": float(item.get("lng", 0.0)),
            "score": float(item.get("Locability Score", 0) or 0),
        })

    rng = random.Random(hash(pack_id) & 0xFFFFFFFF)
    rng.shuffle(matches)
    n_eval = min(20, max(6, len(matches) // 6))
    eval_cands = matches[:n_eval]
    train_cands = matches[n_eval : n_eval + max_samples]

    print(f"[{pack_id}] Matched {len(matches)} regional GeoSeek images -> {len(train_cands)} train, {len(eval_cands)} eval")
    all_jobs = [("eval", x) for x in eval_cands] + [("train", x) for x in train_cands]
    eval_ready, train_ready = [], []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(download_one, x): tag for tag, x in all_jobs}
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                (eval_ready if futs[fut] == "eval" else train_ready).append(res)
    return train_ready, eval_ready


def make_regional_prompt(ex: dict) -> str:
    return (
        f"Confirmed country: {ex['country']}. Ignore country-level identification and dig down sub-nationally:\n"
        f"1. Sub-National Visual Clues (regional signage, architecture, poles, roads, terrain, vegetation)\n"
        f"2. Regional & Local Assessment (Region/State, City/Area, and Coordinates: lat, lng)."
    )


def compute_regional_reward(text: str, ex: dict, scale_km: float) -> float:
    low = text.lower()
    coords = parse_lat_lng(text)
    format_ok = 1.0 if coords is not None else 0.0
    reg_parts = [p.strip().lower() for p in re.split(r"[,/]", ex["region"]) if len(p.strip()) >= 3]
    region_hit = 1.0 if (any(p in low for p in reg_parts) or (ex["city"] and len(ex["city"]) >= 3 and ex["city"].lower() in low)) else 0.0
    dist_score = 0.0
    if coords is not None:
        d_km = haversine_km(ex["lat"], ex["lng"], coords[0], coords[1])
        dist_score = math.exp(-d_km / scale_km)
    return 0.20 * format_ok + 0.35 * region_hit + 0.65 * dist_score


def eval_regional(model, processor, eval_items: list[dict], batch_size: int = 4) -> dict:
    processor.tokenizer.padding_side = "left"
    region_hits = 0
    errors_km = []
    for start in range(0, len(eval_items), batch_size):
        batch = eval_items[start : start + batch_size]
        imgs, texts = [], []
        for ex in batch:
            img = resize_img(Path(ex["img_path"]))
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": make_regional_prompt(ex)}]}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs.append(img)
        inp = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=200, do_sample=False)
        decoded = processor.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        for ex, ans in zip(batch, decoded):
            low = ans.lower()
            reg_parts = [p.strip().lower() for p in re.split(r"[,/]", ex["region"]) if len(p.strip()) >= 3]
            if any(p in low for p in reg_parts) or (ex["city"] and len(ex["city"]) >= 3 and ex["city"].lower() in low):
                region_hits += 1
            coords = parse_lat_lng(ans)
            if coords is not None:
                errors_km.append(haversine_km(ex["lat"], ex["lng"], coords[0], coords[1]))
    n = max(1, len(eval_items))
    errors_km.sort()
    return {
        "n": len(eval_items),
        "regionOrCityHitPct": round(region_hits / n * 100.0, 1),
        "coordsParsedPct": round(len(errors_km) / n * 100.0, 1),
        "medianErrorKm": round(errors_km[len(errors_km) // 2], 1) if errors_km else None,
    }


def compute_completion_logprobs(model, full_inputs: dict, prompt_len: int, completion_ids: torch.Tensor, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    out = model(**full_inputs, use_cache=False)
    logits = out.logits[:, prompt_len - 1 : -1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)
    valid_mask = (completion_ids != pad_id).float()
    return tok_lp, valid_mask


def pack_peft_lora_to_flat_f16(peft_model, manifest: dict, lora_alpha: float) -> np.ndarray:
    """Pack PEFT A & B weights in exact lora_manifest.json order, baking alpha/rank scaling into B."""
    rank = int(manifest["rank"])
    scale = lora_alpha / rank
    flat = np.zeros(int(manifest["totalElements"]), dtype=np.float16)

    named_mods = dict(peft_model.named_modules())
    for entry in manifest["entries"]:
        layer_idx = entry["layer"]
        mod_rel = entry["module"]
        # Locate PEFT wrapper module matching `layers.{layer_idx}.{mod_rel}`
        suffix = f"layers.{layer_idx}.{mod_rel}"
        matched = None
        for mname, mod in named_mods.items():
            if mname.endswith(suffix) and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                matched = mod
                break
        if matched is None:
            raise RuntimeError(f"Could not find PEFT LoRA module ending with {suffix}")

        a_w = matched.lora_A["default"].weight.detach().cpu().to(torch.float16).numpy().reshape(-1)
        b_w = (matched.lora_B["default"].weight.detach().cpu().float() * scale).to(torch.float16).numpy().reshape(-1)
        assert len(a_w) == entry["lenA"] and len(b_w) == entry["lenB"]
        flat[entry["offsetA"] : entry["offsetA"] + entry["lenA"]] = a_w
        flat[entry["offsetB"] : entry["offsetB"] + entry["lenB"]] = b_w

    return flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, choices=sorted(MACRO_REGIONS.keys()))
    ap.add_argument("--base-model", type=str, default="/content/geoagent_v3/merged_3b_v3")
    ap.add_argument("--manifest", type=Path, default=Path("/content/geoagent_v3/lora_base_onnx/lora_manifest.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/geoagent_v3/packs"))
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--reward-scale-km", type=float, default=50.0)
    ap.add_argument("--samples", type=int, default=90)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    assert int(manifest["rank"]) == args.rank

    train_items, eval_items = load_regional_split(args.pack, args.samples)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    eval_bs = 8 if vram_gb >= 35.0 else 4

    processor = AutoProcessor.from_pretrained(args.base_model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.base_model, dtype=dtype, device_map="cuda")
    for p in model.parameters():
        p.requires_grad = False

    lm_targets = [
        name for name, mod in model.named_modules()
        if "visual" not in name and isinstance(mod, nn.Linear)
        and any(name.endswith(s) for s in ("q_proj", "v_proj", "o_proj", "gate_proj", "down_proj"))
    ]
    lora_alpha = float(args.rank * 2)
    model = get_peft_model(
        model,
        LoraConfig(r=args.rank, lora_alpha=int(lora_alpha), lora_dropout=0.0, bias="none", target_modules=lm_targets),
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Stage 1: Regional SFT anchor (brief 1 epoch on exact sub-national location target)
    print(f"[{args.pack}] Brief SFT warm-start on {len(train_items)} regional images...")
    model.train()
    model.config.use_cache = False
    processor.tokenizer.padding_side = "right"
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=8e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    opt.zero_grad()
    for idx, ex in enumerate(train_items):
        img = resize_img(Path(ex["img_path"]))
        prompt = make_regional_prompt(ex)
        city = ex["city"] or ex["region"]
        target = (
            f"### 1. Sub-National Visual Clues\n"
            f"Regional infrastructure, signage, and terrain cues point to {ex['region']} in {ex['country']}.\n\n"
            f"### 2. Regional & Local Assessment\n"
            f"- **Region/State:** {ex['region']}\n"
            f"- **City/Area:** {city}\n"
            f"- **Coordinates:** {ex['lat']:.3f}, {ex['lng']:.3f}"
        )
        p_msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        f_msgs = p_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target}]}]
        p_len = processor(text=[processor.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)], images=[img], return_tensors="pt")["input_ids"].shape[1]
        f_inp = {k: v.to("cuda") for k, v in processor(text=[processor.apply_chat_template(f_msgs, tokenize=False, add_generation_prompt=False)], images=[img], return_tensors="pt").items()}
        labels = f_inp["input_ids"].clone()
        labels[:, :p_len] = -100
        with torch.amp.autocast("cuda", dtype=dtype):
            loss = model(**f_inp, labels=labels).loss / 8
        if use_bf16:
            loss.backward()
        else:
            scaler.scale(loss).backward()
        if (idx + 1) % 8 == 0 or (idx + 1) == len(train_items):
            if use_bf16:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            else:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            opt.zero_grad()

    # Stage 2: Tight Regional GRPO Haversine RL (G=4 rollouts/image)
    grpo_subset = train_items[: min(48, len(train_items))]
    print(f"[{args.pack}] Running tight GRPO ({args.reward_scale_km:.0f} km scale) on {len(grpo_subset)} images...")
    opt_rl = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5)
    scaler_rl = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    G = 4

    for step_idx, ex in enumerate(grpo_subset):
        img = resize_img(Path(ex["img_path"]))
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": make_regional_prompt(ex)}]}]
        p_txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        model.eval()
        model.config.use_cache = True
        processor.tokenizer.padding_side = "left"
        gen_inp = processor(text=[p_txt] * G, images=[img] * G, padding=True, return_tensors="pt").to("cuda")
        prompt_len = gen_inp["input_ids"].shape[1]
        with torch.no_grad():
            seq_ids = model.generate(**gen_inp, max_new_tokens=160, do_sample=True, temperature=0.85, top_p=0.95, pad_token_id=pad_id)
        comp_ids = seq_ids[:, prompt_len:]
        if comp_ids.shape[1] < 4:
            continue
        outs_txt = processor.batch_decode(comp_ids, skip_special_tokens=True)
        rewards = torch.tensor([compute_regional_reward(t, ex, args.reward_scale_km) for t in outs_txt], dtype=torch.float32, device="cuda")
        if rewards.std() < 1e-4:
            continue
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

        full_attn = torch.cat([gen_inp["attention_mask"], (comp_ids != pad_id).long()], dim=1)
        full_inputs = {
            "input_ids": seq_ids,
            "attention_mask": full_attn,
            "pixel_values": gen_inp["pixel_values"],
            "image_grid_thw": gen_inp["image_grid_thw"],
        }
        with torch.no_grad():
            with model.disable_adapter():
                ref_lp, valid_mask = compute_completion_logprobs(model, full_inputs, prompt_len, comp_ids, pad_id)
            old_lp, _ = compute_completion_logprobs(model, full_inputs, prompt_len, comp_ids, pad_id)

        model.train()
        model.config.use_cache = False
        opt_rl.zero_grad()
        micro = 2 if vram_gb < 28.0 else G
        p_per_img = gen_inp["pixel_values"].shape[0] // G
        for mb in range(0, G, micro):
            me = mb + micro
            mb_in = {
                "input_ids": seq_ids[mb:me],
                "attention_mask": full_attn[mb:me],
                "pixel_values": gen_inp["pixel_values"][mb * p_per_img : me * p_per_img],
                "image_grid_thw": gen_inp["image_grid_thw"][mb:me],
            }
            with torch.amp.autocast("cuda", dtype=dtype):
                new_lp, _ = compute_completion_logprobs(model, mb_in, prompt_len, comp_ids[mb:me], pad_id)
            ratio = torch.exp(new_lp - old_lp[mb:me])
            clipped = torch.clamp(ratio, 0.8, 1.2)
            pg = -torch.min(ratio * adv[mb:me].unsqueeze(1), clipped * adv[mb:me].unsqueeze(1))
            kl = torch.exp(ref_lp[mb:me] - new_lp) - (ref_lp[mb:me] - new_lp) - 1.0
            loss = ((pg + 0.02 * kl) * valid_mask[mb:me]).sum() / valid_mask[mb:me].sum().clamp(min=1.0) * (micro / G)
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

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    eval_res = eval_regional(model, processor, eval_items, batch_size=eval_bs)
    print(f"[{args.pack}] Regional Eval ({len(eval_items)} imgs): {eval_res}")

    flat_f16 = pack_peft_lora_to_flat_f16(model, manifest, lora_alpha)
    bin_path = args.out_dir / f"{args.pack}.lora.f16.bin"
    bin_path.write_bytes(flat_f16.tobytes())
    meta_path = args.out_dir / f"{args.pack}.lora.json"
    meta_path.write_text(json.dumps({
        "packId": args.pack,
        "title": MACRO_REGIONS[args.pack]["title"],
        "rank": args.rank,
        "rewardScaleKm": args.reward_scale_km,
        "trainSamples": len(train_items),
        "bytes": bin_path.stat().st_size,
        "eval": eval_res,
    }, indent=2))
    print(f"[{args.pack}] Saved {bin_path.name} ({bin_path.stat().st_size / 1024 / 1024:.2f} MiB) in {(time.time()-t0)/60:.1f} min")

    if args.push:
        tok = os.environ["HF_TOKEN"]
        api = HfApi(token=tok)
        for p in (bin_path, meta_path):
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"packs/{p.name}",
                repo_id=TARGET_REPO,
                repo_type="model",
                commit_message=f"Upload {args.pack} regional GRPO Micro-LoRA pack",
            )
        print(f"[{args.pack}] Pushed to {TARGET_REPO}/packs/{bin_path.name}")

    del model, opt, opt_rl
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
