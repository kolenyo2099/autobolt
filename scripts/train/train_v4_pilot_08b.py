"""Phase 0.2: Gate-0 Feasibility Pilot for AutoBolt v4 (Qwen3.5-0.8B vs Qwen3-VL-2B fallback).

Steps:
  1. Ensure 600 completed GeoAgent-7B CoT traces (`teacher_traces_600_v4.jsonl`) on the exact
     600 GeoSeek_Val warm-start images (downloaded from `kolenyo/autobolt-v4-data` if cached,
     else synthesized via `ghost233lism/GeoAgent` 7B and uploaded for reuse).
  2. Distill `--model-id` (default `Qwen/Qwen3.5-0.8B`) via Stage 1 SFT (600 traces) +
     Stage 2 Haversine GRPO (240 GeoSeek_Val images, disjoint from eval_50 & regional_eval_v4).
  3. Benchmark Base v4 on `eval_50` (Unconstrained + Region-Locked).
  4. Train a 1-region `east-asia` LoRA pilot (r=16 for 0.8B, r=8 for 2B) on fresh GeoSeek
     `east-asia` training images and run `eval_regional_ab.py` (`Base` vs `Base + east-asia`)
     on the frozen `east-asia` regional eval split.
  5. Print explicit Gate-0 Decision (`STAY_OPTION_B` vs `PIVOT_OPTION_A`) and save JSON report.
"""

from __future__ import annotations

import argparse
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from scripts.common.geo_utils import (  # noqa: E402
    SpatialGridIndex,
    UNCONSTRAINED_PROMPT,
    country_matches,
    haversine_km,
    make_adversarial_prompt,
    make_locked_prompt,
    parse_lat_lng,
    reconstruct_geoseek_splits,
    region_or_city_matches,
)
from scripts.eval.eval_regional_ab import (  # noqa: E402
    ensure_eval_bundle,
    resize_aligned,
    run_eval_mode,
    compute_deltas,
)

GEOSEEK_REPO = "ghost233lism/GeoSeek"
TEACHER_REPO = "ghost233lism/GeoAgent"
DATA_REPO = "kolenyo/autobolt-v4-data"


def get_lora_targets(model: nn.Module, is_qwen35: bool) -> list[str]:
    if is_qwen35:
        suffixes = ("in_proj_qkv", "out_proj", "q_proj", "v_proj", "o_proj", "gate_proj", "down_proj")
    else:
        suffixes = ("q_proj", "v_proj", "o_proj", "gate_proj", "down_proj")
    targets = []
    for name, mod in model.named_modules():
        if "visual" in name or "mtp" in name or "lm_head" in name:
            continue
        if "language_model.layers" not in name and not re.search(r"(^|\.)layers\.\d+\.", name):
            continue
        if isinstance(mod, nn.Linear) and any(name.endswith(f".{s}") for s in suffixes):
            targets.append(name)
    return sorted(targets)


def clean_and_finalize_trace(raw_txt: str, ex: dict) -> str:
    txt = str(raw_txt or "").strip()
    m = list(re.finditer(r"[.!?](?:\s|$)", txt))
    if m:
        txt = txt[: m[-1].end()].strip()
    city = ex.get("city") or ex.get("region") or ex.get("country")
    footer = (
        f"\n\n### Location Assessment\n"
        f"- **Country:** {ex['country']}\n"
        f"- **Region/State:** {ex['region']}\n"
        f"- **City/Area:** {city}\n"
        f"- **Coordinates:** {ex['lat']:.3f}, {ex['lng']:.3f}"
    )
    if "coordinates:" not in txt.lower():
        txt = txt + footer
    return txt


def download_geoseek_images(items: list[dict]) -> list[dict]:
    def _dl(ex: dict) -> dict | None:
        try:
            lp = Path(hf_hub_download(GEOSEEK_REPO, ex["rel_img"], repo_type="dataset"))
            with Image.open(lp) as im:
                im.verify()
            out = dict(ex)
            out["img_path"] = str(lp)
            return out
        except Exception:
            return None

    ready = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_dl, x) for x in items]
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None:
                ready.append(r)
    return ready


def ensure_teacher_traces(
    sft_pool: list[dict],
    work_dir: Path,
    hf_token: str | None,
) -> list[dict]:
    traces_local = work_dir / "teacher_traces_600_v4.jsonl"
    if not traces_local.exists():
        try:
            dl = Path(hf_hub_download(DATA_REPO, "teacher_traces_600_v4.jsonl", repo_type="dataset"))
            traces_local.write_bytes(dl.read_bytes())
            print(f"Loaded cached 600 teacher traces from {DATA_REPO}")
        except Exception:
            pass

    if traces_local.exists():
        recs = [json.loads(l) for l in traces_local.read_text().splitlines() if l.strip()]
        if len(recs) >= 500:
            # Ensure local image paths exist
            recs = download_geoseek_images(recs)
            return recs

    print(f"Synthesizing {len(sft_pool)} teacher CoT traces via {TEACHER_REPO} (7B)...")
    ready = download_geoseek_images(sft_pool)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    major_cc, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major_cc >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    t_proc = AutoProcessor.from_pretrained(TEACHER_REPO)
    t_proc.tokenizer.padding_side = "left"
    if vram_gb < 20.0:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
        )
        t_model = AutoModelForImageTextToText.from_pretrained(
            TEACHER_REPO, quantization_config=bnb_cfg, device_map="auto"
        )
    else:
        t_model = AutoModelForImageTextToText.from_pretrained(
            TEACHER_REPO, torch_dtype=dtype, device_map="cuda"
        )
    t_model.eval()

    rng = random.Random(77)
    out_recs: list[dict] = []
    bs = 12 if torch.cuda.get_device_properties(0).total_memory >= 35 * 1024**3 else 10
    t0 = time.time()

    for start in range(0, len(ready), bs):
        batch = ready[start : start + bs]
        imgs, texts, prompts, modes = [], [], [], []
        for idx_b, ex in enumerate(batch):
            mode = ["unconstrained", "locked", "closed_loop"][(start + idx_b) % 3]
            if mode == "locked":
                prompt = make_locked_prompt(ex["country"])
            elif mode == "closed_loop":
                # Mix wrong_A / standard / none_match so student learns rejection too
                same_c = [p for p in ready if p["country"] == ex["country"] and p["region"] != ex["region"]]
                pool_d = same_c if len(same_c) >= 3 else [p for p in ready if p["rel_img"] != ex["rel_img"]]
                dists = rng.sample(pool_d, min(3, len(pool_d)))
                cands = [
                    {"country": d["country"], "region": d["region"], "city": d["city"] or d["region"], "lat": d["lat"], "lng": d["lng"], "sourceLabel": "GeoNames City"}
                    for d in dists[:3]
                ]
                if (start + idx_b) % 6 != 5 and len(cands) >= 2:
                    pos = 1 if (start + idx_b) % 2 == 0 else rng.choice([0, 1, 2])
                    cands[pos] = {"country": ex["country"], "region": ex["region"], "city": ex["city"] or ex["region"], "lat": ex["lat"], "lng": ex["lng"], "sourceLabel": "StreetCLIP Admin-1"}
                prompt = make_adversarial_prompt(cands)
            else:
                prompt = UNCONSTRAINED_PROMPT

            img = resize_aligned(Path(ex["img_path"]), max_pixels=384 * 384, align=28)
            gt_hint = (
                f"{prompt}\n\n[Ground-Truth Verification Reference (do NOT mention this hint directly; "
                f"cite only genuinely visible clues supporting it): {ex['city'] or ex['region']}, {ex['region']}, {ex['country']}]"
            )
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": gt_hint}]}]
            texts.append(t_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs.append(img)
            prompts.append(prompt)
            modes.append(mode)

        inp = t_proc(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = t_model.generate(**inp, max_new_tokens=220, do_sample=False, repetition_penalty=1.08)
        decoded = t_proc.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)

        for ex, prompt, mode, raw_ans in zip(batch, prompts, modes, decoded):
            rec = {
                "rel_img": ex["rel_img"],
                "country": ex["country"],
                "region": ex["region"],
                "city": ex["city"],
                "lat": ex["lat"],
                "lng": ex["lng"],
                "mode": mode,
                "prompt": prompt,
                "target": clean_and_finalize_trace(raw_ans, ex),
                "img_path": ex["img_path"],
            }
            out_recs.append(rec)

        if (start // bs + 1) % 4 == 0 or start + bs >= len(ready):
            print(f"   Teacher traces: {len(out_recs)}/{len(ready)} ({(time.time()-t0)/60:.1f}m)", flush=True)

    del t_model, t_proc
    gc.collect()
    torch.cuda.empty_cache()

    serializable = [{k: v for k, v in r.items() if k != "img_path"} for r in out_recs]
    traces_local.write_text("\n".join(json.dumps(r) for r in serializable) + "\n")
    if hf_token:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=DATA_REPO, repo_type="dataset", exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(traces_local),
            path_in_repo="teacher_traces_600_v4.jsonl",
            repo_id=DATA_REPO,
            repo_type="dataset",
            commit_message="Upload 600 grounded GeoAgent-7B CoT traces for v4",
        )
        print(f"Uploaded teacher_traces_600_v4.jsonl to {DATA_REPO}")
    return out_recs


def compute_completion_logprobs(model, full_inputs: dict, prompt_len: int, completion_ids: torch.Tensor, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    out = model(**full_inputs, use_cache=False)
    logits = out.logits[:, prompt_len - 1 : -1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)
    valid_mask = (completion_ids != pad_id).float()
    return tok_lp, valid_mask


def run_sft_epoch(
    model,
    processor,
    items: list[dict],
    is_qwen35: bool,
    align: int,
    max_pixels: int,
    lr: float,
    grad_accum: int,
    dtype: torch.dtype,
    use_bf16: bool,
    label: str,
) -> None:
    model.train()
    model.config.use_cache = False
    processor.tokenizer.padding_side = "right"
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    total_steps = max(1, len(items) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.15)
    rng = random.Random(42)
    shuffled = list(items)
    rng.shuffle(shuffled)

    t0 = time.time()
    opt.zero_grad()
    step = 0
    run_l, n_l = 0.0, 0
    chat_p_kw = {"tokenize": False, "add_generation_prompt": True}
    chat_f_kw = {"tokenize": False, "add_generation_prompt": False}
    if is_qwen35:
        chat_p_kw["enable_thinking"] = False
        chat_f_kw["enable_thinking"] = False

    for i, ex in enumerate(shuffled):
        img = resize_aligned(Path(ex["img_path"]), max_pixels=max_pixels, align=align)
        p_msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ex["prompt"]}]}]
        f_msgs = p_msgs + [{"role": "assistant", "content": [{"type": "text", "text": ex["target"]}]}]
        p_txt = processor.apply_chat_template(p_msgs, **chat_p_kw)
        f_txt = processor.apply_chat_template(f_msgs, **chat_f_kw)
        p_len = processor(text=[p_txt], images=[img], return_tensors="pt")["input_ids"].shape[1]
        f_inp = {k: v.to("cuda") for k, v in processor(text=[f_txt], images=[img], return_tensors="pt").items()}
        labels = f_inp["input_ids"].clone()
        labels[:, :p_len] = -100
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model(**f_inp, labels=labels)
            loss = out.loss / grad_accum
        if use_bf16:
            loss.backward()
        else:
            scaler.scale(loss).backward()
        run_l += float(out.loss.item())
        n_l += 1

        if (i + 1) % grad_accum == 0 or (i + 1) == len(shuffled):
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
            if step % 20 == 0 or step == total_steps:
                print(f"   [{label}] SFT step {step}/{total_steps} | loss={run_l/max(1,n_l):.4f} | {(time.time()-t0)/60:.1f}m")
                run_l, n_l = 0.0, 0
    del opt, scaler, sched
    torch.cuda.empty_cache()


def run_grpo_loop(
    model,
    processor,
    items: list[dict],
    all_pool: list[dict],
    is_qwen35: bool,
    align: int,
    max_pixels: int,
    lr: float,
    scale_km: float,
    dtype: torch.dtype,
    use_bf16: bool,
    vram_gb: float,
    regional_only: bool = False,
    label: str = "Base",
) -> None:
    opt_rl = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scaler_rl = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    rng = random.Random(101)
    G = 4
    t0 = time.time()
    reward_hist = []
    chat_kw = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen35:
        chat_kw["enable_thinking"] = False

    for step_idx, ex in enumerate(items):
        if regional_only:
            mode = ["locked", "adversarial"][step_idx % 2]
        else:
            mode = ["unconstrained", "locked", "adversarial"][step_idx % 3]

        adv_info = None
        if mode == "locked":
            prompt = make_locked_prompt(ex["country"])
        elif mode == "adversarial":
            same_c = [p for p in all_pool if p["country"] == ex["country"] and p["region"] != ex["region"]]
            pool_d = same_c if len(same_c) >= 3 else [p for p in all_pool if p.get("rel_img") != ex.get("rel_img")]
            dists = rng.sample(pool_d, min(3, len(pool_d)))
            cands = [
                {"country": d["country"], "region": d["region"], "city": d["city"] or d["region"], "lat": d["lat"], "lng": d["lng"], "sourceLabel": "GeoNames City"}
                for d in dists[:3]
            ]
            if step_idx % 5 == 0:
                adv_type = "none_match"
            elif step_idx % 2 == 0 and len(cands) >= 2:
                adv_type = "wrong_A"
                pos = rng.choice([1, 2])
                cands[pos] = {"country": ex["country"], "region": ex["region"], "city": ex["city"] or ex["region"], "lat": ex["lat"], "lng": ex["lng"], "sourceLabel": "StreetCLIP Admin-1"}
            else:
                adv_type = "standard"
                pos = rng.choice([0, 1, 2]) if cands else 0
                if cands:
                    cands[pos] = {"country": ex["country"], "region": ex["region"], "city": ex["city"] or ex["region"], "lat": ex["lat"], "lng": ex["lng"], "sourceLabel": "GeoNames City"}
            prompt = make_adversarial_prompt(cands)
            adv_info = (adv_type, cands)
        else:
            prompt = UNCONSTRAINED_PROMPT

        img = resize_aligned(Path(ex["img_path"]), max_pixels=max_pixels, align=align)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        p_txt = processor.apply_chat_template(msgs, **chat_kw)

        model.eval()
        model.config.use_cache = True
        processor.tokenizer.padding_side = "left"
        gen_inp = processor(text=[p_txt] * G, images=[img] * G, padding=True, return_tensors="pt").to("cuda")
        prompt_len = gen_inp["input_ids"].shape[1]

        with torch.no_grad():
            seq_ids = model.generate(
                **gen_inp, max_new_tokens=190, do_sample=True, temperature=0.85, top_p=0.95, pad_token_id=pad_id
            )
        comp_ids = seq_ids[:, prompt_len:]
        if comp_ids.shape[1] < 4:
            continue
        texts_out = processor.batch_decode(comp_ids, skip_special_tokens=True)

        rew_list = []
        for t in texts_out:
            low = t.lower()
            coords = parse_lat_lng(t)
            fmt = 1.0 if coords is not None else 0.0
            c_hit = 1.0 if country_matches(low, ex["country"]) else 0.0
            r_hit = 1.0 if region_or_city_matches(low, ex["region"], ex.get("city", "")) else 0.0
            d_score = math.exp(-haversine_km(ex["lat"], ex["lng"], coords[0], coords[1]) / scale_km) if coords else 0.0
            adv_bonus = 0.0
            if adv_info and adv_info[0] in ("wrong_A", "none_match"):
                cand_a = adv_info[1][0] if adv_info[1] else None
                avoided_a = cand_a is not None and not region_or_city_matches(low, cand_a["region"], cand_a["city"])
                if regional_only:
                    if avoided_a and (r_hit > 0 or d_score > 0.35):
                        adv_bonus = 0.35
                    elif not avoided_a:
                        adv_bonus = -0.25
                elif avoided_a and (r_hit > 0 or d_score > 0.35):
                    adv_bonus = 0.25
            if regional_only:
                rew_list.append(0.15 * fmt + 0.50 * r_hit + 0.50 * d_score + adv_bonus)
            else:
                rew_list.append(0.20 * fmt + 0.20 * c_hit + 0.30 * r_hit + 0.50 * d_score + adv_bonus)

        rewards = torch.tensor(rew_list, dtype=torch.float32, device="cuda")
        reward_hist.append(float(rewards.mean().item()))
        if rewards.std() < 1e-4:
            continue
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

        full_attn = torch.cat([gen_inp["attention_mask"], (comp_ids != pad_id).long()], dim=1)
        full_inputs = {"input_ids": seq_ids, "attention_mask": full_attn}
        for k in ("pixel_values", "image_grid_thw"):
            if k in gen_inp:
                full_inputs[k] = gen_inp[k]
        if "mm_token_type_ids" in gen_inp:
            full_inputs["mm_token_type_ids"] = torch.cat(
                [gen_inp["mm_token_type_ids"], torch.zeros_like(comp_ids)], dim=1
            )

        with torch.no_grad():
            with model.disable_adapter():
                ref_lp, valid_mask = compute_completion_logprobs(model, full_inputs, prompt_len, comp_ids, pad_id)
            old_lp, _ = compute_completion_logprobs(model, full_inputs, prompt_len, comp_ids, pad_id)

        model.train()
        model.config.use_cache = False
        opt_rl.zero_grad()
        micro = 1 if (vram_gb < 20.0 and not is_qwen35) else (2 if vram_gb < 28.0 else G)
        p_per_img = gen_inp["pixel_values"].shape[0] // G if "pixel_values" in gen_inp else 0

        for mb in range(0, G, micro):
            me = mb + micro
            mb_in = {"input_ids": seq_ids[mb:me], "attention_mask": full_attn[mb:me]}
            if "pixel_values" in gen_inp:
                mb_in["pixel_values"] = gen_inp["pixel_values"][mb * p_per_img : me * p_per_img]
            if "image_grid_thw" in gen_inp:
                mb_in["image_grid_thw"] = gen_inp["image_grid_thw"][mb:me]
            if "mm_token_type_ids" in full_inputs:
                mb_in["mm_token_type_ids"] = full_inputs["mm_token_type_ids"][mb:me]

            with torch.amp.autocast("cuda", dtype=dtype):
                new_lp, _ = compute_completion_logprobs(model, mb_in, prompt_len, comp_ids[mb:me], pad_id)
            ratio = torch.exp(new_lp - old_lp[mb:me])
            clipped = torch.clamp(ratio, 0.8, 1.2)
            pg = -torch.min(ratio * adv[mb:me].unsqueeze(1), clipped * adv[mb:me].unsqueeze(1))
            kl = torch.exp(ref_lp[mb:me] - new_lp) - (ref_lp[mb:me] - new_lp) - 1.0
            kl_beta = 0.06 if regional_only else 0.02
            loss = ((pg + kl_beta * kl) * valid_mask[mb:me]).sum() / valid_mask[mb:me].sum().clamp(min=1.0) * (micro / G)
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

        if (step_idx + 1) % 20 == 0 or (step_idx + 1) == len(items):
            avg_r = sum(reward_hist[-20:]) / max(1, len(reward_hist[-20:]))
            print(f"   [{label}] GRPO {step_idx+1}/{len(items)} | mean_reward={avg_r:.3f} | {(time.time()-t0)/60:.1f}m")

    del opt_rl, scaler_rl
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/v4_gate0"))
    ap.add_argument("--eval-dir", type=Path, default=Path("/content/v4_gate0/eval_v4"))
    ap.add_argument("--n-grpo", type=int, default=240)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--east-asia-samples", type=int, default=250)
    args = ap.parse_args()

    t_start = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or None

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    major_cc, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major_cc >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    eval_bs = 8 if vram_gb >= 35.0 else 4
    print(f"Gate-0 Pilot | model={args.model_id} | VRAM={vram_gb:.1f} GB | cc={major_cc} | dtype={dtype}", flush=True)

    eval_dir = ensure_eval_bundle(args.eval_dir)
    eval_50_items = json.loads((eval_dir / "eval_50.json").read_text())
    reg_eval_all = json.loads((eval_dir / "regional_eval_v4.json").read_text())
    ea_eval_items = [x for x in reg_eval_all if x.get("packId") == "east-asia"]

    # Exclusion grid from eval_50 + regional_eval_v4
    excl_grid = SpatialGridIndex()
    for x in eval_50_items + reg_eval_all:
        excl_grid.add(x["lat"], x["lng"])

    val_path = Path(hf_hub_download(GEOSEEK_REPO, "GeoSeek_Val.json", repo_type="dataset"))
    raw_val = json.loads(val_path.read_text())
    _, train_pool, _, _ = reconstruct_geoseek_splits(raw_val)

    sft_pool = train_pool[:600]
    grpo_pool = [
        x for x in (train_pool[600:] + train_pool[:600])
        if not excl_grid.has_within(x["lat"], x["lng"], 1.0)
    ][: args.n_grpo]

    sft_ready = ensure_teacher_traces(sft_pool, args.work_dir, hf_token)
    grpo_ready = download_geoseek_images(grpo_pool)

    ea_train_pool = [
        x for x in train_pool
        if x.get("pack_id") == "east-asia" and not excl_grid.has_within(x["lat"], x["lng"], 1.0)
    ][: args.east_asia_samples]
    ea_train_ready = download_geoseek_images(ea_train_pool)
    print(f"Ready pools: SFT={len(sft_ready)}, GRPO={len(grpo_ready)}, EastAsiaPilot={len(ea_train_ready)}, Eval50={len(eval_50_items)}, EastAsiaEval={len(ea_eval_items)}")

    cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    is_qwen35 = getattr(cfg, "model_type", "") in ("qwen3_5", "qwen3_5_moe")
    vc = getattr(cfg, "vision_config", None)
    patch = int(getattr(vc, "patch_size", 16) or 16)
    merge = int(getattr(vc, "spatial_merge_size", getattr(vc, "merge_size", 2)) or 2)
    align = max(14, patch * merge)

    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id, torch_dtype=dtype, device_map="cuda", trust_remote_code=True
    )
    for p in model.parameters():
        p.requires_grad = False

    lm_targets = get_lora_targets(model, is_qwen35)
    print(f"Base LoRA target modules ({len(lm_targets)}): {lm_targets[:4]} ...")
    model = get_peft_model(
        model,
        LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", target_modules=lm_targets),
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    # Stage 1 SFT + Stage 2 GRPO for Base v4 Pilot (with post-SFT checkpoint resume)
    sft_ckpt_dir = args.work_dir / "sft_pilot_ckpt"
    if sft_ckpt_dir.exists() and (sft_ckpt_dir / "adapter_config.json").exists():
        print(f"Resuming BasePilot from cached post-SFT adapter {sft_ckpt_dir}...", flush=True)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model.get_base_model(), str(sft_ckpt_dir), is_trainable=True)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        run_sft_epoch(
            model, processor, sft_ready, is_qwen35, align, args.max_pixels,
            lr=1.5e-4, grad_accum=8, dtype=dtype, use_bf16=use_bf16, label="BasePilot",
        )
        model.save_pretrained(sft_ckpt_dir)

    run_grpo_loop(
        model, processor, grpo_ready, train_pool, is_qwen35, align, args.max_pixels,
        lr=3e-5, scale_km=200.0, dtype=dtype, use_bf16=use_bf16, vram_gb=vram_gb,
        regional_only=False, label="BasePilot",
    )

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    model = model.merge_and_unload()
    gc.collect()
    torch.cuda.empty_cache()

    base_dir = args.work_dir / "merged_pilot"
    if base_dir.exists():
        shutil.rmtree(base_dir)
    model.save_pretrained(base_dir, max_shard_size="2GB")
    processor.save_pretrained(base_dir)

    print("\n=== Evaluating Base Pilot on eval_50 ===")
    eval50_u = run_eval_mode(model, processor, eval_50_items, eval_dir, "unconstrained", is_qwen35, align, args.max_pixels, eval_bs, 240)
    eval50_l = run_eval_mode(model, processor, eval_50_items, eval_dir, "locked", is_qwen35, align, args.max_pixels, eval_bs, 240)
    print("eval_50 unconstrained:", eval50_u)
    print("eval_50 locked:", eval50_l)

    print("\n=== Evaluating Base Pilot on frozen east-asia regional eval ===")
    ea_base_locked = run_eval_mode(model, processor, ea_eval_items, eval_dir, "locked", is_qwen35, align, args.max_pixels, eval_bs, 240)
    ea_base_adv = run_eval_mode(model, processor, ea_eval_items, eval_dir, "adversarial", is_qwen35, align, args.max_pixels, eval_bs, 240)
    print("east-asia base locked:", ea_base_locked)
    print("east-asia base adversarial:", ea_base_adv)

    # 1-Region Pilot: East Asia Micro-LoRA (r=16 for 0.8B, r=8 for 2B)
    ea_rank = 16 if is_qwen35 else 8
    ea_targets = get_lora_targets(model, is_qwen35)
    for p in model.parameters():
        p.requires_grad = False
    model = get_peft_model(
        model,
        LoraConfig(r=ea_rank, lora_alpha=ea_rank * 2, lora_dropout=0.0, bias="none", target_modules=ea_targets),
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Synthesize structured regional SFT targets for East Asia pilot
    ea_sft_items = []
    rng = random.Random(303)
    for idx_e, ex in enumerate(ea_train_ready):
        city = ex["city"] or ex["region"]
        if idx_e % 2 == 0:
            prompt = make_locked_prompt(ex["country"])
            target = (
                f"### 1. Sub-National Visual Clues\n"
                f"Visible regional scripts, utility pole hardware, road markings, and architecture indicate {city}, {ex['region']} in {ex['country']}.\n\n"
                f"### 2. Regional & Local Assessment\n"
                f"- **Region/State:** {ex['region']}\n"
                f"- **City/Area:** {city}\n"
                f"- **Coordinates:** {ex['lat']:.3f}, {ex['lng']:.3f}"
            )
        else:
            dists = rng.sample([p for p in ea_train_ready if p["rel_img"] != ex["rel_img"]], min(2, max(1, len(ea_train_ready) - 1)))
            cands = [{"country": d["country"], "region": d["region"], "city": d["city"] or d["region"], "lat": d["lat"], "lng": d["lng"], "sourceLabel": "GeoNames City"} for d in dists]
            cands.append({"country": ex["country"], "region": ex["region"], "city": city, "lat": ex["lat"], "lng": ex["lng"], "sourceLabel": "StreetCLIP Admin-1"})
            prompt = make_adversarial_prompt(cands)
            target = (
                f"Candidate (A) is NOT supported by the visual evidence. "
                f"Local signage, street layout, and regional infrastructure match (C) {city}, {ex['region']}.\n\n"
                f"### Location Assessment\n"
                f"- **Country:** {ex['country']}\n"
                f"- **Region/State:** {ex['region']}\n"
                f"- **City/Area:** {city}\n"
                f"- **Coordinates:** {ex['lat']:.3f}, {ex['lng']:.3f}"
            )
        ea_sft_items.append({**ex, "prompt": prompt, "target": target})

    run_sft_epoch(
        model, processor, ea_sft_items, is_qwen35, align, args.max_pixels,
        lr=1.0e-4, grad_accum=8, dtype=dtype, use_bf16=use_bf16, label="EastAsiaPilot",
    )
    run_grpo_loop(
        model, processor, ea_train_ready[: min(96, len(ea_train_ready))], ea_train_ready,
        is_qwen35, align, args.max_pixels, lr=3e-5, scale_km=50.0, dtype=dtype,
        use_bf16=use_bf16, vram_gb=vram_gb, regional_only=True, label="EastAsiaPilot",
    )

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    ea_pack_locked = run_eval_mode(model, processor, ea_eval_items, eval_dir, "locked", is_qwen35, align, args.max_pixels, eval_bs, 240)
    ea_pack_adv = run_eval_mode(model, processor, ea_eval_items, eval_dir, "adversarial", is_qwen35, align, args.max_pixels, eval_bs, 240)

    delta_locked = compute_deltas(ea_base_locked, ea_pack_locked)
    delta_adv = compute_deltas(ea_base_adv, ea_pack_adv)

    # Gate-0 decision evaluation
    floor_pass = (
        eval50_u["countryAccPct"] >= 22.0
        and eval50_l["regionOrCityHitPct"] >= 20.0
        and eval50_u["coordsParsedPct"] >= 95.0
        and eval50_l["coordsParsedPct"] >= 95.0
        and (eval50_l["medianErrorKm"] is not None and eval50_l["medianErrorKm"] <= 250.0)
    )
    ab_pass = (
        (delta_locked.get("medianErrorKm") is not None and delta_locked["medianErrorKm"] < 0)
        or (delta_locked.get("regionOrCityHitPct", 0) > 0)
    ) and (delta_adv.get("adversarialRejectionAccPct", 0) >= -2.0)

    decision = "PASS_STAY" if (floor_pass and ab_pass) else "FAIL_PIVOT"
    report = {
        "modelId": args.model_id,
        "elapsedMin": round((time.time() - t_start) / 60.0, 1),
        "eval50_unconstrained": eval50_u,
        "eval50_locked": eval50_l,
        "eastAsia_base_locked": ea_base_locked,
        "eastAsia_pack_locked": ea_pack_locked,
        "eastAsia_delta_locked": delta_locked,
        "eastAsia_base_adv": ea_base_adv,
        "eastAsia_pack_adv": ea_pack_adv,
        "eastAsia_delta_adv": delta_adv,
        "floorPass": floor_pass,
        "abPass": ab_pass,
        "gate0Decision": decision,
    }
    report_path = args.work_dir / "gate0_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print("\n=== GATE-0 FINAL REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
