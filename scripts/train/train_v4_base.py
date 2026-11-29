"""Phase 2.1: Compact v4 Global Base Training (Multi-Teacher SFT + Continuous Haversine GRPO).

Trains the Gate-0 locked backbone (Qwen/Qwen3.5-0.8B or Qwen/Qwen3-VL-2B-Instruct) with
vision encoder & embed_tokens frozen so upstream Q4F16 vision/embed ONNX files stay reusable.

Pipeline:
  1. Download balanced multi-source dual-teacher traces (`traces/<packId>.jsonl` +
     `packs/<packId>_images.tar`) from `kolenyo/autobolt-v4-data` across all 8 macro-regions.
  2. Stage 1 SFT (`LoRA r=32, alpha=64`) across Unconstrained/Multi-Scale, Region-Locked,
     and Adversarial A/B/C verification traces.
  3. Stage 2 Continuous Haversine GRPO (`exp(-d_km / 200)` + adversarial rejection bonus).
  4. Merge LoRA into base model, benchmark on `eval_50` and all 8 frozen `regional_eval_v4`
     splits (`base_reference`), and push merged checkpoint (`<2GB` shards) + eval JSON to
     `kolenyo/autobolt-v4-base-pt`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import tarfile
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from scripts.common.geo_utils import MACRO_REGIONS  # noqa: E402
from scripts.eval.eval_regional_ab import ensure_eval_bundle, run_eval_mode  # noqa: E402
from scripts.train.train_v4_pilot_08b import (  # noqa: E402
    get_lora_targets,
    run_grpo_loop,
    run_sft_epoch,
)

DATA_REPO = "kolenyo/autobolt-v4-data"
DEFAULT_OUT_PT_REPO = "kolenyo/autobolt-v4-base-pt"


def load_global_traces(
    data_dir: Path,
    sft_per_pack: int,
    grpo_per_pack: int,
) -> tuple[list[dict], list[dict]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    sft_items: list[dict] = []
    grpo_items: list[dict] = []
    rng = random.Random(20261127)

    for pid in sorted(MACRO_REGIONS.keys()):
        trace_p = data_dir / "traces" / f"{pid}.jsonl"
        if not trace_p.exists():
            trace_p.parent.mkdir(parents=True, exist_ok=True)
            dl = Path(hf_hub_download(DATA_REPO, f"traces/{pid}.jsonl", repo_type="dataset"))
            trace_p.write_bytes(dl.read_bytes())

        recs = [json.loads(l) for l in trace_p.read_text().splitlines() if l.strip()]
        # Ensure image tar is extracted
        if recs and not (data_dir / recs[0]["image_rel"]).exists():
            tar_dl = Path(hf_hub_download(DATA_REPO, f"packs/{pid}_images.tar", repo_type="dataset"))
            with tarfile.open(tar_dl, "r") as tf:
                tf.extractall(data_dir)

        for r in recs:
            r["img_path"] = str(data_dir / r["image_rel"])

        rng.shuffle(recs)
        sft_items.extend(recs[:sft_per_pack])
        # Prefer full-frame images for GRPO coordinate rollouts
        full_frames = [r for r in recs[sft_per_pack:] if not r.get("isRoiCrop")]
        if len(full_frames) < grpo_per_pack:
            full_frames = [r for r in recs if not r.get("isRoiCrop")]
        grpo_items.extend(full_frames[:grpo_per_pack])

    rng.shuffle(sft_items)
    rng.shuffle(grpo_items)
    return sft_items, grpo_items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/v4_base"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/v4_data"))
    ap.add_argument("--eval-dir", type=Path, default=Path("/content/v4_eval"))
    ap.add_argument("--sft-per-pack", type=int, default=450)
    ap.add_argument("--grpo-per-pack", type=int, default=40)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--out-pt-repo", default=DEFAULT_OUT_PT_REPO)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or None

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    major_cc, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major_cc >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    eval_bs = 8 if vram_gb >= 35.0 else 4
    print(f"Phase 2.1 Base Training | model={args.model_id} | VRAM={vram_gb:.1f} GB | dtype={dtype}", flush=True)

    sft_items, grpo_items = load_global_traces(args.data_dir, args.sft_per_pack, args.grpo_per_pack)
    print(f"Loaded global training pool: SFT={len(sft_items)}, GRPO={len(grpo_items)}", flush=True)

    eval_dir = ensure_eval_bundle(args.eval_dir)
    eval50_items = json.loads((eval_dir / "eval_50.json").read_text())
    reg_eval_items = json.loads((eval_dir / "regional_eval_v4.json").read_text())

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
    model = get_peft_model(
        model,
        LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", target_modules=lm_targets),
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    # Stage 1 SFT (with post-SFT checkpoint resume in case of preemption)
    sft_ckpt_dir = args.work_dir / "sft_base_ckpt"
    if sft_ckpt_dir.exists() and (sft_ckpt_dir / "adapter_config.json").exists():
        print(f"Resuming BaseV4 from cached post-SFT adapter {sft_ckpt_dir}...", flush=True)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model.get_base_model(), str(sft_ckpt_dir), is_trainable=True)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        run_sft_epoch(
            model, processor, sft_items, is_qwen35, align, args.max_pixels,
            lr=1.2e-4, grad_accum=8, dtype=dtype, use_bf16=use_bf16, label="BaseV4",
        )
        model.save_pretrained(sft_ckpt_dir)

    # Stage 2 GRPO (200 km scale + adversarial bonus)
    run_grpo_loop(
        model, processor, grpo_items, sft_items, is_qwen35, align, args.max_pixels,
        lr=2.5e-5, scale_km=200.0, dtype=dtype, use_bf16=use_bf16, vram_gb=vram_gb,
        regional_only=False, label="BaseV4",
    )

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    model = model.merge_and_unload()
    gc.collect()
    torch.cuda.empty_cache()

    merged_dir = args.work_dir / "merged_v4_base"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(merged_dir, max_shard_size="1800MB")
    processor.save_pretrained(merged_dir)

    print("\n=== Benchmarking v4 Base on eval_50 ===", flush=True)
    e50_u = run_eval_mode(model, processor, eval50_items, eval_dir, "unconstrained", is_qwen35, align, args.max_pixels, eval_bs, 240)
    e50_l = run_eval_mode(model, processor, eval50_items, eval_dir, "locked", is_qwen35, align, args.max_pixels, eval_bs, 240)

    print("\n=== Benchmarking v4 Base on all 8 regional_eval_v4 splits ===", flush=True)
    reg_base_scores: dict[str, dict] = {}
    for pid in sorted(MACRO_REGIONS.keys()):
        sub = [x for x in reg_eval_items if x["packId"] == pid]
        reg_base_scores[pid] = {
            "locked": run_eval_mode(model, processor, sub, eval_dir, "locked", is_qwen35, align, args.max_pixels, eval_bs, 240),
            "adversarial": run_eval_mode(model, processor, sub, eval_dir, "adversarial", is_qwen35, align, args.max_pixels, eval_bs, 240),
            "unconstrained": run_eval_mode(model, processor, sub, eval_dir, "unconstrained", is_qwen35, align, args.max_pixels, eval_bs, 240),
        }
        print(f"   [{pid}] base={json.dumps(reg_base_scores[pid])}", flush=True)

    bench = {
        "baseModelId": args.model_id,
        "sftSamples": len(sft_items),
        "grpoSamples": len(grpo_items),
        "elapsedMin": round((time.time() - t_start) / 60.0, 1),
        "eval50_unconstrained": e50_u,
        "eval50_locked": e50_l,
        "regionalBase": reg_base_scores,
    }
    (merged_dir / "v4_base_eval.json").write_text(json.dumps(bench, indent=2))
    (args.work_dir / "v4_base_eval.json").write_text(json.dumps(bench, indent=2))
    print("\n=== v4 BASE BENCHMARK SUMMARY ===")
    print(json.dumps({"eval50_u": e50_u, "eval50_l": e50_l}, indent=2))

    if args.push and hf_token:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.out_pt_repo, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=args.out_pt_repo,
            repo_type="model",
            commit_message=f"Upload merged v4 base ({args.model_id}, SFT={len(sft_items)} + GRPO={len(grpo_items)})",
        )
        print(f"Published merged v4 base to https://huggingface.co/{args.out_pt_repo}", flush=True)


if __name__ == "__main__":
    main()
