"""Phase 3: Train & A/B-Verify Macro-Region Micro-LoRA Packs (`AT_BT` FP16 binary).

Enforces the hard A/B ship gate:
  A pack is only marked `shipApproved: true` and pushed if `base + pack` beats `base`
  on the frozen Phase 0 regional eval split (`medianErrorKm` drops AND `regionOrCityHitPct`
  increases, without collapsing `coordsParsedPct` or `adversarialRejectionAccPct`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from scripts.common.geo_utils import MACRO_REGIONS  # noqa: E402
from scripts.eval.eval_regional_ab import (  # noqa: E402
    compute_deltas,
    ensure_eval_bundle,
    ensure_split,
    paired_bootstrap,
    run_eval_mode,
    test_gate,
)
from scripts.train.train_v4_pilot_08b import (  # noqa: E402
    run_grpo_loop,
    run_sft_epoch,
)

DATA_REPO = "kolenyo/autobolt-v4-data"


def pack_peft_to_at_bt_f16(peft_model, manifest: dict, lora_alpha: float) -> np.ndarray:
    """Pack PEFT A & B in exact `lora_manifest.json` AT_BT layout with `alpha/rank` baked into B."""
    rank = int(manifest["rank"])
    scale = lora_alpha / rank
    flat = np.zeros(int(manifest["totalElements"]), dtype=np.float16)
    named_mods = dict(peft_model.named_modules())

    for entry in manifest["entries"]:
        suffix = entry.get("torchPath") or f"layers.{entry['layer']}.{entry['module']}"
        matched = None
        for mname, mod in named_mods.items():
            if mname.endswith(suffix) and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                matched = mod
                break
        if matched is None:
            raise RuntimeError(f"Could not locate PEFT LoRA module ending with {suffix}")

        # PyTorch lora_A.weight is [rank, in_f], lora_B.weight is [out_f, rank]
        a_t = matched.lora_A["default"].weight.detach().cpu().to(torch.float16).numpy().T.reshape(-1)
        b_t = (matched.lora_B["default"].weight.detach().cpu().float() * scale).to(torch.float16).numpy().T.reshape(-1)
        assert len(a_t) == entry["lenA"] and len(b_t) == entry["lenB"]
        flat[entry["offsetA"] : entry["offsetA"] + entry["lenA"]] = a_t
        flat[entry["offsetB"] : entry["offsetB"] + entry["lenB"]] = b_t
    return flat


def load_pack_training_data(data_dir: Path, pack_id: str, max_samples: int) -> list[dict]:
    data_dir.mkdir(parents=True, exist_ok=True)
    trace_p = data_dir / "traces" / f"{pack_id}.jsonl"
    if not trace_p.exists():
        trace_p.parent.mkdir(parents=True, exist_ok=True)
        dl = Path(hf_hub_download(DATA_REPO, f"traces/{pack_id}.jsonl", repo_type="dataset"))
        trace_p.write_bytes(dl.read_bytes())

    recs = [json.loads(l) for l in trace_p.read_text().splitlines() if l.strip()]
    if recs and not (data_dir / recs[0]["image_rel"]).exists():
        tar_dl = Path(hf_hub_download(DATA_REPO, f"packs/{pack_id}_images.tar", repo_type="dataset"))
        with tarfile.open(tar_dl, "r") as tf:
            tf.extractall(data_dir)
    for r in recs:
        r["img_path"] = str(data_dir / r["image_rel"])
    return recs[:max_samples]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, choices=sorted(MACRO_REGIONS.keys()))
    ap.add_argument("--base-model", default="kolenyo/autobolt-v4-base-pt")
    ap.add_argument("--onnx-repo", default="kolenyo/GeoAgent-Qwen3.5-0.8B-ONNX")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=Path("/content/v4_data"))
    ap.add_argument("--eval-dir", type=Path, default=Path("/content/v4_eval"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/v4_packs"))
    ap.add_argument("--samples", type=int, default=1800)
    ap.add_argument("--grpo-steps", type=int, default=120)
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--sft-lr", type=float, default=1.0e-4)
    ap.add_argument("--grpo-lr", type=float, default=2.5e-5)
    ap.add_argument("--reward-scale-km", type=float, default=60.0)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--min-hit-gain", type=float, default=0.5, help="Minimum region/city hit gain (pts) over Base")
    ap.add_argument("--test-split", default=None,
                    help="Held-out split (e.g. regional_test_v4b) for the final ship gate; dev split only selects the stage")
    ap.add_argument("--fresh-base", action="store_true", help="Re-measure Base instead of using cached v4_base_eval.json (needed after scorer changes)")
    ap.add_argument("--force-push", action="store_true")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or None

    manifest_p = args.manifest or Path(hf_hub_download(args.onnx_repo, "lora_manifest.json"))
    manifest = json.loads(manifest_p.read_text())
    rank = int(manifest["rank"])
    lora_alpha = float(rank * 2)

    train_items = load_pack_training_data(args.data_dir, args.pack, args.samples)
    eval_dir = ensure_eval_bundle(args.eval_dir)
    eval_items = [x for x in json.loads((eval_dir / "regional_eval_v4.json").read_text()) if x["packId"] == args.pack]

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    major_cc, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major_cc >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    eval_bs = 16 if vram_gb >= 35.0 else 12 if vram_gb >= 20.0 else 8  # greedy, ~640-token sequences: fits 2B fp16/bf16

    cfg = AutoConfig.from_pretrained(args.base_model, trust_remote_code=True)
    is_qwen35 = getattr(cfg, "model_type", "") in ("qwen3_5", "qwen3_5_moe")
    vc = getattr(cfg, "vision_config", None)
    patch = int(getattr(vc, "patch_size", 16) or 16)
    merge = int(getattr(vc, "spatial_merge_size", getattr(vc, "merge_size", 2)) or 2)
    align = max(14, patch * merge)

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model, torch_dtype=dtype, device_map="cuda", trust_remote_code=True
    )
    for p in model.parameters():
        p.requires_grad = False

    target_paths = [e["torchPath"] for e in manifest["entries"]]
    model = get_peft_model(
        model,
        LoraConfig(r=rank, lora_alpha=int(lora_alpha), lora_dropout=0.0, bias="none", target_modules=target_paths),
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    # Check if base reference eval exists inside base-model dir/repo, else run Base on the spot
    all_preds: dict[str, list[str]] = {}

    def ev(tag: str) -> tuple[dict, dict]:
        res = []
        for mode in ("locked", "adversarial"):
            preds: list[str] = []
            res.append(run_eval_mode(model, processor, eval_items, eval_dir, mode, is_qwen35, align, args.max_pixels, eval_bs, 240, preds))
            all_preds[f"{tag}:{mode}"] = preds
        print(f"[{args.pack}] {tag}: locked={res[0]} | adv={res[1]}", flush=True)
        return res[0], res[1]

    base_locked = base_adv = None
    try:
        if args.fresh_base:
            raise FileNotFoundError("fresh base requested")
        eval_ref_p = Path(args.base_model) / "v4_base_eval.json"
        if not eval_ref_p.exists():
            eval_ref_p = Path(hf_hub_download(args.base_model, "v4_base_eval.json"))
        ref = json.loads(eval_ref_p.read_text()).get("regionalBase", {}).get(args.pack, {})
        base_locked = ref.get("locked")
        base_adv = ref.get("adversarial")
    except Exception:
        pass

    if base_locked is None or base_adv is None:
        print(f"[{args.pack}] Measuring Base v4 on frozen regional eval ({len(eval_items)} imgs)...", flush=True)
        model.disable_adapter_layers()
        model.eval()
        base_locked, base_adv = ev("base")
        model.enable_adapter_layers()

    print(f"[{args.pack}] Base reference: locked={base_locked} | adv={base_adv}", flush=True)

    # Stage 1: Regional SFT filtered to clean locked & adversarial sub-national traces
    sft_items = [
        r for r in train_items
        if r.get("mode") in ("locked", "adversarial")
        and "ground-truth" not in r.get("target", "").lower()
        and (
            (r.get("region") or "").strip().lower() != (r.get("country") or "").strip().lower()
            or bool((r.get("city") or "").strip())
        )
    ]
    if len(sft_items) < 200:
        sft_items = train_items
    print(f"[{args.pack}] Filtered SFT items: {len(sft_items)}/{len(train_items)} clean locked/adversarial", flush=True)

    for ep in range(args.sft_epochs):
        run_sft_epoch(
            model, processor, sft_items, is_qwen35, align, args.max_pixels,
            lr=args.sft_lr, grad_accum=8, dtype=dtype, use_bf16=use_bf16, label=f"{args.pack}:ep{ep+1}",
        )

    # Evaluate Stage 1 SFT checkpoint and snapshot LoRA weights in CPU RAM
    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    sft_locked, sft_adv = ev("sft")
    sft_lora_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    # Half-strength SFT candidate (B * 0.5): trades regional gain against drift from Base behaviour.
    half_lora_cpu = {k: (v * 0.5 if "lora_B" in k else v) for k, v in sft_lora_cpu.items()}
    model.load_state_dict(half_lora_cpu, strict=False)
    half_locked, half_adv = ev("sft_half")
    model.load_state_dict(sft_lora_cpu, strict=False)

    # Stage 2: Tight regional GRPO
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    full_frames = [x for x in train_items if not x.get("isRoiCrop")]
    rng = random.Random(hash(args.pack) & 0xFFFFFFFF)
    rng.shuffle(full_frames)
    grpo_pool = full_frames[: args.grpo_steps]
    run_grpo_loop(
        model, processor, grpo_pool, train_items, is_qwen35, align, args.max_pixels,
        lr=args.grpo_lr, scale_km=args.reward_scale_km, dtype=dtype, use_bf16=use_bf16,
        vram_gb=vram_gb, regional_only=True, label=args.pack,
    )

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True

    grpo_locked, grpo_adv = ev("grpo")
    grpo_lora_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    def _score_candidate(l_res: dict, a_res: dict) -> tuple[bool, float]:
        km_ok = (
            l_res["medianErrorKm"] is not None
            and base_locked["medianErrorKm"] is not None
            and l_res["medianErrorKm"] < base_locked["medianErrorKm"]
        )
        hit_ok = l_res["regionOrCityHitPct"] >= base_locked["regionOrCityHitPct"] + args.min_hit_gain
        parse_ok = l_res["coordsParsedPct"] >= 90.0
        adv_ok = a_res.get("adversarialRejectionAccPct", 0.0) >= base_adv.get("adversarialRejectionAccPct", 0.0) - 3.0
        comp = (l_res["regionOrCityHitPct"] - base_locked["regionOrCityHitPct"]) + (
            (base_locked["medianErrorKm"] or 0.0) - (l_res["medianErrorKm"] or base_locked["medianErrorKm"] or 0.0)
        ) / 50.0
        return (km_ok and hit_ok and parse_ok and adv_ok), comp

    cands = {
        "sft": (sft_lora_cpu, sft_locked, sft_adv),
        "sft_half": (half_lora_cpu, half_locked, half_adv),
        "grpo": (grpo_lora_cpu, grpo_locked, grpo_adv),
    }
    scored = {tag: _score_candidate(l, a) for tag, (_, l, a) in cands.items()}
    print(f"[{args.pack}] Stage compare | " + " | ".join(f"{t} ok={ok} score={c:.2f}" for t, (ok, c) in scored.items()), flush=True)
    selected_stage = max(scored, key=lambda t: scored[t])
    ship_approved = scored[selected_stage][0]
    sel_state, pack_locked, pack_adv = cands[selected_stage]
    model.load_state_dict(sel_state, strict=False)

    test_report = None
    if args.test_split:
        test_items = [x for x in ensure_split(eval_dir, args.test_split) if x["packId"] == args.pack]
        res = {}
        for tag, on in (("base", False), ("pack", True)):
            (model.enable_adapter_layers if on else model.disable_adapter_layers)()
            for mode in ("locked", "adversarial"):
                preds: list[str] = []
                res[(tag, mode)] = run_eval_mode(model, processor, test_items, eval_dir, mode, is_qwen35, align, args.max_pixels, eval_bs, 240, preds)
                all_preds[f"test_{tag}:{mode}"] = preds
        model.enable_adapter_layers()
        boot = paired_bootstrap(test_items, all_preds["test_base:locked"], all_preds["test_pack:locked"])
        test_ok = test_gate(res[("base", "locked")], res[("pack", "locked")], res[("base", "adversarial")], res[("pack", "adversarial")], boot)
        test_report = {
            "split": args.test_split, "n": len(test_items), "devGatePass": ship_approved, "testGatePass": test_ok,
            "bootstrap": boot,
            "base": {"locked": res[("base", "locked")], "adversarial": res[("base", "adversarial")]},
            "pack": {"locked": res[("pack", "locked")], "adversarial": res[("pack", "adversarial")]},
        }
        print(f"[{args.pack}] TEST ({len(test_items)} imgs): gate={test_ok} {json.dumps(test_report)}", flush=True)
        ship_approved = test_ok
    (args.out_dir / f"{args.pack}.preds.json").write_text(json.dumps(all_preds))

    delta_locked = compute_deltas(base_locked, pack_locked)
    delta_adv = compute_deltas(base_adv, pack_adv)

    flat_f16 = pack_peft_to_at_bt_f16(model, manifest, lora_alpha)
    bin_path = args.out_dir / f"{args.pack}.lora.f16.bin"
    bin_path.write_bytes(flat_f16.tobytes())

    meta = {
        "packId": args.pack,
        "title": MACRO_REGIONS[args.pack]["title"],
        "rank": rank,
        "layout": "AT_BT",
        "selectedStage": selected_stage,
        "candidatesTried": list(cands),
        "test": test_report,
        "scorer": "v2-reject-regex",
        "rewardScaleKm": args.reward_scale_km,
        "trainSamples": len(train_items),
        "bytes": bin_path.stat().st_size,
        "baseMedianKm": base_locked["medianErrorKm"],
        "packMedianKm": pack_locked["medianErrorKm"],
        "baseHitPct": base_locked["regionOrCityHitPct"],
        "packHitPct": pack_locked["regionOrCityHitPct"],
        "baseAdversarialPct": base_adv.get("adversarialRejectionAccPct"),
        "packAdversarialPct": pack_adv.get("adversarialRejectionAccPct"),
        "deltaLocked": delta_locked,
        "deltaAdversarial": delta_adv,
        "shipApproved": ship_approved,
        "elapsedMin": round((time.time() - t0) / 60.0, 1),
    }
    meta_path = args.out_dir / f"{args.pack}.lora.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"\n[{args.pack}] A/B REPORT (shipApproved={ship_approved}):\n{json.dumps(meta, indent=2)}", flush=True)

    if args.push and (ship_approved or args.force_push) and hf_token:
        api = HfApi(token=hf_token)
        for p in (bin_path, meta_path):
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"packs/{p.name}",
                repo_id=args.onnx_repo,
                repo_type="model",
                commit_message=f"Upload A/B-verified {args.pack} v4 Micro-LoRA pack (hit {base_locked['regionOrCityHitPct']}->{pack_locked['regionOrCityHitPct']}%, {base_locked['medianErrorKm']}->{pack_locked['medianErrorKm']} km)",
            )
        print(f"[{args.pack}] Pushed to {args.onnx_repo}/packs/", flush=True)
    elif args.push and not ship_approved:
        print(f"[{args.pack}] BLOCKED BY A/B SHIP GATE — pack did not beat Base v4!", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
