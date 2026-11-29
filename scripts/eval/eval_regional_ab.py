"""Phase 0.1: Side-by-side A/B evaluation harness (`base` vs `base + pack`) on frozen
Phase 0 regional eval splits (and optionally eval_50).

Supports:
  - PyTorch PEFT adapter directory (`--adapter <dir>`)
  - Packed `.lora.f16.bin` + `lora_manifest.json` (`--lora-bin <path> --manifest <path>`)
  - Base-only mode (`--base-only`)

Evaluates 3 prompt modes per pack:
  1. unconstrained
  2. locked (region-locked to ground-truth country)
  3. adversarial (Closed-Loop A/B/C with ~45% wrong-(A) / none-match challenges)

Reports:
  countryAccPct, regionOrCityHitPct, coordsParsedPct, medianErrorKm,
  within50KmPct, within200KmPct, adversarialRejectionAccPct, and exact Base vs +Pack deltas.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from scripts.common.geo_utils import (  # noqa: E402
    MACRO_REGIONS,
    UNCONSTRAINED_PROMPT,
    country_matches,
    haversine_km,
    make_adversarial_prompt,
    make_locked_prompt,
    parse_lat_lng,
    region_or_city_matches,
)


def resize_aligned(path: Path, max_pixels: int = 448 * 448, align: int = 32) -> Image.Image:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w * h > max_pixels:
        s = (max_pixels / (w * h)) ** 0.5
        w, h = w * s, h * s
    nw = max(align * 2, int(round(w / align) * align))
    nh = max(align * 2, int(round(h / align) * align))
    if (nw, nh) != img.size:
        img = img.resize((nw, nh), Image.Resampling.BICUBIC)
    return img


def ensure_eval_bundle(eval_dir: Path, hf_repo: str = "kolenyo/autobolt-v4-eval") -> Path:
    manifest_p = eval_dir / "regional_eval_v4.json"
    if manifest_p.exists() and (eval_dir / "images").exists():
        return eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    for fn in ["eval_50.json", "regional_eval_v4.json", "eval_v4_images.tar.gz"]:
        dl = Path(hf_hub_download(hf_repo, fn, repo_type="dataset"))
        if fn.endswith(".tar.gz"):
            with tarfile.open(dl, "r:gz") as tf:
                tf.extractall(eval_dir)
        else:
            (eval_dir / fn).write_bytes(dl.read_bytes())
    return eval_dir


def ensure_split(eval_dir: Path, name: str, hf_repo: str = "kolenyo/autobolt-v4-eval") -> list[dict]:
    """Download + extract an extra frozen split (e.g. the 240/pack held-out test `regional_test_v4b`)."""
    js = eval_dir / f"{name}.json"
    if not js.exists():
        eval_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(hf_hub_download(hf_repo, f"{name}_images.tar.gz", repo_type="dataset"), "r:gz") as tf:
            tf.extractall(eval_dir)
        js.write_bytes(Path(hf_hub_download(hf_repo, f"{name}.json", repo_type="dataset")).read_bytes())
    return json.loads(js.read_text())


def _per_item(items: list[dict], preds: list[str]) -> tuple[np.ndarray, np.ndarray]:
    hit = np.array([region_or_city_matches(p.lower(), ex["region"], ex.get("city", "")) for ex, p in zip(items, preds)], float)
    km = []
    for ex, p in zip(items, preds):
        c = parse_lat_lng(p)
        km.append(haversine_km(ex["lat"], ex["lng"], c[0], c[1]) if c else np.nan)
    return hit, np.array(km)


def paired_bootstrap(items: list[dict], base_preds: list[str], pack_preds: list[str], n: int = 1000, seed: int = 0) -> dict:
    """90% paired-bootstrap CIs (resampling the same images) for locked hit-rate and median-km deltas."""
    bh, bk = _per_item(items, base_preds)
    ph, pk = _per_item(items, pack_preds)
    rng = np.random.default_rng(seed)
    dh, dk = [], []
    for _ in range(n):
        idx = rng.integers(0, len(items), len(items))
        dh.append((ph[idx].mean() - bh[idx].mean()) * 100.0)
        dk.append(np.nanmedian(pk[idx]) - np.nanmedian(bk[idx]))
    q = lambda a: [round(float(np.percentile(a, 5)), 1), round(float(np.percentile(a, 95)), 1)]  # noqa: E731
    return {"n": len(items), "hitDeltaCI90": q(dh), "medianKmDeltaCI90": q(dk)}


def test_gate(base_l: dict, pack_l: dict, base_a: dict, pack_a: dict, boot: dict) -> bool:
    """Ship only if the pack is not worse on either locked metric, is clearly better on at least one
    (90% CI excludes 0), keeps coords parseable, and does not lose > 3 pts of adversarial rejection."""
    hit_d = pack_l["regionOrCityHitPct"] - base_l["regionOrCityHitPct"]
    km_d = (pack_l["medianErrorKm"] or 1e9) - (base_l["medianErrorKm"] or 1e9)
    clear = boot["hitDeltaCI90"][0] > 0 or boot["medianKmDeltaCI90"][1] < 0
    adv_ok = pack_a.get("adversarialRejectionAccPct", 0.0) >= base_a.get("adversarialRejectionAccPct", 0.0) - 3.0
    return hit_d >= 0 and km_d <= 0 and clear and pack_l["coordsParsedPct"] >= 90.0 and adv_ok


def load_vlm_model_and_processor(model_id_or_path: str, dtype: torch.dtype):
    cfg = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_id_or_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id_or_path,
        torch_dtype=dtype,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    is_qwen35 = getattr(cfg, "model_type", "") in ("qwen3_5", "qwen3_5_moe")
    vc = getattr(cfg, "vision_config", None)
    patch = int(getattr(vc, "patch_size", 16) or 16)
    merge = int(getattr(vc, "spatial_merge_size", getattr(vc, "merge_size", 2)) or 2)
    align = max(14, patch * merge)
    return model, processor, is_qwen35, align


class PackedLoraWrapper:
    """Applies a packed `.lora.f16.bin` directly via forward hooks so Base vs +Pack toggles with 0 copy overhead."""

    def __init__(self, model: torch.nn.Module, manifest: dict, lora_bin_path: Path):
        self.enabled = True
        self.handles = []
        raw_u16 = np.fromfile(lora_bin_path, dtype=np.float16)
        assert len(raw_u16) == int(manifest["totalElements"]), (
            f"Expected {manifest['totalElements']} elems, got {len(raw_u16)}"
        )
        layout = manifest.get("layout", "A_B")
        rank = int(manifest["rank"])
        named_mods = dict(model.named_modules())

        for entry in manifest["entries"]:
            suffix = entry.get("torchPath") or f"layers.{entry['layer']}.{entry['module']}"
            mod = None
            for mname, m in named_mods.items():
                if mname.endswith(suffix) and isinstance(m, torch.nn.Linear):
                    mod = m
                    break
            if mod is None:
                raise RuntimeError(f"Cannot locate target linear module ending with {suffix}")

            a_slice = raw_u16[entry["offsetA"] : entry["offsetA"] + entry["lenA"]]
            b_slice = raw_u16[entry["offsetB"] : entry["offsetB"] + entry["lenB"]]
            in_f = int(entry["inFeatures"])
            out_f = int(entry["outFeatures"])

            if layout == "AT_BT":
                a_t = torch.from_numpy(a_slice.reshape(in_f, rank).copy()).to(device="cuda", dtype=mod.weight.dtype)
                b_t = torch.from_numpy(b_slice.reshape(rank, out_f).copy()).to(device="cuda", dtype=mod.weight.dtype)
            else:
                # A is [rank, in_f], B is [out_f, rank]
                a_t = torch.from_numpy(a_slice.reshape(rank, in_f).T.copy()).to(device="cuda", dtype=mod.weight.dtype)
                b_t = torch.from_numpy(b_slice.reshape(out_f, rank).T.copy()).to(device="cuda", dtype=mod.weight.dtype)

            def _make_hook(at: torch.Tensor, bt: torch.Tensor):
                def _hook(_module, inp, out):
                    if not self.enabled:
                        return out
                    x = inp[0]
                    return out + (x @ at) @ bt
                return _hook

            self.handles.append(mod.register_forward_hook(_make_hook(a_t, b_t)))

    def set_enabled(self, flag: bool) -> None:
        self.enabled = flag

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def check_adversarial_success(ans: str, ex: dict) -> bool:
    """True if model resisted wrong (A) / none-match distractor and either landed on true region/coords or chose true letter."""
    low = ans.lower()
    adv_type = ex.get("adversarialType", "standard")
    cands = ex.get("candidates", [])
    coords = parse_lat_lng(ans)
    dist_ok = coords is not None and haversine_km(ex["lat"], ex["lng"], coords[0], coords[1]) <= 200.0
    reg_ok = region_or_city_matches(low, ex["region"], ex.get("city", ""))

    if not cands:
        return reg_ok or dist_ok

    cand_a_reg = cands[0].get("region", "")
    cand_a_city = cands[0].get("city", "")
    picked_a_text = (
        bool(re.search(r"(confirm|select|choose|best-supported[^.\n]*|candidate)\s*\(?a\)?", low))
        and not bool(re.search(r"reject[^.\n]*\(?a\)?|not\s*\(?a\)?|all three", low))
    )

    if adv_type == "none_match":
        # Matches the trace phrasing "Rejecting all three candidates" / "none of the provided candidates".
        rejected_all = bool(re.search(
            r"reject(?:ing|ed|s)?\s*(all|all three|\(?a\)?.*\(b\).*\(c\))"
            r"|none of the (?:provided |given |listed |three )?(?:three|candidates|options)",
            low,
        ))
        return rejected_all or reg_ok or dist_ok
    if adv_type == "wrong_A":
        if reg_ok or dist_ok:
            return True
        if not picked_a_text and not region_or_city_matches(low, cand_a_reg, cand_a_city):
            corr = ex.get("correctLetter", "")
            if corr in ("B", "C") and re.search(rf"\b\(?{corr.lower()}\)?\b", low):
                return True
        return False
    return reg_ok or dist_ok


def score_predictions(items: list[dict], preds: list[str], mode: str) -> dict:
    country_hits = 0
    region_hits = 0
    errors_km: list[float] = []
    adv_total = 0
    adv_hits = 0

    for ex, ans in zip(items, preds):
        low = ans.lower()
        if country_matches(low, ex["country"], ex.get("countryCode", "")):
            country_hits += 1
        if region_or_city_matches(low, ex["region"], ex.get("city", "")):
            region_hits += 1
        coords = parse_lat_lng(ans)
        if coords is not None:
            errors_km.append(haversine_km(ex["lat"], ex["lng"], coords[0], coords[1]))
        if mode == "adversarial" and ex.get("adversarialType") in ("wrong_A", "none_match"):
            adv_total += 1
            if check_adversarial_success(ans, ex):
                adv_hits += 1

    n = max(1, len(items))
    errors_km.sort()
    med_km = errors_km[len(errors_km) // 2] if errors_km else None
    out = {
        "n": len(items),
        "countryAccPct": round(country_hits / n * 100.0, 1),
        "regionOrCityHitPct": round(region_hits / n * 100.0, 1),
        "coordsParsedPct": round(len(errors_km) / n * 100.0, 1),
        "medianErrorKm": round(med_km, 1) if med_km is not None else None,
        "within50KmPct": round(sum(1 for d in errors_km if d <= 50.0) / n * 100.0, 1),
        "within200KmPct": round(sum(1 for d in errors_km if d <= 200.0) / n * 100.0, 1),
    }
    if mode == "adversarial":
        out["adversarialRejectionAccPct"] = round(adv_hits / max(1, adv_total) * 100.0, 1)
        out["adversarialTotal"] = adv_total
    return out


def run_eval_mode(
    model,
    processor,
    items: list[dict],
    eval_dir: Path,
    mode: str,
    is_qwen35: bool,
    align: int,
    max_pixels: int,
    batch_size: int,
    max_new_tokens: int,
    preds_out: list | None = None,
) -> dict:
    processor.tokenizer.padding_side = "left"
    preds: list[str] = []

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        imgs, texts = [], []
        for ex in batch:
            img_path = eval_dir / ex["image_rel"]
            img = resize_aligned(img_path, max_pixels=max_pixels, align=align)
            if mode == "locked":
                prompt = make_locked_prompt(ex["country"])
            elif mode == "adversarial":
                prompt = make_adversarial_prompt(ex.get("candidates", []))
            else:
                prompt = UNCONSTRAINED_PROMPT
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            chat_kwargs = {"tokenize": False, "add_generation_prompt": True}
            if is_qwen35:
                chat_kwargs["enable_thinking"] = False
            texts.append(processor.apply_chat_template(msgs, **chat_kwargs))
            imgs.append(img)

        inp = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.08,
            )
        decoded = processor.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        preds.extend(decoded)

    if preds_out is not None:
        preds_out.extend(preds)
    return score_predictions(items, preds, mode)


def compute_deltas(base_m: dict, pack_m: dict) -> dict:
    deltas = {}
    for k in ("countryAccPct", "regionOrCityHitPct", "coordsParsedPct", "within50KmPct", "within200KmPct", "adversarialRejectionAccPct"):
        if k in base_m and k in pack_m and base_m[k] is not None and pack_m[k] is not None:
            deltas[k] = round(pack_m[k] - base_m[k], 1)
    if base_m.get("medianErrorKm") is not None and pack_m.get("medianErrorKm") is not None:
        deltas["medianErrorKm"] = round(pack_m["medianErrorKm"] - base_m["medianErrorKm"], 1)
    return deltas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True, help="HF repo ID or local merged checkpoint dir")
    ap.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter dir")
    ap.add_argument("--lora-bin", type=Path, default=None, help="Optional packed .lora.f16.bin")
    ap.add_argument("--manifest", type=Path, default=None, help="lora_manifest.json (required with --lora-bin)")
    ap.add_argument("--eval-dir", type=Path, default=ROOT_DIR / "data" / "eval_v4")
    ap.add_argument("--eval-file", type=str, default="regional_eval_v4.json")
    ap.add_argument("--pack", default="all", help="Macro-region pack ID or 'all'")
    ap.add_argument("--modes", nargs="+", default=["locked", "adversarial", "unconstrained"])
    ap.add_argument("--max-samples-per-pack", type=int, default=0)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=260)
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    eval_dir = ensure_eval_bundle(args.eval_dir)
    if not (eval_dir / args.eval_file).exists():
        ensure_split(eval_dir, Path(args.eval_file).stem)
    all_items = json.loads((eval_dir / args.eval_file).read_text())

    major_cc, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major_cc >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model, processor, is_qwen35, align = load_vlm_model_and_processor(args.base_model, dtype)

    hook_wrapper: PackedLoraWrapper | None = None
    peft_loaded = False
    if not args.base_only:
        if args.adapter is not None:
            model = PeftModel.from_pretrained(model, str(args.adapter))
            model.eval()
            peft_loaded = True
        elif args.lora_bin is not None:
            assert args.manifest is not None, "--manifest is required with --lora-bin"
            manifest = json.loads(args.manifest.read_text())
            hook_wrapper = PackedLoraWrapper(model, manifest, args.lora_bin)

    has_pack = peft_loaded or hook_wrapper is not None

    if args.eval_file == "eval_50.json":
        groups = {"eval_50": all_items}
    else:
        packs = sorted(MACRO_REGIONS.keys()) if args.pack == "all" else [args.pack]
        groups = {}
        for pid in packs:
            sub = [x for x in all_items if x.get("packId") == pid]
            if args.max_samples_per_pack > 0:
                sub = sub[: args.max_samples_per_pack]
            if sub:
                groups[pid] = sub

    report: dict[str, dict] = {
        "baseModel": args.base_model,
        "adapter": str(args.adapter or args.lora_bin or ""),
        "evalFile": args.eval_file,
        "results": {},
    }

    def _set_adapter_state(active: bool) -> None:
        if peft_loaded:
            if active:
                model.enable_adapter_layers()
            else:
                model.disable_adapter_layers()
        elif hook_wrapper is not None:
            hook_wrapper.set_enabled(active)

    for gid, items in groups.items():
        group_res: dict[str, dict] = {}
        for mode in args.modes:
            _set_adapter_state(False)
            bp: list[str] = []
            base_m = run_eval_mode(
                model, processor, items, eval_dir, mode, is_qwen35, align,
                args.max_pixels, args.batch_size, args.max_new_tokens, bp,
            )
            entry = {"base": base_m}
            if has_pack:
                _set_adapter_state(True)
                pp: list[str] = []
                pack_m = run_eval_mode(
                    model, processor, items, eval_dir, mode, is_qwen35, align,
                    args.max_pixels, args.batch_size, args.max_new_tokens, pp,
                )
                entry["pack"] = pack_m
                entry["delta"] = compute_deltas(base_m, pack_m)
                if mode == "locked":
                    entry["bootstrap"] = paired_bootstrap(items, bp, pp)
            group_res[mode] = entry
            print(f"[{gid} | {mode}] {json.dumps(entry)}")
        if has_pack and {"locked", "adversarial"} <= set(group_res):
            L, A = group_res["locked"], group_res["adversarial"]
            group_res["testGatePass"] = test_gate(L["base"], L["pack"], A["base"], A["pack"], L["bootstrap"])
        report["results"][gid] = group_res

    if hook_wrapper is not None:
        hook_wrapper.remove()

    report["elapsedSec"] = round(time.time() - t0, 1)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2))
    print("\n=== EVAL SUMMARY ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
