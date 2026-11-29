"""Phase 3.3: aggregate shipped `packs/<id>.lora.json` A/B reports into `packs/manifest.json` on HF.

Only packs with shipApproved=true AND a matching .lora.f16.bin in the repo are listed.
Usage: python3 scripts/export/build_pack_manifest.py [--repo kolenyo/GeoAgent-Qwen3-VL-2B-ONNX] [--push]
"""

import argparse
import json

from huggingface_hub import HfApi, hf_hub_download

KEYS = ("packId", "title", "rank", "layout", "bytes", "baseMedianKm", "packMedianKm", "baseHitPct",
        "packHitPct", "baseAdversarialPct", "packAdversarialPct", "shipApproved", "selectedStage", "trainSamples")

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="kolenyo/GeoAgent-Qwen3-VL-2B-ONNX")
ap.add_argument("--push", action="store_true")
args = ap.parse_args()

api = HfApi()
files = set(api.list_repo_files(args.repo))
lora_manifest = json.load(open(hf_hub_download(args.repo, "lora_manifest.json")))
packs = {}
for f in sorted(files):
    if not f.endswith(".lora.json"):
        continue
    meta = json.load(open(hf_hub_download(args.repo, f)))
    if meta.get("shipApproved") and f.replace(".lora.json", ".lora.f16.bin") in files:
        packs[meta["packId"]] = {k: meta[k] for k in KEYS if k in meta}

manifest = {"modelId": "geoagent-v4", "repoId": args.repo, "rank": lora_manifest["rank"],
            "layout": lora_manifest["layout"], "packs": packs}
out = json.dumps(manifest, indent=2)
print(out)
if args.push:
    api.upload_file(path_or_fileobj=out.encode(), path_in_repo="packs/manifest.json", repo_id=args.repo,
                    commit_message=f"Update packs/manifest.json ({len(packs)} A/B-verified packs: {', '.join(packs)})")
