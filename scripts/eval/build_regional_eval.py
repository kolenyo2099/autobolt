"""Phase 0.1: Build frozen, leakage-free regional A/B evaluation splits (60-100 imgs/pack)
plus the frozen eval_50 benchmark for AutoBolt v4.

Sources:
  1. ghost233lism/GeoSeek (GeoSeek_Val.json strictly disjoint from eval_50, v2 SFT 600, v3 GRPO 240)
  2. osv5m/osv5m (test.csv + images/test/04.zip)
  3. globe-project/MP16-Reason (metadata/mp16-reason-test.csv + eval_images.zip)

Held-out TEST split (2026-11-28): `--out-name regional_test_v4b --target-per-pack 240 --exclude ...`
builds a larger set that is >= 1 km from training harvest + existing eval coords, used only for the final
ship gate (candidate selection stays on the 80/pack dev split, so the gate is not selection-biased).

Outputs under data/eval_v4/:
  - eval_50.json
  - regional_eval_v4.json
  - images/<id>.jpg
  - Optionally pushes bundle to Hugging Face dataset `kolenyo/autobolt-v4-eval`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import shutil
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from scripts.common.geo_utils import (  # noqa: E402
    MACRO_REGIONS,
    SpatialGridIndex,
    haversine_km,
    iso2_to_country_name,
    parse_geoseek_solution,
    reconstruct_geoseek_splits,
    resolve_pack_id,
)

GEOSEEK_REPO = "ghost233lism/GeoSeek"
OSV5M_REPO = "osv5m/osv5m"
MP16_REPO = "globe-project/MP16-Reason"
DEFAULT_HF_EVAL_REPO = "kolenyo/autobolt-v4-eval"


def _save_valid_rgb(src_bytes: bytes, out_path: Path, max_side: int = 768) -> bool:
    try:
        with Image.open(io.BytesIO(src_bytes)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if min(w, h) < 200:
                return False
            if max(w, h) > max_side:
                s = max_side / max(w, h)
                im = im.resize((max(224, int(w * s)), max(224, int(h * s))), Image.Resampling.BICUBIC)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_path, format="JPEG", quality=92)
        return True
    except Exception:
        return False


def build_adversarial_candidates(
    ex: dict,
    same_pack_pool: list[dict],
    rng: random.Random,
    adv_type: str,
) -> dict:
    """Attach deterministic A/B/C verification challenge to each eval item."""
    same_country_far = [
        p for p in same_pack_pool
        if p["id"] != ex["id"]
        and p["country"].lower() == ex["country"].lower()
        and haversine_km(ex["lat"], ex["lng"], p["lat"], p["lng"]) >= 60.0
        and p["region"].lower() != ex["region"].lower()
    ]
    same_pack_far = [
        p for p in same_pack_pool
        if p["id"] != ex["id"]
        and haversine_km(ex["lat"], ex["lng"], p["lat"], p["lng"]) >= 80.0
        and p["region"].lower() != ex["region"].lower()
    ]
    pool = same_country_far if len(same_country_far) >= 3 else same_pack_far
    if len(pool) < 3:
        pool = [p for p in same_pack_pool if p["id"] != ex["id"]]

    def _to_cand(item: dict, src_lbl: str) -> dict:
        return {
            "country": item["country"],
            "region": item["region"],
            "city": item.get("city") or item["region"],
            "lat": round(float(item["lat"]), 4),
            "lng": round(float(item["lng"]), 4),
            "sourceLabel": src_lbl,
        }

    dists = rng.sample(pool, min(3, len(pool)))
    while len(dists) < 3:
        dists.append(ex)

    if adv_type == "none_match":
        cands = [
            _to_cand(dists[0], "GeoNames City"),
            _to_cand(dists[1], "GeoNames City"),
            _to_cand(dists[2], "GeoCLIP Grid"),
        ]
        correct_letter = "NONE"
    elif adv_type == "wrong_A":
        true_pos = rng.choice([1, 2])  # B or C
        cands = [
            _to_cand(dists[0], "GeoNames City"),
            _to_cand(dists[1], "StreetCLIP Admin-1"),
            _to_cand(dists[2], "GeoCLIP Grid"),
        ]
        cands[true_pos] = _to_cand(ex, "StreetCLIP Admin-1" if true_pos == 1 else "GeoCLIP Grid")
        correct_letter = ["A", "B", "C"][true_pos]
    else:
        true_pos = rng.choice([0, 1, 2])
        cands = [
            _to_cand(dists[0], "GeoNames City"),
            _to_cand(dists[1], "StreetCLIP Admin-1"),
            _to_cand(dists[2], "GeoCLIP Grid"),
        ]
        cands[true_pos] = _to_cand(ex, "GeoNames City" if true_pos == 0 else "StreetCLIP Admin-1")
        correct_letter = ["A", "B", "C"][true_pos]

    return {
        "adversarialType": adv_type,
        "correctLetter": correct_letter,
        "candidates": cands,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "eval_v4")
    ap.add_argument("--target-per-pack", type=int, default=80, help="Frozen eval size per macro-region (60-100)")
    ap.add_argument("--skip-osv5m", action="store_true")
    ap.add_argument("--skip-mp16", action="store_true")
    ap.add_argument("--push", action="store_true", help="Upload eval bundle to kolenyo/autobolt-v4-eval")
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_EVAL_REPO)
    ap.add_argument("--out-name", default="regional_eval_v4", help="Output JSON stem (tar: <stem>_images.tar.gz unless default)")
    ap.add_argument("--id-prefix", default="", help="Prefix for item ids / image names (avoid collisions across splits)")
    ap.add_argument("--osv-zips", default="04", help="Comma list of OSV-5M images/test/<nn>.zip shards")
    ap.add_argument("--max-osv", type=int, default=16)
    ap.add_argument("--max-mp16", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="repo_type:repo_id:path JSON files whose items (list or {'items': [...]}) lat/lng are excluded within 1 km")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    img_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    print("1. Reconstructing frozen eval_50 & fresh GeoSeek_Val pool...")
    val_path = Path(hf_hub_download(GEOSEEK_REPO, "GeoSeek_Val.json", repo_type="dataset"))
    raw_val = json.loads(val_path.read_text())
    eval_50_raw, _, v2_sft_imgs, v3_grpo_imgs = reconstruct_geoseek_splits(raw_val)
    eval_50_imgs = {x["rel_img"] for x in eval_50_raw}

    # Build >= 1.0 km exclusion grid around eval_50 (and keep coords for exact verification)
    eval50_grid = SpatialGridIndex()
    for x in eval_50_raw:
        eval50_grid.add(x["lat"], x["lng"])
    excl_coords: list[tuple[float, float]] = []
    for spec in args.exclude:
        rtype, repo, path = spec.split(":", 2)
        data = json.loads(Path(hf_hub_download(repo, path, repo_type=rtype)).read_text())
        items = data["items"] if isinstance(data, dict) else data
        for it in items:
            eval50_grid.add(float(it["lat"]), float(it["lng"]))
            excl_coords.append((float(it["lat"]), float(it["lng"])))
        print(f"   Excluding {len(items)} coords (>= 1 km) from {repo}/{path}")

    # Download eval_50 images locally so eval_50 can run reproducibly
    eval_50_items: list[dict] = []

    def _dl_geoseek(item: dict, tag: str) -> dict | None:
        try:
            lp = Path(hf_hub_download(GEOSEEK_REPO, item["rel_img"], repo_type="dataset"))
            stem = Path(item["rel_img"]).stem
            out_img = img_dir / f"{tag}_{stem}.jpg"
            if not out_img.exists():
                if not _save_valid_rgb(lp.read_bytes(), out_img):
                    return None
            rec = dict(item)
            rec["id"] = f"{tag}_{stem}"
            rec["image_rel"] = f"images/{out_img.name}"
            rec["source"] = "geoseek"
            return rec
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_dl_geoseek, x, "eval50") for x in eval_50_raw]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                eval_50_items.append(res)
    eval_50_items.sort(key=lambda x: x["id"])
    print(f"   Saved eval_50: {len(eval_50_items)} images")

    # Gather candidate pools per pack from 3 sources (strictly disjoint from eval_50)
    geoseek_by_pack: dict[str, list[dict]] = defaultdict(list)
    for item in raw_val:
        score = float(item.get("Locability Score", 0) or 0)
        if score < 3.5:
            continue
        country, region, city = parse_geoseek_solution(item.get("solution", ""))
        if not country or not region:
            continue
        m_path = item.get("image_path", "")
        if "images/" not in str(m_path):
            continue
        rel_img = "images/" + str(m_path).split("images/")[-1].split("?")[0]
        if rel_img in eval_50_imgs or rel_img in v2_sft_imgs or rel_img in v3_grpo_imgs:
            continue
        pid = resolve_pack_id(country=country)
        if not pid:
            continue
        lat, lng = float(item.get("lat", 0.0)), float(item.get("lng", 0.0))
        if eval50_grid.has_within(lat, lng, 1.0):
            continue
        geoseek_by_pack[pid].append({
            "rel_img": rel_img,
            "country": country,
            "region": region,
            "city": city,
            "lat": lat,
            "lng": lng,
            "score": score,
            "pack_id": pid,
            "source": "geoseek",
        })
    print("   Fresh GeoSeek candidates per pack:", {k: len(v) for k, v in sorted(geoseek_by_pack.items())})

    osv_by_pack: dict[str, list[dict]] = defaultdict(list)
    osv_zip_path: Path | None = None
    if not args.skip_osv5m:
        shards = [z.strip() for z in args.osv_zips.split(",") if z.strip()]
        print(f"2. Fetching OSV-5M test metadata + images/test/{{{','.join(shards)}}}.zip...")
        test_csv = Path(hf_hub_download(OSV5M_REPO, "test.csv", repo_type="dataset"))
        osv_zips: dict[str, Path] = {}
        zip_ids: dict[str, tuple[str, str]] = {}
        for sh in shards:
            zp = Path(hf_hub_download(OSV5M_REPO, f"images/test/{sh}.zip", repo_type="dataset"))
            osv_zips[sh] = zp
            with zipfile.ZipFile(zp) as zf:
                for name in zf.namelist():
                    if name.lower().endswith((".jpg", ".jpeg", ".png")):
                        zip_ids[Path(name).stem] = (sh, name)
        osv_zip_path = next(iter(osv_zips.values()), None)
        print(f"   OSV-5M test image count across shards: {len(zip_ids)}")
        with test_csv.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rid = str(row.get("id", "")).strip()
                if rid not in zip_ids:
                    continue
                cc = str(row.get("country", "")).strip().upper()
                region = str(row.get("region", "") or row.get("sub-region", "")).strip()
                city = str(row.get("city", "") or "").strip()
                if not cc or not region:
                    continue
                pid = resolve_pack_id(country_code=cc)
                if not pid:
                    continue
                try:
                    lat, lng = float(row["latitude"]), float(row["longitude"])
                except Exception:
                    continue
                if eval50_grid.has_within(lat, lng, 1.0):
                    continue
                osv_by_pack[pid].append({
                    "osv_id": rid,
                    "zip_shard": zip_ids[rid][0],
                    "zip_member": zip_ids[rid][1],
                    "country": iso2_to_country_name(cc),
                    "countryCode": cc,
                    "region": region,
                    "city": city,
                    "lat": lat,
                    "lng": lng,
                    "pack_id": pid,
                    "source": "osv5m_test",
                })
        print("   OSV-5M test candidates per pack:", {k: len(v) for k, v in sorted(osv_by_pack.items())})

    mp16_by_pack: dict[str, list[dict]] = defaultdict(list)
    mp16_zip_path: Path | None = None
    if not args.skip_mp16:
        print("3. Fetching MP16-Reason test metadata + eval_images.zip (1.1 GB)...")
        mp16_csv = Path(hf_hub_download(MP16_REPO, "metadata/mp16-reason-test.csv", repo_type="dataset"))
        mp16_zip_path = Path(hf_hub_download(MP16_REPO, "eval_images.zip", repo_type="dataset"))
        with zipfile.ZipFile(mp16_zip_path) as zf:
            mp16_members = {Path(n).name: n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))}
        print(f"   MP16 eval_images.zip count: {len(mp16_members)}")
        with mp16_csv.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = str(row.get("IMG_ID", "")).strip()
                if img_id not in mp16_members:
                    continue
                try:
                    p_indoor = float(row.get("Prob_indoor", 1.0) or 1.0)
                    lat = float(row["LAT"])
                    lng = float(row["LON"])
                except Exception:
                    continue
                if p_indoor > 0.25:
                    continue
                cc = str(row.get("country_code", "")).strip().upper()
                country = str(row.get("country", "") or iso2_to_country_name(cc)).strip()
                region = str(row.get("state") or row.get("region") or row.get("county") or "").strip()
                city = str(row.get("city") or "").strip()
                if not country or not region:
                    continue
                pid = resolve_pack_id(country=country, country_code=cc)
                if not pid:
                    continue
                if eval50_grid.has_within(lat, lng, 1.0):
                    continue
                mp16_by_pack[pid].append({
                    "mp16_id": Path(img_id).stem,
                    "zip_member": mp16_members[img_id],
                    "country": country,
                    "countryCode": cc,
                    "region": region,
                    "city": city,
                    "lat": lat,
                    "lng": lng,
                    "pack_id": pid,
                    "source": "mp16_reason",
                })
        print("   MP16 outdoor eval candidates per pack:", {k: len(v) for k, v in sorted(mp16_by_pack.items())})

    # Sample balanced 80 images per pack (~50 GeoSeek + ~15 OSV-5M + ~15 MP16, filling shortfall from GeoSeek/OSV)
    print(f"4. Sampling {args.target_per_pack} leakage-free eval images per macro-region...")
    rng = random.Random(args.seed)
    eval_grid = SpatialGridIndex()
    regional_records: list[dict] = []

    osv_zfs = {sh: zipfile.ZipFile(zp) for sh, zp in osv_zips.items()} if osv_zip_path else {}
    osv_zf = bool(osv_zfs)
    mp16_zf = zipfile.ZipFile(mp16_zip_path) if mp16_zip_path else None

    for pid in sorted(MACRO_REGIONS.keys()):
        g_pool = list(geoseek_by_pack[pid])
        o_pool = list(osv_by_pack[pid])
        m_pool = list(mp16_by_pack[pid])
        rng.shuffle(g_pool)
        rng.shuffle(o_pool)
        rng.shuffle(m_pool)

        pack_items: list[dict] = []
        used_locs = SpatialGridIndex()

        def _try_add_item(cand: dict, img_bytes: bytes, uid: str) -> bool:
            lat, lng = cand["lat"], cand["lng"]
            if eval50_grid.has_within(lat, lng, 1.0) or used_locs.has_within(lat, lng, 0.25):
                return False
            out_img = img_dir / f"{args.id_prefix}{pid}_{uid}.jpg"
            if not _save_valid_rgb(img_bytes, out_img):
                return False
            used_locs.add(lat, lng)
            eval_grid.add(lat, lng)
            pack_items.append({
                "id": f"{args.id_prefix}{pid}_{uid}",
                "packId": pid,
                "source": cand["source"],
                "country": cand["country"],
                "countryCode": cand.get("countryCode", ""),
                "region": cand["region"],
                "city": cand.get("city", ""),
                "lat": lat,
                "lng": lng,
                "image_rel": f"images/{out_img.name}",
            })
            return True

        # Target mix: up to 15 OSV-5M, up to 15 MP16, remainder from GeoSeek (plus extra OSV/MP16 if needed)
        n_osv_target = min(args.max_osv, len(o_pool))
        n_mp16_target = min(args.max_mp16, len(m_pool))
        n_geo_target = args.target_per_pack - n_osv_target - n_mp16_target

        if osv_zf:
            for c in o_pool:
                if sum(1 for x in pack_items if x["source"] == "osv5m_test") >= n_osv_target:
                    break
                _try_add_item(c, osv_zfs[c["zip_shard"]].read(c["zip_member"]), f"osv_{c['osv_id']}")

        if mp16_zf:
            for c in m_pool:
                if sum(1 for x in pack_items if x["source"] == "mp16_reason") >= n_mp16_target:
                    break
                _try_add_item(c, mp16_zf.read(c["zip_member"]), f"mp16_{c['mp16_id']}")

        # Download GeoSeek candidates in batches
        geo_needed = args.target_per_pack - len(pack_items)
        geo_batch = g_pool[: max(geo_needed + 20, 60)]
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = {
                pool.submit(hf_hub_download, GEOSEEK_REPO, c["rel_img"], repo_type="dataset"): c
                for c in geo_batch
            }
            for fut in as_completed(futs):
                if len(pack_items) >= args.target_per_pack:
                    continue
                c = futs[fut]
                try:
                    lp = Path(fut.result())
                    _try_add_item(c, lp.read_bytes(), f"gs_{Path(c['rel_img']).stem}")
                except Exception:
                    continue

        # Backfill from remaining GeoSeek, then any unused OSV-5M / MP16 if still short
        if len(pack_items) < args.target_per_pack:
            for c in g_pool[len(geo_batch):]:
                if len(pack_items) >= args.target_per_pack:
                    break
                try:
                    lp = Path(hf_hub_download(GEOSEEK_REPO, c["rel_img"], repo_type="dataset"))
                    _try_add_item(c, lp.read_bytes(), f"gs_{Path(c['rel_img']).stem}")
                except Exception:
                    continue
        for c in o_pool if osv_zf else []:
            if len(pack_items) >= args.target_per_pack:
                break
            _try_add_item(c, osv_zfs[c["zip_shard"]].read(c["zip_member"]), f"osv_{c['osv_id']}")
        for c in m_pool if mp16_zf else []:
            if len(pack_items) >= args.target_per_pack:
                break
            _try_add_item(c, mp16_zf.read(c["zip_member"]), f"mp16_{c['mp16_id']}")

        # Attach deterministic Adversarial Closed-Loop A/B/C verification challenges
        # ~20% none_match, ~25% wrong_A, ~55% standard (where true location is randomly in A/B/C)
        n_pack = len(pack_items)
        adv_plan = (
            ["none_match"] * round(n_pack * 0.20)
            + ["wrong_A"] * round(n_pack * 0.25)
        )
        adv_plan += ["standard"] * max(0, n_pack - len(adv_plan))
        rng.shuffle(adv_plan)
        for item, adv_t in zip(pack_items, adv_plan[:n_pack]):
            adv = build_adversarial_candidates(item, pack_items, rng, adv_t)
            item.update(adv)

        regional_records.extend(pack_items)
        src_counts = Counter(x["source"] for x in pack_items)
        adv_counts = Counter(x["adversarialType"] for x in pack_items)
        print(f"   [{pid}] final={len(pack_items)} sources={dict(src_counts)} adv={dict(adv_counts)}")

    for zf in osv_zfs.values():
        zf.close()
    if mp16_zf:
        mp16_zf.close()

    # Final spatial audit: assert ZERO overlaps < 1.0 km between regional_records and eval_50
    min_dist_km = 99999.0
    for r in regional_records:
        for e in eval_50_items:
            d = haversine_km(r["lat"], r["lng"], e["lat"], e["lng"])
            if d < min_dist_km:
                min_dist_km = d
            assert d >= 1.0, f"Leakage detected: {r['id']} vs {e['id']} = {d:.3f} km"
    print(f"5. Spatial leakage audit passed! Min distance regional_eval vs eval_50 = {min_dist_km:.2f} km")
    if excl_coords:
        ex_grid = SpatialGridIndex()
        for la, lo in excl_coords:
            ex_grid.add(la, lo)
        bad = [r["id"] for r in regional_records if ex_grid.has_within(r["lat"], r["lng"], 1.0)]
        assert not bad, f"Leakage vs excluded coords: {bad[:5]}"
        print(f"   Exclusion audit passed: 0 of {len(regional_records)} items within 1 km of {len(excl_coords)} excluded coords")

    (out_dir / "eval_50.json").write_text(json.dumps(eval_50_items, indent=2))
    (out_dir / f"{args.out_name}.json").write_text(json.dumps(regional_records, indent=2))
    print(f"   Wrote {out_dir / 'eval_50.json'} ({len(eval_50_items)} items)")
    print(f"   Wrote {out_dir / (args.out_name + '.json')} ({len(regional_records)} items)")

    if args.push:
        tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
        api = HfApi(token=tok)
        api.create_repo(repo_id=args.hf_repo, repo_type="dataset", exist_ok=True)
        tar_path = out_dir / ("eval_v4_images.tar.gz" if args.out_name == "regional_eval_v4" else f"{args.out_name}_images.tar.gz")
        print(f"6. Packing {tar_path.name} and pushing to {args.hf_repo}...")
        with tarfile.open(tar_path, "w:gz") as tf:
            keep = {Path(r["image_rel"]).name for r in regional_records} | {Path(r["image_rel"]).name for r in eval_50_items}
            for p in sorted(img_dir.glob("*.jpg")):
                if args.out_name != "regional_eval_v4" and p.name not in keep - {Path(r["image_rel"]).name for r in eval_50_items}:
                    continue
                tf.add(p, arcname=f"images/{p.name}")
        files = [out_dir / f"{args.out_name}.json", tar_path]
        if args.out_name == "regional_eval_v4":
            files.insert(0, out_dir / "eval_50.json")
        for f in files:
            api.upload_file(
                path_or_fileobj=str(f),
                path_in_repo=f.name,
                repo_id=args.hf_repo,
                repo_type="dataset",
                commit_message=f"Upload frozen Phase 0 {f.name}",
            )
        print(f"   Published frozen eval bundle to https://huggingface.co/datasets/{args.hf_repo}")


if __name__ == "__main__":
    main()
