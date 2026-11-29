"""Score end-to-end app answers exported by the dev harness (eval.html / src/evalHarness.ts).

Compares, on the same held-out photos:
  sc_city / sc_region / sc_geocell : StreetCLIP-only answers (top hierarchical city, region, geocell)
  vlm                              : StreetCLIP leads + VLM final answer (falls back to sc_city if unparsed)
Usage: python3 scripts/eval/score_e2e.py --split data/eval_v4b/regional_test_v4b.json --results sc=sc.json vlm=vlm.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
from scripts.common.geo_utils import country_matches, haversine_km, parse_lat_lng, region_or_city_matches  # noqa: E402


def sc_answers(r: dict) -> dict[str, tuple[str, tuple[float, float] | None]]:
    """Text (for country/region matching) and point for each StreetCLIP-only answer variant."""
    city, region, geo = r.get("city"), r.get("region"), r.get("geocell")
    country = r.get("country") or ""
    out = {}
    if city:
        out["sc_city"] = (f"{city['name']}, {city['region']}, {city['country']}".lower(), (city["lat"], city["lng"]))
    if region:
        out["sc_region"] = (f"{region['name']}, {region['country']}".lower(), (region["lat"], region["lng"]))
    if geo:
        out["sc_geocell"] = (country.lower(), (geo["lat"], geo["lng"]))
    return out


def per_item(ex: dict, text: str, pt: tuple[float, float] | None) -> tuple[float, float, float]:
    c = float(country_matches(text, ex["country"], ex.get("countryCode", "")))
    h = float(region_or_city_matches(text, ex["region"], ex.get("city", "")))
    km = haversine_km(ex["lat"], ex["lng"], pt[0], pt[1]) if pt else np.nan
    return c, h, km


def summarize(rows: np.ndarray) -> dict:
    c, h, km = rows[:, 0], rows[:, 1], rows[:, 2]
    v = km[~np.isnan(km)]
    return {
        "n": len(rows), "countryPct": round(c.mean() * 100, 1), "regionHitPct": round(h.mean() * 100, 1),
        "medianKm": round(float(np.median(v)), 1) if len(v) else None,
        **{f"le{t}kmPct": round(float((v <= t).sum()) / len(rows) * 100, 1) for t in (25, 200, 750, 2500)},
    }


def boot(a: np.ndarray, b: np.ndarray, n: int = 1000) -> dict:
    """90% paired-bootstrap CI of (b - a) for region hit (pts) and median km."""
    rng = np.random.default_rng(0)
    dh, dk = [], []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        dh.append((b[i, 1].mean() - a[i, 1].mean()) * 100)
        dk.append(np.nanmedian(b[i, 2]) - np.nanmedian(a[i, 2]))
    q = lambda x: [round(float(np.percentile(x, 5)), 1), round(float(np.percentile(x, 95)), 1)]  # noqa: E731
    return {"regionHitDeltaCI90": q(dh), "medianKmDeltaCI90": q(dk)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--results", nargs="+", required=True, help="name=path.json (harness evalSlice dumps)")
    args = ap.parse_args()
    truth = {x["id"]: x for x in json.loads(args.split.read_text())}

    table: dict[str, dict[str, np.ndarray]] = {}
    ids_by_run: dict[str, list[str]] = {}
    for spec in args.results:
        name, path = spec.split("=", 1)
        recs = json.loads(Path(path).read_text())
        cols: dict[str, list] = defaultdict(list)
        for r in recs:
            ex = truth[r["id"]]
            sc = sc_answers(r)
            for k in ("sc_city", "sc_region", "sc_geocell"):  # one row per photo; a missing answer is a miss
                txt, pt = sc.get(k, ("", None))
                cols[k].append(per_item(ex, txt, pt))
            if "vlmText" in r:
                t = r["vlmText"] or ""
                pt = parse_lat_lng(t) or (sc["sc_city"][1] if "sc_city" in sc else None)
                cols["vlm"].append(per_item(ex, t.lower(), pt))
        table[name] = {k: np.array(v, float) for k, v in cols.items()}
        ids_by_run[name] = [r["id"] for r in recs]

    report = {}
    for name, cols in table.items():
        report[name] = {k: summarize(v) for k, v in cols.items()}
        if "vlm" in cols and "sc_city" in cols:
            report[name]["vlm_vs_sc_city"] = boot(cols["sc_city"], cols["vlm"])
        # per pack, best StreetCLIP variant and VLM
        packs = defaultdict(list)
        for i, rid in enumerate(ids_by_run[name]):
            packs[truth[rid]["packId"]].append(i)
        report[name]["perPack"] = {
            p: {k: {kk: summarize(v[idx])[kk] for kk in ("regionHitPct", "medianKm", "le200kmPct")} for k, v in cols.items()}
            for p, idx in sorted(packs.items())
        }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
