"""Turns the result of teach.py into the file the page loads, and the test photos into input for calibrate.mjs.

    python scripts/areas/pack.py <results folder> <model> <provinces.geojson> <output folder>

The results folder holds photos.json and final/<model>.npz with final/<model>_test.npz. The provinces are Natural
Earth's ne_10m_admin_1_states_provinces.geojson (public domain). Needs numpy and shapely.
Writes areas.raw.bin (its levels are still empty) and, per kind of test photo, <kind>.json with <kind>.f32.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from geo_utils import MACRO_REGIONS  # noqa: E402

results, model, provinces, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
z = np.load(results / "final" / f"{model}.npz")
photos = json.loads((results / "photos.json").read_text())
names = json.loads((HERE / "countries.json").read_text())["names"]

# countries of a cell: the shares of its photos, without the odd photo just across a border
countries = []
for votes in json.loads(str(z["votes"])):
    top = [(c, n) for c, n in sorted(votes.items(), key=lambda e: -e[1]) if c and n >= 0.02 * sum(votes.values())]
    total = sum(n for _, n in top)
    countries.append([[c, round(n / total, 3)] for c, n in top])
known = {}
for _, _, code, _, use, *_ in photos:
    if use == "teach" and code:
        known[code] = known.get(code, 0) + 1

# name of the province around the middle of a cell, or the nearest one of the same country
mid = z["mid"]
lat, lon = np.degrees(np.arcsin(np.clip(mid[:, 2], -1, 1))), np.degrees(np.arctan2(mid[:, 1], mid[:, 0]))
CRIMEA = {"UA-43", "UA-40"}  # Natural Earth lists them under Russia; see countries.mjs
by_country = {}
for f in json.loads(Path(provinces).read_text())["features"]:
    p = f["properties"]
    code = "UA" if p["iso_3166_2"] in CRIMEA else {"Northern Cyprus": "CY", "Somaliland": "SO"}.get(p["admin"], p["iso_a2"])
    name = p["name_en"] or p["name"]
    if name:
        by_country.setdefault(code, []).append((shape(f["geometry"]).buffer(0), name))
trees = {c: (STRtree([g for g, _ in v]), [n for _, n in v]) for c, v in by_country.items()}
regions = []
for la, lo, c in zip(lat, lon, countries, strict=True):
    code = c[0][0] if c else ""
    regions.append(trees[code][1][int(trees[code][0].nearest(Point(lo, la)))] if code in trees else names.get(code, ""))

w1 = z["w1"].astype("f4") / z["std"]
b1 = z["b1"] - w1 @ z["mean"]
head = z["head"].astype("f4")
big = np.abs(head).max(1, keepdims=True)
arrays = {
    "ll": np.stack([lat, lon], 1).astype("f4"),
    "r": z["h"].astype("f4"),
    "w1": w1.astype("f2"),
    "b1": b1.astype("f4"),
    "w2": z["w2"].astype("f2"),
    "b2": z["b2"].astype("f4"),
    "head": np.round(head / big * 127).astype("i1"),
    "scale": (z["scale"] * big[:, 0] / 127).astype("f4"),
    "bias": z["bias"].astype("f4"),
}
body, listed = b"", {}
for name, a in arrays.items():
    listed[name] = [a.dtype.str[1:], len(body), a.size]
    body += a.tobytes()
    body += b"\0" * (-len(body) % 4)
used = sorted({c for x in countries for c, _ in x})
header = json.dumps(
    {
        "model": model, "dim": w1.shape[1], "hidden": w1.shape[0], "out": head.shape[1], "n": len(head), "spreadKm": 0, "levels": [],
        "countries": countries, "regions": regions, "names": {c: names[c] for c in used}, "known": {c: known.get(c, 0) for c in used}, "arrays": listed,
    },
    ensure_ascii=False, separators=(",", ":"),
).encode()  # fmt: skip
start = -(-(4 + len(header)) // 4) * 4
(out / "areas.raw.bin").write_bytes((struct.pack("<I", len(header)) + header).ljust(start, b"\0") + body)
print(f"{len(head)} cells in {len(used)} countries and territories, {(start + len(body)) / 1e6:.1f} MB")

region_of = {c: v["title"] for v in MACRO_REGIONS.values() for c in v["countries"]}
t = np.load(results / "final" / f"{model}_test.npz")
kinds = np.array([photos[i][3] for i in t["i"]])
for kind in sorted(set(kinds)):
    s = np.flatnonzero(kinds == kind)
    rows = [photos[i] for i in t["i"][s]]
    group = [("In crisis" if "crisis" in kind else region_of.get(r[2], "Other")) for r in rows]
    stem = kind.replace(", ", "-")
    (out / f"{stem}.json").write_text(json.dumps([{"lat": r[0], "lon": r[1], "cc": r[2], "group": g} for r, g in zip(rows, group, strict=True)]))
    t["v"][s].astype("f4").tofile(out / f"{stem}.f32")
    print(f"  {kind}: {len(s)} test photos")
