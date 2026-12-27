"""Turns the result of teach.py into the file the page loads, and the test photos into input for calibrate.mjs.

    python scripts/areas/pack.py <work folder of teach.py> <provinces.geojson> <output folder>

The provinces are Natural Earth's ne_10m_admin_1_states_provinces.geojson (public domain). Needs numpy, shapely,
pillow and requests. Writes
  areas.raw.bin and places.bin    the areas for the page; how much to shade is still empty
  <size>/<kind>.json and .f32     the test photos, for both sizes of the model and each kind of photo
  tests/weights.json              with which the tests compare the page's sums with those of teach.py
"""
import base64
import json
import struct
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent

from teach import REACH, REGIONS, weights

work, provinces, out = Path(sys.argv[1]).expanduser(), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
z = np.load(work / "results/areas.npz")
photos = json.loads((work / "photos.json").read_text())
names = json.loads((HERE / "countries.json").read_text())["names"]

# countries of a cell: the shares of its photos, without the odd photo just across a border
countries = []
for votes in json.loads(str(z["votes"])):
    top = [(c, n) for c, n in sorted(votes.items(), key=lambda e: -e[1]) if c and n >= 0.02 * sum(votes.values())]
    total = sum(n for _, n in top)
    countries.append([[c, round(n / total, 3)] for c, n in top])
# an older area belongs to the country it lies in; one just off the coast to that of the nearest new area
mid, new = z["mid"], len(z["head"])
for c, code in zip(mid[new:], z["old_cc"], strict=True):
    countries.append([[str(code), 1]] if code else countries[int((mid[:new] @ c).argmax())])
known = {}
for votes in json.loads(str(z["votes"])):
    for code, n in votes.items():
        known[code] = known.get(code, 0) + n

# name of the province around the middle of a cell, or the nearest one of the same country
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
old = np.load(HERE / "old_weights.npz")
arrays = {
    "r": z["h"].astype("f4"),
    "w1": w1.astype("f2"),
    "b1": b1.astype("f4"),
    "w2": z["w2"].astype("f2"),
    "b2": z["b2"].astype("f4"),
    "head": np.round(head / big * 127).astype("i1"),
    "scale": (z["scale"] * big[:, 0] / 127).astype("f4"),
    "bias": z["bias"].astype("f4"),
    "oldHead": old["head"],
    "oldStep": old["step"],
    "trust": z["u"].astype("f4"),
}
body, listed = b"", {}
for name, a in arrays.items():
    listed[name] = [a.dtype.str[1:], len(body), a.size]
    body += a.tobytes()
    body += b"\0" * (-len(body) % 4)
used = sorted({c for x in countries for c, _ in x})
header = json.dumps(
    {
        "dim": w1.shape[1], "hidden": w1.shape[0], "out": head.shape[1], "n": len(mid), "spreadKm": 0,
        "old": {"n": len(mid) - new, "reach": REACH, **{k: float(z[k]) for k in "tgc"}}, "levels": {},
        "countries": countries, "regions": regions, "names": {c: names[c] for c in used}, "known": {c: known.get(c, 0) for c in used}, "arrays": listed,
    },
    ensure_ascii=False, separators=(",", ":"),
).encode()  # fmt: skip
start = -(-(4 + len(header)) // 4) * 4
np.stack([lat, lon], 1).astype("<f4").tofile(out / "places.bin")  # a file of its own because of its licence
(out / "areas.raw.bin").write_bytes((struct.pack("<I", len(header)) + header).ljust(start, b"\0") + body)
print(f"{new} new and {len(mid) - new} older areas in {len(used)} countries and territories, {(start + len(body)) / 1e6:.1f} MB")

region_of = {c: k for k, v in REGIONS.items() for c in v}
for size in ("large", "small"):
    (out / size).mkdir(exist_ok=True)
    t = np.load(work / f"results/test_{size}.npz")
    kinds = np.array([photos[i]["kind"] for i in t["i"]])
    for kind in sorted(set(kinds)):
        s = np.flatnonzero(kinds == kind)
        rows = [photos[i] for i in t["i"][s]]
        group = ["In crisis" if "crisis" in kind else region_of.get(r["cc"], "Other") for r in rows]
        stem = kind.replace(", ", "-")
        (out / size / f"{stem}.json").write_text(json.dumps([{"lat": r["lat"], "lon": r["lon"], "cc": r["cc"], "group": g} for r, g in zip(rows, group, strict=True)]))
        t["v"][s].astype("f4").tofile(out / size / f"{stem}.f32")
        print(f"  {size} model, {kind}: {len(s)} test photos")

# three test photos' vectors and the ten heaviest areas each, as teach.py computes them
v = t["v"][:: len(t["v"]) // 3][:3]
x = weights({k: z[k] for k in z.files if k not in ("votes", "old_cc")}, v)
p = np.exp(x - x.max(1, keepdims=True))
p /= p.sum(1, keepdims=True)
top = np.argsort(-p, 1)[:, :10]
(HERE.parent.parent / "tests/weights.json").write_text(json.dumps([{"vector": base64.b64encode(a.astype("<f2").tobytes()).decode(), "cells": c.tolist(), "shares": [round(float(s), 5) for s in q[c]]} for a, c, q in zip(v, top, p, strict=True)]) + "\n")
