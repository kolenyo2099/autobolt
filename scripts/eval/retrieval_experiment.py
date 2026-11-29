"""Does reference-photo retrieval improve StreetCLIP's location, and how many references are needed?

1. embed: StreetCLIP (geolocal/StreetCLIP, fp16 on MPS/CUDA) image embeddings for the queries and the references,
   cached in data/emb_cache/<name>.npz
2. eval: for each reference budget per region (e.g. 500 / 2000 / all), compare
   - geocell : the app's answer (5,000-cell head, prob-weighted mean within 300 km of the top cell)
   - knn     : nearest references by fingerprint, weighted by the geocell prob of their area; answer = centre of the
               densest cluster of the top-k matches
   Hyper-parameters are picked on --tune (dev split) and only reported on --test.

Usage:
  python3 scripts/eval/retrieval_experiment.py --budgets 500 2000 100000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "data" / "emb_cache"


def load_items(path: Path, img_root: Path) -> list[dict]:
    d = json.loads(path.read_text())
    d = d["items"] if isinstance(d, dict) else d
    out = []
    for x in d:
        if x.get("isRoiCrop"):
            continue
        p = img_root / x["image_rel"]
        if p.exists():
            out.append({**x, "path": str(p)})
    return out


def embed(name: str, items: list[dict], bs: int = 32) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.npz"
    ids = [x["id"] for x in items]
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if list(z["ids"]) == ids:
            return z["emb"]
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("geolocal/StreetCLIP", torch_dtype=torch.float16).to(dev).eval()
    proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
    embs = []
    for i in range(0, len(items), bs):
        ims = []
        for x in items[i : i + bs]:
            try:
                ims.append(Image.open(x["path"]).convert("RGB"))
            except Exception:
                ims.append(Image.new("RGB", (336, 336)))
        with torch.no_grad():
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev, torch.float16)
            e = model.visual_projection(model.vision_model(pixel_values=px).pooler_output).float()
            e = torch.nn.functional.normalize(e, dim=-1)
        embs.append(e.cpu().numpy().astype(np.float16))
        if (i // bs) % 50 == 0:
            print(f"   {name}: {i + len(ims)}/{len(items)}", flush=True)
    emb = np.concatenate(embs)
    np.savez(f, ids=np.array(ids, dtype=object), emb=emb)
    return emb


def to_xyz(lat, lng):
    la, lo = np.radians(lat), np.radians(lng)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def hav(lat1, lng1, lat2, lng2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lng2 - lng1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def from_xyz(v):
    v = v / np.linalg.norm(v)
    return float(np.degrees(np.arcsin(v[2]))), float(np.degrees(np.arctan2(v[1], v[0])))


class Geocells:
    def __init__(self):
        m = ROOT / "public" / "models"
        self.head = np.fromfile(m / "geocells_head.f16.bin", dtype=np.float16).astype(np.float32).reshape(-1, 768)
        c = np.fromfile(m / "geocells_coords.f32.bin", dtype=np.float32).reshape(-1, 2)
        self.lat, self.lng = c[:, 0].astype(np.float64), c[:, 1].astype(np.float64)
        self.xyz = to_xyz(self.lat, self.lng)

    def probs(self, q: np.ndarray) -> np.ndarray:
        s = q.astype(np.float32) @ self.head.T * 100.0
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        return p / p.sum(1, keepdims=True)

    def answer(self, p: np.ndarray) -> tuple[float, float]:
        """Same as scoreGeocellEmbedding in src/engine/scoring.ts."""
        t = int(p.argmax())
        near = (hav(self.lat[t], self.lng[t], self.lat, self.lng) <= 300) & (p >= 1e-4)
        return from_xyz((p[near, None] * self.xyz[near]).sum(0))

    def nearest_cell(self, lat, lng) -> np.ndarray:
        return (to_xyz(lat, lng) @ self.xyz.T).argmax(1)


def knn_answer(q, p, ref_emb, ref_lat, ref_lng, ref_cell, k, alpha, cluster_km):
    sim = ref_emb @ q  # cosine
    score = sim * 100.0 + alpha * np.log(p[ref_cell] + 1e-9)
    top = np.argpartition(-score, k)[:k]
    w = np.exp(score[top] - score[top].max())
    la, lo = ref_lat[top], ref_lng[top]
    d = hav(la[:, None], lo[:, None], la[None], lo[None])
    density = ((d <= cluster_km) * w[None]).sum(1)
    c = int(density.argmax())
    members = d[c] <= cluster_km
    return from_xyz((w[members, None] * to_xyz(la[members], lo[members])).sum(0))


def metrics(items, preds) -> dict:
    km = np.array([hav(x["lat"], x["lng"], a, b) for x, (a, b) in zip(items, preds)])
    return {"medianKm": round(float(np.median(km)), 1),
            **{f"le{t}": round(float((km <= t).mean() * 100), 1) for t in (25, 200, 750)}}, km


def boot_median_delta(a, b, n=1000):
    rng = np.random.default_rng(0)
    d = [np.median(b[i]) - np.median(a[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return [round(float(np.percentile(d, 5)), 1), round(float(np.percentile(d, 95)), 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="+", default=[500, 2000, 100000])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "eval_runs" / "retrieval.json")
    args = ap.parse_args()

    test = load_items(ROOT / "data/eval_v4b/regional_test_v4b.json", ROOT / "data/eval_v4b")
    tune = load_items(ROOT / "data/eval_v4/regional_eval_v4.json", ROOT / "data/eval_v4")
    refs = load_items(ROOT / "data/harvest_v4/harvest_v4.json", ROOT / "data/harvest_v4")
    for f in sorted((ROOT / "data/harvest_extra").glob("*_extra.json")):
        refs += load_items(f, ROOT / "data/harvest_extra")
    print(f"test={len(test)} tune={len(tune)} refs={len(refs)}", flush=True)

    E = {n: embed(n, it) for n, it in (("test_v4b", test), ("dev_v4", tune), ("refs", refs))}
    gc = Geocells()
    ref_lat = np.array([x["lat"] for x in refs]); ref_lng = np.array([x["lng"] for x in refs])
    ref_cell = gc.nearest_cell(ref_lat, ref_lng)
    ref_emb = E["refs"].astype(np.float32)
    ref_pack = np.array([x["packId"] for x in refs])

    def run(items, emb, sel, k, alpha, ckm):
        P = gc.probs(emb)
        out = []
        for x, q, p in zip(items, emb.astype(np.float32), P):
            # safety: never let a reference within 1 km of the query count
            ok = sel & (hav(x["lat"], x["lng"], ref_lat, ref_lng) > 1.0)
            idx = np.flatnonzero(ok)
            out.append(knn_answer(q, p, ref_emb[idx], ref_lat[idx], ref_lng[idx], ref_cell[idx], k, alpha, ckm))
        return out

    rng = np.random.default_rng(0)
    order = rng.permutation(len(refs))
    report = {"nRefsAvailablePerPack": {p: int((ref_pack == p).sum()) for p in sorted(set(ref_pack))}}
    P_test = gc.probs(E["test_v4b"])
    geo_pred = [gc.answer(p) for p in P_test]
    report["geocell"], geo_km = metrics(test, geo_pred)
    for budget in args.budgets:
        sel = np.zeros(len(refs), bool)
        for p in set(ref_pack):
            sel[[i for i in order if ref_pack[i] == p][:budget]] = True
        # tune on the dev split only
        best = None
        for k in (16, 32, 64):
            for alpha in (0.0, 0.5, 1.0, 2.0):
                for ckm in (25, 100, 300):
                    m, _ = metrics(tune, run(tune, E["dev_v4"], sel, k, alpha, ckm))
                    if best is None or m["medianKm"] < best[0]:
                        best = (m["medianKm"], k, alpha, ckm)
        _, k, alpha, ckm = best
        m, km = metrics(test, run(test, E["test_v4b"], sel, k, alpha, ckm))
        report[f"knn_budget{budget}"] = {**m, "refsUsed": int(sel.sum()), "params": {"k": k, "alpha": alpha, "clusterKm": ckm},
                                         "medianKmDeltaVsGeocellCI90": boot_median_delta(geo_km, km)}
        print(budget, report[f"knn_budget{budget}"], flush=True)
    print(json.dumps(report, indent=1))
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
