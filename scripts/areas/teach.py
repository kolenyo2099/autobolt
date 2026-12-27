"""Teaches AutoBolt where photos were taken, from openly licensed photos with known places.

    caffeinate -ims uv run --python 3.12 --with mlx --with numpy --with pillow --with onnx --with requests \
        python scripts/areas/teach.py --work ~/autobolt-areas

On an Apple chip; caffeinate keeps the Mac awake meanwhile. Downloads about 12 GB of lists, street photos and models to
the work folder and reads about 22 GB of other photos. Two to three hours is an estimate, not a measurement.

What it does, going on where it stopped when it is started again:
  1. chooses the photos: every country, and no photographer or drive in both the teaching and the test photos
  2. turns the test photos and a first part of the others into vectors, with the same compressed image models a
     browser would use, and compares the models
  3. goes on with the best of the small models: more photos, more settings, and a test on photos kept apart

Everything is written to the work folder and nothing is uploaded. Photos from the web are read in memory and not kept.
Next: pack.py, then calibrate.mjs. Sources:
  ordinary photos  MP-16, a geotagged part of YFCC100M (Flickr, Creative Commons), files from the Multimedia Commons
  street photos    OpenStreetView-5M (Mapillary, CC BY-SA 4.0), its test part
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from geo_utils import MACRO_REGIONS  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
SEED = 11
KM = 6371.0
# wars, occupations and collapsing states of recent years, where the tool has to work and photos with places are rare
CRISIS = "UA SY PS YE IQ IR LY SD SS ET CD MM AF HT VE LB SO ML NG IL BD BF CF TD ER".split()

HF = "https://huggingface.co"
GH = "https://github.com/TIBHannover/GeoEstimation/releases/download/v1.0"
S3 = "https://multimedia-commons.s3.us-west-2.amazonaws.com/data/images"
OSV = f"{HF}/datasets/osv5m/osv5m/resolve/main"
REASON = f"{HF}/datasets/globe-project/MP16-Reason/resolve/main"
SIG = f"{HF}/onnx-community/siglip2-{{}}-ONNX/resolve/{{}}/onnx/vision_model_q4.onnx"
MODELS = {  # address and picture size
    "base256": (SIG.format("base-patch16-256", "d1114256522a37ffa257a0a58017348ab0058db2"), 256),
    "base384": (SIG.format("base-patch16-384", "99f5d40afb5331b81eecee4bb02c360fbb9cdf8a"), 384),
    "base512": (SIG.format("base-patch16-512", "323fe16b35d8ced8182f8d9ff5e5ec935dd79bd7"), 512),
    "so400m": (SIG.format("so400m-patch16-256", "7881d8f282cbd7cdeac1aca6bed493a36d58e713"), 256),
    "clip": (f"{HF}/kolenyo/autobolt-models/resolve/5db26d38877b1db399c73efcf2deb8158ae2700a/vision_q4.onnx", 336),
}
SMALL = ("base256", "base384", "base512")  # 64 to 66 MB each; the others are 278 and 167 MB
CHUNK = 2048
AGENT = {"User-Agent": "autobolt-areas/1.0"}
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


# ---------------------------------------------------------------- photos

def fetch(url, path, tries=6):
    """Downloads a file, going on where an earlier try stopped."""
    if path.exists():
        return path
    part = path.with_suffix(path.suffix + ".part")
    for k in range(tries):
        try:
            have = part.stat().st_size if part.exists() else 0
            with requests.get(url, headers={**AGENT, **({"Range": f"bytes={have}-"} if have else {})}, stream=True, timeout=60) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                with open(part, "ab" if r.status_code == 206 else "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            break
        except requests.RequestException as e:
            say("  waiting to try again:", path.name, type(e).__name__)
            time.sleep(5 * (k + 1))
    else:
        raise SystemExit(f"could not download {url}")
    part.rename(path)
    say("  got", path.name, f"{path.stat().st_size / 1e6:.0f} MB")
    return path


def flickr_file(url):
    """Name of a photo in the Multimedia Commons: the MD5 of its address, each byte written without a leading zero."""
    h = hashlib.md5(url.encode()).digest()
    k = "".join("%x" % b for b in h)
    return f"{S3}/{k[:3]}/{k[3:6]}/{k}.jpg"


def share(text):
    """A fixed number from 0 to 1 for a photographer or a drive."""
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) / 2**32


class Countries:
    def __init__(self):
        self.map = np.asarray(Image.open(HERE / "countries.png"))
        self.codes = np.array([""] + json.loads((HERE / "countries.json").read_text())["codes"])

    def __call__(self, lat, lon):
        h, w = self.map.shape
        r = np.clip(((90 - np.asarray(lat)) * h / 180).astype(int), 0, h - 1)
        c = ((np.asarray(lon) + 180) * w / 360).astype(int) % w
        return self.codes[self.map[r, c]]


def spread_out(lat, lon, rng, step=0.1):
    """An order in which places take turns, so that famous spots do not crowd out the rest: half that, half chance."""
    n = len(lat)
    order = rng.permutation(n)
    cell = np.floor(np.asarray(lat)[order] / step).astype("i8") * 100000 + np.floor(np.asarray(lon)[order] / step).astype("i8")
    seen, turn = collections.Counter(), np.empty(n)
    for i, c in enumerate(cell):
        turn[i] = seen[c]
        seen[c] += 1
    key = np.where(rng.random(n) < 0.5, turn / max(1, turn.max()), rng.random(n))
    return order[np.argsort(key, kind="stable")]


def choose(work, limit):
    """The list of photos: tests first, then the teaching photos in an order that is balanced at every length."""
    out = work / "photos.json"
    if out.exists():
        return json.loads(out.read_text())
    lists = work / "lists"
    lists.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    country = Countries()
    region_of = {c: k for k, v in MACRO_REGIONS.items() for c in v["countries"]}

    # street photos
    fetch(f"{OSV}/test.csv", lists / "osv_test.csv")
    where = {}
    for z in range(5):
        fetch(f"{OSV}/images/test/{z:02d}.zip", lists / f"osv_{z:02d}.zip")
        for name in zipfile.ZipFile(lists / f"osv_{z:02d}.zip").namelist():
            if name.endswith(".jpg"):
                where[Path(name).stem] = (z, name)
    street = [r for r in csv.DictReader(open(lists / "osv_test.csv", encoding="utf-8", errors="replace")) if r["id"] in where]
    lat, lon = (np.array([float(r[k]) for r in street]) for k in ("latitude", "longitude"))
    cc = country(lat, lon)
    photos = []

    def add(kind, use, i):
        r = street[i]
        z, name = where[r["id"]]
        photos.append({"kind": kind, "use": use, "id": r["id"], "lat": round(lat[i], 5), "lon": round(lon[i], 5), "cc": str(cc[i]), "zip": f"osv_{z:02d}.zip", "file": name})

    order, drives, n = rng.permutation(len(street)), set(), collections.Counter()
    test = []
    for i in order:  # 250 for each of eight world regions and 40 for each country in crisis, one per drive
        reg, seq = region_of.get(cc[i]), street[i]["sequence"]
        if seq in drives or not reg:
            continue
        if cc[i] in CRISIS and n[cc[i]] < 40:
            n[cc[i]] += 1
            kind = "street, crisis"
        elif n[reg] < 250 and where[street[i]["id"]][0] == 4:
            n[reg] += 1
            kind = "street"
        else:
            continue
        drives.add(seq)
        test.append(i)
        add(kind, "test", i)
    t = np.radians(np.stack([lat[test], lon[test]], 1))
    near = np.zeros(len(street), bool)
    for k in range(0, len(street), 4000):
        a, o = np.radians(lat[k : k + 4000, None]), np.radians(lon[k : k + 4000, None])
        d = 2 * KM * np.arcsin(np.sqrt(np.sin((a - t[:, 0]) / 2) ** 2 + np.cos(a) * np.cos(t[:, 0]) * np.sin((o - t[:, 1]) / 2) ** 2))
        near[k : k + 4000] = d.min(1) < 1
    learn = []
    for c in sorted(set(cc)):
        ids = [i for i in np.flatnonzero(cc == c) if not near[i] and street[i]["sequence"] not in drives]
        if c and ids:
            ids = np.array(ids)[spread_out(lat[ids], lon[ids], rng)]
            most = int(300 + 4 * len(ids) ** 0.5)
            learn += [(k / most**0.5, i) for k, i in enumerate(ids[:most])]
    streets_learn = [i for _, i in sorted(learn)]
    say(len(test), "street photos to test,", len(streets_learn), "to teach")

    # ordinary photos
    fetch(f"{REASON}/metadata/mp16-reason-test.csv", lists / "reason_test.csv")
    fetch(f"{REASON}/eval_images.zip", lists / "reason_images.zip")
    fetch(f"{GH}/mp16_places365.csv", lists / "mp16_places365.csv")
    fetch(f"{GH}/mp16_urls.csv", lists / "mp16_urls.csv")
    files = {Path(f).name: f for f in zipfile.ZipFile(lists / "reason_images.zip").namelist()}
    kept, n = set(), collections.Counter()
    rows = list(csv.DictReader(open(lists / "reason_test.csv", encoding="utf-8", errors="replace")))
    kept.update(r["AUTHOR"] for r in rows)
    seen = set()
    for i in rng.permutation(len(rows)):  # up to 150 per region, outdoor, one per photographer
        r = rows[i]
        a, o = float(r["LAT"]), float(r["LON"])
        c = str(country([a], [o])[0])
        reg = region_of.get(c)
        if r["IMG_ID"] in files and reg and float(r["Prob_indoor"] or 1) < 0.5 and r["AUTHOR"] not in seen and n[reg] < 150:
            seen.add(r["AUTHOR"])
            n[reg] += 1
            photos.append({"kind": "ordinary", "use": "test", "id": r["IMG_ID"], "lat": round(a, 5), "lon": round(o, 5), "cc": c, "zip": "reason_images.zip", "file": files[r["IMG_ID"]]})

    say("reading the list of 4.7 million ordinary photos")
    ids, who, la, lo, inside = [], [], [], [], []
    with open(lists / "mp16_places365.csv") as f:
        next(f)
        for line in f:
            a = line.split(",", 8)
            ids.append(a[0]), who.append(a[1]), la.append(a[2]), lo.append(a[3]), inside.append(a[7])
    la, lo, inside = (np.array(v, "f8") for v in (la, lo, inside))
    names, person = np.unique(np.array(who), return_inverse=True)
    codes, cc = np.unique(country(la, lo), return_inverse=True)
    crisis = np.isin(codes, CRISIS)[cc]
    lot = np.array([share(k) for k in names])
    before = np.isin(names, list(kept))  # photographers of the published test set
    often = np.zeros(len(names), bool)
    often[person[crisis]] = True  # photographers with photos from a country in crisis: more of them are kept for the test
    tested = (lot < 0.06) | (often & (lot < 0.25)) | before
    checked = ~tested & (lot > 0.94)  # for choosing the settings; never reported
    chosen = []

    def pick(sel, most, per_person, use, kind):
        n, count = collections.Counter(), 0
        for i in sel[spread_out(la[sel], lo[sel], rng)] if len(sel) else ():
            if count >= most:
                return
            if n[person[i]] < per_person:
                n[person[i]] += 1
                chosen.append((use, kind, i, count / most**0.5))
                count += 1

    by_country = np.split(np.argsort(cc, kind="stable"), np.cumsum(np.bincount(cc, minlength=len(codes)))[:-1])
    for code, rows_c in zip(codes, by_country):
        if not code:
            continue
        who_c, out_c = person[rows_c], inside[rows_c] < 0.5
        in_c, t, k = inside[rows_c] > 0.9, tested[who_c], checked[who_c]
        if code in CRISIS:
            pick(rows_c[out_c & t & ~before[who_c]], 40, 1, "test", "ordinary, crisis")
        pick(rows_c[in_c & t], 6, 1, "test", "indoor")
        pick(rows_c[out_c & k], 25, 1, "check", "ordinary")
        free = rows_c[out_c & ~t & ~k]
        pick(free, int(1000 + 9 * len(free) ** 0.5), 40, "teach", "ordinary")
        pick(rows_c[in_c & ~t & ~k], 60, 1, "teach", "indoor")

    want, link = {i for _, _, i, _ in chosen}, {}
    with open(lists / "mp16_urls.csv") as f:
        need = {ids[i] for i in want}
        for line in f:
            k, _, url = line.rstrip("\n").partition(",")
            if k in need:
                link[k] = url
    flick = {}
    for use, kind, i, turn in chosen:
        if ids[i] in link:
            flick.setdefault((use, kind), []).append((turn, {"kind": kind, "use": use, "id": ids[i], "lat": round(la[i], 5), "lon": round(lo[i], 5), "cc": str(codes[cc[i]]), "url": link[ids[i]]}))
    for (use, _), v in flick.items():
        if use != "teach":
            photos += [p for _, p in v]

    # Teaching photos: every block of 1,000 holds about three ordinary photos for each street photo. Within a kind all
    # countries take turns, so that a shorter run still sees all of them.
    k = len(photos)
    for i in streets_learn:
        add("street", "teach", i)
    turns = {q: [p for _, p in sorted(flick.get(("teach", q), []), key=lambda e: e[0])] for q in ("ordinary", "indoor")}
    pools = [turns["ordinary"], photos[k:], turns["indoor"]]
    del photos[k:]
    at, rate = [0, 0, 0], [750, 220, 30]
    while any(at[j] < len(pools[j]) for j in range(3)) and len(photos) < limit:
        block = []
        for j in range(3):
            block += pools[j][at[j] : at[j] + rate[j]]
            at[j] += rate[j]
        photos += [block[j] for j in rng.permutation(len(block))]
    out.write_text(json.dumps(photos))
    say(len(photos), "photos:", dict(collections.Counter((p["use"], p["kind"]) for p in photos)))
    return photos


# ---------------------------------------------------------------- read

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], "f4")
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], "f4")


def shape_up(img, size):
    """The same preparation as in the browser (src/engine/preprocess.ts)."""
    if size == 336:
        w, h = img.size
        k = size / min(w, h)
        img = img.resize((max(size, int(w * k)), max(size, int(h * k))), Image.BICUBIC)
        w, h = img.size
        x, y = (w - size) // 2, (h - size) // 2
        return np.asarray(img.crop((x, y, x + size, y + size)))
    return np.asarray(img.resize((size, size), Image.BILINEAR))


def runner(path):
    """The Apple graphics chip where there is one, otherwise the processor."""
    try:
        import mlx.core as mx

        if mx.default_device() == mx.Device(mx.gpu):
            from onnx_mlx import Model

            m = Model(str(path))
            return lambda x: m(x)
    except ImportError:
        pass
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = next(o.name for o in s.get_outputs() if o.name in ("image_embeds", "pooler_output"))
    return lambda x: np.concatenate([s.run([name], {s.get_inputs()[0].name: x[i : i + 1]})[0].reshape(1, -1) for i in range(len(x))])


def read(work, photos, models, minutes=0, chunk=CHUNK, batch=64):
    (work / "models").mkdir(exist_ok=True)
    (work / "vectors").mkdir(exist_ok=True)
    run = {m: runner(fetch(MODELS[m][0], work / "models" / f"{m}.onnx")) for m in models}
    zips = {}
    tls = requests.Session()
    tls.headers.update(AGENT)
    tls.mount("https://", requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=64, max_retries=2))
    lock, sizes, load = threading.Lock(), sorted({MODELS[m][1] for m in models}), [0]

    def one(p):
        try:
            if "zip" in p:
                with lock:
                    if p["zip"] not in zips:
                        zips[p["zip"]] = zipfile.ZipFile(work / "lists" / p["zip"])
                    raw = zips[p["zip"]].read(p["file"])
            else:
                r = tls.get(flickr_file(p["url"]), timeout=30)
                if r.status_code != 200:
                    return None
                raw = r.content
                load[0] += len(raw)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if min(img.size) < 100:
                return None
            return [shape_up(img, s) for s in sizes]
        except Exception:  # a broken or missing photo is left out
            return None

    t0, done = time.time(), 0
    with cf.ThreadPoolExecutor(48) as pool:
        ahead = None
        starts = [k for k in range(0, len(photos), chunk) if not all((work / "vectors" / f"{m}_{k:07d}.npz").exists() for m in models)]
        for j, k in enumerate(starts):
            if minutes and (time.time() - t0) / 60 > minutes and photos[k]["use"] == "teach":
                say("the time for reading is used up")
                break
            jobs = ahead or [pool.submit(one, p) for p in photos[k : k + chunk]]
            ahead = [pool.submit(one, p) for p in photos[starts[j + 1] : starts[j + 1] + chunk]] if j + 1 < len(starts) else None
            got = [f.result() for f in jobs]
            ok = np.array([i for i, g in enumerate(got) if g is not None], "i4")
            for m in models:
                size = MODELS[m][1]
                pix = np.stack([got[i][sizes.index(size)] for i in ok])
                out = []
                for b in range(0, len(pix), batch):
                    x = pix[b : b + batch].astype("f4") / 255
                    x = (x - CLIP_MEAN) / CLIP_STD if size == 336 else (x - 0.5) / 0.5
                    v = run[m](x.transpose(0, 3, 1, 2))
                    out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
                tmp = work / "vectors" / f"{m}_{k:07d}.tmp.npz"
                np.savez(tmp, v=np.concatenate(out).astype("f2"), i=ok + k)
                tmp.rename(work / "vectors" / f"{m}_{k:07d}.npz")
            done += len(jobs)
            if j < 3 or j % 5 == 4:
                say(f"read {k + len(jobs):,} of {len(photos):,}; {len(jobs) - len(ok)} missing in this block; {done / (time.time() - t0):.0f} photos a second, {load[0] / 1e9:.1f} GB from the web")


def vectors(work, model, count):
    v, i = [], []
    for f in sorted((work / "vectors").glob(f"{model}_*[0-9].npz")):
        z = np.load(f)
        v.append(z["v"]), i.append(z["i"])
    v, i = np.concatenate(v), np.concatenate(i)
    keep = i < count
    return v[keep], i[keep]


# ---------------------------------------------------------------- teach

def xyz(lat, lon):
    a, o = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)], -1).astype("f4")


def cells(p, most, km):
    """Splits the known places at the median of their longest side until a piece is small or holds few photos."""
    lab, k, todo = np.zeros(len(p), "i4"), 0, [np.arange(len(p))]
    while todo:
        i = todo.pop()
        lo, hi = p[i].min(0), p[i].max(0)
        ax = int((hi - lo).argmax())
        left = p[i, ax] <= np.median(p[i, ax])
        if (len(i) <= most and np.linalg.norm(hi - lo) * KM < 1500) or np.linalg.norm(hi - lo) * KM < km or left.all() or not left.any():
            lab[i] = k
            k += 1
        else:
            todo += [i[left], i[~left]]
    mid = np.stack([np.bincount(lab, p[:, a], minlength=k) for a in range(3)], 1)
    mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    d = KM * np.arccos(np.clip((p * mid[lab]).sum(1), -1, 1))
    return mid.astype("f4"), np.sqrt(np.bincount(lab, d**2, minlength=k) / np.bincount(lab, minlength=k)).astype("f4"), lab


def report(logp, mid, wide, truth, cc, cell_cc, floor=0.02):
    """Distances of the first place, countries, and how well the spread describes the true places."""
    p = np.exp(logp - logp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    between = KM * np.arccos(np.clip(mid @ mid.T, -1, 1))
    d_true = KM * np.arccos(np.clip(truth @ mid.T, -1, 1))
    first, best5, right = [], [], []
    for i in range(len(p)):
        left, near = p[i].copy(), []
        for _ in range(5):
            top = np.argsort(-left)[:60]
            mass = (left[None] * (between[top] <= 150)).sum(1)
            c = top[mass.argmax()]
            w = left * (between[c] <= 150)
            if w.sum() <= 0:
                break
            m = (w[:, None] * mid).sum(0)
            m /= np.linalg.norm(m)
            near.append(KM * np.arccos(np.clip(m @ truth[i], -1, 1)))
            left[between[c] <= 150] = 0
        first.append(near[0]), best5.append(min(near))
        s = collections.defaultdict(float)
        for c in np.argsort(-p[i])[:400]:
            s[cell_cc[c]] += p[i, c]
        right.append(max(s, key=s.get) == cc[i])
    f, b = np.array(first), np.array(best5)
    score = -np.log((1 - floor) * (p * np.exp(-(d_true**2) / 2 / wide**2) / (2 * np.pi * wide**2)).sum(1) + floor / 1.47e8)
    return {"n": len(f), "country": float(np.mean(right)), "median": float(np.median(f)), "25": float(np.mean(f < 25)), "200": float(np.mean(f < 200)), "750": float(np.mean(f < 750)), "five": float(np.mean(b < 200)), "score": float(score.mean())}


WIDTH = (float(np.log(35.0)), float(np.log(600.0)))  # a cell reaches this many km, as logarithms


def show(name, r):
    say(f"  {name:22} {r['n']:5} photos | country {r['country']:.1%} | first place: median {r['median']:5.0f} km, within 25 km {r['25']:.1%}, 200 km {r['200']:.1%}, 750 km {r['750']:.1%} | one of five within 200 km {r['five']:.1%} | surprise {r['score']:.3f}")


def train(x, place, xc, truth_c, mid, wide, weight, hidden, drop, decay, epochs, tag, lr=1e-3, out=512):
    """Vector -> two layers -> weight on every cell. Taught to give the true place as much weight as possible."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    mx.random.seed(SEED)
    n, dim, k = *x.shape, len(mid)
    X, P, M, W = mx.array(x), mx.array(place), mx.array(mid), mx.array(weight)
    mean, std = mx.mean(X, 0), mx.maximum(mx.std(X, 0), 1e-4)
    start = np.random.default_rng(SEED).standard_normal((k, out)).astype("f4")

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b, self.d = nn.Linear(dim, hidden), nn.Linear(hidden, out), nn.Dropout(drop)
            self.head = mx.array(start / np.linalg.norm(start, axis=1, keepdims=True))
            self.bias, self.scale, self.h = mx.zeros((k,)), mx.full((k,), 12.0), mx.log(mx.array(np.hypot(wide, 40.0).astype("f4")))

        def __call__(self, v):
            y = self.b(self.d(nn.gelu(self.a(self.d((v - mean) / std)))))
            y = y / mx.maximum(mx.linalg.norm(y, axis=-1, keepdims=True), 1e-6)
            return (y @ self.head.T) * self.scale + self.bias

    def loss(net, v, q, w):
        near = KM**2 * (1 - mx.clip(q @ M.T, -1, 1))  # half the squared distance, close enough where it matters
        h = mx.clip(net.h, *WIDTH)
        s = mx.logsumexp(nn.log_softmax(net(v), axis=-1) - near / mx.exp(2 * h) - 2 * h - float(np.log(2 * np.pi)), axis=-1)
        s = mx.logaddexp(s + float(np.log(0.98)), mx.array(float(np.log(0.02 / 1.47e8))))
        return -(w * s).sum() / w.sum()

    net, batch = Net(), min(2048, max(32, n // 8))
    steps = max(20, epochs * n // batch)
    warm = steps // 20 + 1
    opt = optim.AdamW(learning_rate=optim.join_schedules([optim.linear_schedule(lr / 20, lr, warm), optim.cosine_decay(lr, steps, lr / 100)], [warm]), weight_decay=decay)
    step = nn.value_and_grad(net, loss)
    rng, best = np.random.default_rng(SEED), (1e9, None, 0)
    Xc, Pc, ones = mx.array(xc), mx.array(truth_c), mx.ones((len(xc),))
    every = max(1, steps // 24)
    for t in range(1, steps + 1):
        i = mx.array(rng.integers(0, n, batch))
        net.train()
        cost, g = step(net, X[i] + mx.random.normal((batch, dim)) * std * 0.15, P[i], W[i])
        opt.update(net, g)
        mx.eval(net.parameters(), opt.state, cost)
        if t % every == 0 or t == steps:
            net.eval()
            c = float(loss(net, Xc, Pc, ones))
            if c < best[0]:
                best = (c, {q: np.array(z) for q, z in dict(w1=net.a.weight, b1=net.a.bias, w2=net.b.weight, b2=net.b.bias, head=net.head, bias=net.bias, scale=net.scale, h=net.h).items()}, t)
    say(f"  {tag}: check photos {best[0]:.3f} after {best[2]} of {steps} steps")
    return best[0], {**best[1], "mean": np.array(mean), "std": np.array(std)}


def weights(p, v):
    """The same sums as in src/engine/locate.ts, before they are turned into shares."""
    y = ((v.astype("f4") - p["mean"]) / p["std"]) @ p["w1"].T + p["b1"]
    t = 1 / (1 + 0.3275911 * np.abs(y / 2**0.5))
    e = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-(y**2) / 2)
    y = 0.5 * y * (1 + np.where(y < 0, -e, e))
    y = y @ p["w2"].T + p["b2"]
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    return (y @ p["head"].T) * p["scale"] + p["bias"]


def today(v, truth, cc, kind):
    """The areas AutoBolt used until December 2026, on the same photos."""
    m = HERE.parent.parent / "public/models"
    if not (m / "geocells_head.f16.bin").exists():
        return {}
    head = np.fromfile(m / "geocells_head.f16.bin", "f2").astype("f4").reshape(5000, -1)
    ll = np.fromfile(m / "geocells_coords.f32.bin", "f4").reshape(-1, 2)
    codes, mid, r = Countries()(ll[:, 0], ll[:, 1]), xyz(ll[:, 0], ll[:, 1]), {}
    say(" the areas used until now:")
    for k in sorted(set(kind)):
        s = kind == k
        r[k] = report(100 * v[s].astype("f4") @ head.T, mid, np.full(5000, 70.0), truth[s], cc[s], codes)
        show(k, r[k])
    return r


def teach(work, photos, models, tries, out):
    out = work / "results" / out
    out.mkdir(exist_ok=True, parents=True)
    pos = xyz(np.array([p["lat"] for p in photos]), np.array([p["lon"] for p in photos]))
    use, kind, cc = (np.array([p[k] for p in photos]) for k in ("use", "kind", "cc"))
    summary = {}
    for m in models:
        v, i = vectors(work, m, len(photos))
        learn, check, test = (np.flatnonzero(use[i] == u) for u in ("teach", "check", "test"))
        tk, truth, tc = kind[i[test]], pos[i[test]], cc[i[test]]
        summary[m] = {"teaching": len(learn), "check photos": len(check)}
        say(m, f"{len(learn):,} photos to teach, {len(check):,} to check, {len(test):,} to test; {v.shape[1]} numbers each")
        if m == "clip":
            summary["until now"] = today(v[test], truth, tc, tk)
        x, place, seen = v[learn].astype("f4"), pos[i[learn]], collections.Counter(cc[i[learn]])
        w = np.array([seen[c] ** -0.25 for c in cc[i[learn]]], "f4")
        best = None
        for hidden, drop, decay, epochs, most in tries:
            mid, wide, lab = cells(place, most, 45)
            tag = f"{len(mid)} cells of up to {most} photos, {hidden} wide, drop {drop}, decay {decay}"
            c, p = train(x, place, v[check].astype("f4"), pos[i[check]], mid, wide, w / w.mean(), hidden, drop, decay, epochs, tag)
            if best is None or c < best[0]:
                best = (c, p, mid, lab, tag)
        c, p, mid, lab, tag = best
        votes = [collections.Counter() for _ in range(len(mid))]
        for a, k in zip(lab, cc[i[learn]]):
            votes[a][str(k)] += 1
        cell_cc = np.array([q.most_common(1)[0][0] for q in votes])
        p["h"] = np.exp(np.clip(p["h"], *WIDTH))
        logit = weights(p, v[test])
        say(" best:", tag)
        summary[m] |= {"best": tag, "check": c}
        for k in sorted(set(tk)):
            s = tk == k
            summary[m][k] = report(logit[s], mid, p["h"], truth[s], tc[s], cell_cc)
            show(k, summary[m][k])
        np.savez_compressed(out / f"{m}.npz", mid=mid, votes=json.dumps([dict(q) for q in votes]), **{k: q.astype("f2" if q.ndim == 2 else "f4") for k, q in p.items()})
        if out.name == "final":
            np.savez_compressed(out / f"{m}_test.npz", v=v[test].astype("f2"), i=i[test])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def pack(work, photos, m, piece=80_000):
    """The vectors as whole bytes, to try other settings elsewhere without reading the photos again."""
    v, i = vectors(work, m, len(photos))
    step = np.abs(v).max(0).astype("f4") / 127
    for k in range(0, len(v), piece):
        np.savez(work / "results" / f"vectors_{m}_{k // piece}.npz", v=np.round(v[k : k + piece] / step).astype("i1"), i=i[k : k + piece], step=step)
    keep = [[p["lat"], p["lon"], p["cc"], p["kind"], p["use"], *([p["id"]] if p["use"] == "test" else [])] for p in photos]
    (work / "results" / "photos.json").write_text(json.dumps(keep, separators=(",", ":")))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", type=Path, required=True, help="folder for everything this script writes")
    a.add_argument("--first", type=int, default=24_000, help="teaching photos for the comparison of the models")
    a.add_argument("--limit", type=int, default=180_000, help="photos in all")
    a.add_argument("--minutes", type=float, default=90, help="longest time for reading after the comparison")
    a.add_argument("--models", default=",".join(MODELS))
    a.add_argument("--quick", action="store_true", help="a few hundred photos, only to see that everything works")
    o = a.parse_args()
    work, models = o.work.expanduser(), o.models.split(",")
    work.mkdir(parents=True, exist_ok=True)
    photos = choose(work, o.limit)
    if o.quick:
        n, few = collections.Counter(), []
        for q in photos:
            n[q["use"], q["kind"]] += 1
            if n[q["use"], q["kind"]] <= (70 if q["use"] == "teach" else 10):
                few.append(q)
        read(work, few, models, chunk=64, batch=16)
        teach(work, few, models, [(32, 0.3, 0.02, 4, 25)], "first")
        pack(work, few, models[0])
        sys.exit()
    # 1. every model on the same test photos and the same first part of the teaching photos
    first = sum(q["use"] != "teach" for q in photos) + o.first
    first = min(len(photos), -(-first // CHUNK) * CHUNK)
    read(work, photos[:first], models)
    seen = teach(work, photos[:first], models, [(1024, 0.3, 0.05, 30, 15), (1024, 0.5, 0.1, 30, 30)], "first")
    # 2. the best small one goes on; a sharper picture takes longer to read, so it has to be clearly better
    least = min(seen[q]["check"] for q in models if q in SMALL)
    m = next(q for q in SMALL if q in models and seen[q]["check"] <= least + 0.05)
    say("going on with", m)
    read(work, photos, [m], o.minutes)
    tries = [(h, d, w, 20, c) for c in (25, 60) for h, d, w in ((1024, 0.2, 0.02), (1024, 0.4, 0.1), (2048, 0.3, 0.05), (2048, 0.5, 0.1))]
    teach(work, photos, [m], tries, "final")
    pack(work, photos, m)
    say("done:", work / "results")
