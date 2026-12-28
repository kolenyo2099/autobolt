"""More photos from countries in crisis, where Flickr has few: from Wikimedia Commons.

    uv run --python 3.12 --with mlx --with numpy --with pillow --with onnx --with onnxruntime --with requests \
        --with "tokenizers<1" python scripts/areas/commons.py --work ~/autobolt-areas --hours 3

Run it after the first step of teach.py, which writes photos.json, and before the areas are taught: teach.py uses what
is in the folder commons/. It can be stopped and started again. The country that lacks the most photos is always next.

It keeps to what Wikimedia allows programs without an account: one question at a time and ten a minute, two pictures at
a time, 500 pixels wide. The photos are read in memory and not kept. Left out are
  - photos that were on Flickr, because the test photos come from there
  - pictures from space, whose positions have one decimal, and maps, drawings and documents
  - photos that do not show a place outdoors, judged with the text part of the same model
  - more than 40 photos by one person from one country

teach.py leaves out those that look like a test photo or have a wrong position (more_photos()).
"""
import argparse
import collections
import concurrent.futures as cf
import gzip
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
from PIL import Image
from tokenizers import Tokenizer

import teach as T

LIST = "https://dumps.wikimedia.org/commonswiki/latest/commonswiki-latest-geo_tags.sql.gz"
API = "https://commons.wikimedia.org/w/api.php"
ASK = dict(action="query", format="json", formatversion=2, maxlag=5, prop="imageinfo", iiprop="url|mime|size|user|extmetadata", iiextmetadatafilter="Credit|Artist", iiurlwidth=500)
# photos wanted from each country, with those teach.py has; more from three that did badly for the number they had
WANT = collections.defaultdict(lambda: 1200, UA=5000, VE=3000, IR=2200)
EXAMPLE = 139283178, 139282083, 139362821  # the photo of the step-by-step example, and two others of the same clinic: never taught
SKIP = re.compile(r"flickr|ISS\d|STS\d|view of earth|\bNASA\b|satellit|sentinel|landsat|copernicus|\bmaps?\b|карта|\blogo\b|\bstamp\b|\bflag of|coat of arms|\bherb\b|aerial|vue a[ée]rienne|manuscript|painting", re.I)
OUTDOORS = [
    "a photo of a street", "a photo of buildings from outside", "a photo of a landscape", "a photo of a village",
    "a photo of a road through the countryside", "a photo of a city seen from a hill", "a photo of a church or a mosque from outside",
    "a photo of a river or a coast", "a photo of a market outdoors", "a photo of ruins outdoors", "a photo of people outdoors in a street",
]
OTHER = [
    "a close-up photo of an animal", "a close-up photo of a bird", "a close-up photo of a flower or a plant", "a photo of food on a plate",
    "a photo of an object on a plain background", "a portrait of a person", "a photo of a meeting indoors", "a photo of the inside of a building",
    "a photo of a museum exhibit", "a scanned document", "a map or a diagram", "a photo of a painting", "a satellite picture of the earth",
]


def pages(work):
    """Every page of Wikimedia Commons with a position in a country in crisis."""
    out = work / "lists" / "commons.npz"
    if not out.exists():
        row, country, keep, left = re.compile(rb"\(\d+,(\d+),'earth',1,(-?[\d.]+),(-?[\d.]+),"), T.Countries(), [], b""
        with gzip.open(T.fetch(LIST, work / "lists" / "commons_geo_tags.sql.gz")) as f:
            while block := f.read(1 << 26):
                block = left + block
                cut = block.rfind(b"),\n(") + 1 or len(block)
                left = block[cut:]
                if m := row.findall(block[:cut]):
                    page, lat, lon = np.array(m).astype("f8").T
                    cc = country(np.clip(lat, -89.9, 89.9), np.clip(lon, -179.9, 179.9))
                    one = np.all([np.abs(v * 10 - np.round(v * 10)) < 1e-6 for v in (lat, lon)], 0)
                    s = np.isin(cc, T.CRISIS) & ~one
                    keep.append((page[s].astype("i8"), lat[s], lon[s], cc[s]))
        page, lat, lon, cc = (np.concatenate(k) for k in zip(*keep))
        _, i = np.unique(page, return_index=True)
        np.savez_compressed(out, page=page[i], lat=lat[i], lon=lon[i], cc=cc[i])
    z = np.load(out)
    return z["page"], z["lat"], z["lon"], z["cc"]


def outdoors(work):
    """A function that tells which vectors show a place outdoors, by comparing them with the sentences above."""
    tok = Tokenizer.from_file(str(T.HERE.parents[1] / "public/models/tokenizer/tokenizer.json"))
    run = ort.InferenceSession(str(T.fetch(T.MODELS["small"].replace("vision", "text"), work / "text.onnx")))
    ids = np.full((len(OUTDOORS + OTHER), 77), 49407, "i8")
    mask = np.zeros_like(ids)
    for k, t in enumerate(OUTDOORS + OTHER):
        e = tok.encode(t).ids
        ids[k, : len(e)], mask[k, : len(e)] = e, 1
    t = run.run(["text_embeds"], {i.name: ids if "ids" in i.name else mask for i in run.get_inputs()})[0]
    t /= np.linalg.norm(t, axis=1, keepdims=True)

    def judge(v):
        x = np.exp(T.log_shares(100 * v @ t.T))
        return x[:, : len(OUTDOORS)].sum(1) > 0.5

    return judge


def main(work, hours):
    out = work / "commons"
    out.mkdir(exist_ok=True)
    page, lat, lon, cc = pages(work)
    where, rng = {int(p): i for i, p in enumerate(page)}, np.random.default_rng(T.SEED)
    have = collections.Counter(p["cc"] for p in json.loads((work / "photos.json").read_text()) if p["use"] == "teach")
    asked, by = set(EXAMPLE), collections.Counter()
    for f in out.glob("*.npz"):
        z = np.load(f)
        asked.update(z["asked"].tolist())
        have.update(cc[[where[p] for p in z["page"].tolist()]].tolist())
        by.update(z["by"].tolist())
    todo = {}
    for c in T.CRISIS:
        i = np.flatnonzero(cc == c)
        todo[c] = [int(p) for p in page[i[T.spread_out(lat[i], lon[i], rng, 0.05)]] if int(p) not in asked]
    see, run = outdoors(work), T.runner(T.fetch(T.MODELS["small"], work / "small.onnx"))
    web = requests.Session()
    web.headers.update({**T.AGENT, "Accept-Encoding": "gzip"})

    def get(url, **q):
        for k in range(6):
            try:
                r = web.get(url, timeout=60, **q)
                if r.ok:
                    return r
                if r.status_code not in (429, 503):
                    return None
                time.sleep(int(r.headers.get("Retry-After", 10 * (k + 1))))
            except requests.RequestException:
                time.sleep(5 * (k + 1))

    def picture(q):
        r = get(q["thumburl"].split("?")[0])
        try:
            return T.shape_up(Image.open(io.BytesIO(r.content)).convert("RGB"))
        except Exception:  # a broken or missing photo is left out
            return None

    start, total, asked_at = time.time(), 0, 0
    recent = {c: collections.deque([50] * 10, 10) for c in todo}
    while time.time() - start < hours * 3600 and any(todo.values()):
        c = min((c for c in todo if todo[c]), key=lambda c: have[c] / WANT[c])
        if have[c] >= WANT[c]:
            break
        ids, todo[c] = todo[c][:50], todo[c][50:]
        time.sleep(max(0, asked_at + 6.2 - time.time()))
        asked_at = time.time()
        answer = get(API, params={**ASK, "pageids": "|".join(map(str, ids))})
        if answer is None or "query" not in answer.json():
            T.say("  no answer for", c, answer and answer.text[:200])
            continue
        good = []
        for p in answer.json()["query"]["pages"]:
            q = (p.get("imageinfo") or [{}])[0]
            about = {k: str(m.get("value", "")) for k, m in (q.get("extmetadata") or {}).items()}
            text = " ".join([p.get("title", ""), *about.values()])
            # the photographer, because robots uploaded many of the photos
            who = f"{c} {re.sub('<[^>]*>', '', about.get('Artist', '')).strip()[:60] or q.get('user')}"
            if q.get("mime") == "image/jpeg" and q.get("thumburl") and 300 <= min(q["width"], q["height"]) >= max(q["width"], q["height"]) / 3 and not SKIP.search(text) and by[who] < 40:
                by[who] += 1
                good.append({**q, "page": p["pageid"], "by": who})
        with cf.ThreadPoolExecutor(2) as pool:
            got = [(q, g) for q, g in zip(good, pool.map(picture, good)) if g is not None]
        v = np.zeros((0, 768), "f4")
        if got:
            v = run(((np.stack([g for _, g in got]).astype("f4") / 255 - T.CLIP_MEAN) / T.CLIP_STD).transpose(0, 3, 1, 2))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
        keep = np.flatnonzero(see(v)) if got else np.zeros(0, "i8")
        i = np.array([where[got[k][0]["page"]] for k in keep], "i8")
        np.savez(out / f"{c}_{ids[0]}.npz", v=v[keep].astype("f2"), lat=lat[i], lon=lon[i], page=page[i], by=np.array([got[k][0]["by"] for k in keep], "U200"), asked=np.array(ids))
        have[c] += len(keep)
        total += len(keep)
        recent[c].append(len(keep))
        if sum(recent[c]) < 25:  # fewer than 1 in 20 of the last 500 pages: not worth the time
            todo[c] = []
        if len(list(out.glob("*.npz"))) % 10 == 0:
            T.say(f"{total:,} photos, last {c} with {have[c]:,}; {sum(1 for q in todo if have[q] < WANT[q] and todo[q])} countries still lack some")
    T.say("done:", dict(have.most_common()) if total else "nothing new")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", type=Path, required=True, help="the work folder of teach.py")
    a.add_argument("--hours", type=float, default=3)
    o = a.parse_args()
    main(o.work.expanduser(), o.hours)
