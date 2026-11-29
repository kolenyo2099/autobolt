"""Generate 8 dense sub-national GeoNames gazetteer packs encoded with StreetCLIP Text Q4.

Outputs:
  public/models/packs/<pack_id>_gazetteer.json
  public/models/packs/<pack_id>_gazetteer.f16.bin
  public/models/packs/manifest.json

Usage:
  uv run --python 3.12 --with onnxruntime --with numpy --with tokenizers scripts/prepare_regional_gazetteers.py
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "public" / "models"
PACKS_DIR = MODELS_DIR / "packs"
CACHE_DIR = Path("/tmp/geonames-cache")

MAX_SEQ_LEN = 77
BOS_ID = 49406
EOS_ID = 49407

MACRO_REGIONS = {
    "east-asia": {
        "title": "East Asia",
        "countries": ["JP", "KR", "TW", "HK", "MO", "CN", "MN"],
    },
    "north-america": {
        "title": "North America",
        "countries": ["US", "CA", "GL", "BM"],
    },
    "west-central-eu": {
        "title": "Western & Central Europe",
        "countries": [
            "FR", "DE", "GB", "IE", "ES", "PT", "IT", "CH", "AT", "NL", "BE", "LU",
            "DK", "NO", "SE", "FI", "IS", "AD", "MC", "LI", "SM", "VA", "MT", "GI", "FO", "AX",
        ],
    },
    "east-eu-cis": {
        "title": "Eastern Europe, Balkans & CIS",
        "countries": [
            "PL", "CZ", "SK", "HU", "RO", "BG", "GR", "HR", "SI", "RS", "BA", "ME",
            "MK", "AL", "XK", "EE", "LV", "LT", "UA", "BY", "MD", "RU", "GE", "AM",
            "AZ", "KZ", "KG", "UZ", "TM", "TJ", "CY",
        ],
    },
    "latam": {
        "title": "Latin America & Caribbean",
        "countries": [
            "MX", "GT", "BZ", "HN", "SV", "NI", "CR", "PA", "CU", "JM", "HT", "DO",
            "PR", "TT", "BB", "BS", "BR", "AR", "CL", "CO", "PE", "EC", "BO", "UY",
            "PY", "VE", "GY", "SR", "GF",
        ],
    },
    "sea-oceania": {
        "title": "SE Asia & Oceania",
        "countries": [
            "TH", "VN", "ID", "MY", "PH", "SG", "KH", "LA", "MM", "BN", "TL", "AU",
            "NZ", "PG", "FJ", "WS", "TO", "GU", "AS", "MP", "PF", "NC",
        ],
    },
    "south-asia": {
        "title": "South Asia",
        "countries": ["IN", "LK", "BD", "NP", "BT", "PK", "MV", "AF"],
    },
    "mena-africa": {
        "title": "MENA & Africa",
        "countries": [
            "TR", "IL", "PS", "JO", "AE", "SA", "QA", "OM", "KW", "BH", "YE", "LB",
            "SY", "IQ", "IR", "MA", "TN", "DZ", "LY", "EG", "SD", "SS", "ET", "ER",
            "DJ", "SO", "KE", "UG", "TZ", "RW", "BI", "NG", "GH", "SN", "CI", "CM",
            "ML", "BF", "NE", "TD", "GM", "GN", "SL", "LR", "TG", "BJ", "GA", "CG",
            "CD", "AO", "ZM", "ZW", "MW", "MZ", "BW", "NA", "ZA", "SZ", "LS", "MG",
            "MU", "RE", "CV", "ST",
        ],
    },
}

COUNTRY_TO_PACK = {
    cc: pack_id
    for pack_id, info in MACRO_REGIONS.items()
    for cc in info["countries"]
}


def fetch_cached(url: str, filename: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / filename
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    print(f"Downloading {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "AutoBolt-Gazetteer/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def tokenize_batch(tokenizer: Tokenizer, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    batch_size = len(texts)
    input_ids = np.full((batch_size, MAX_SEQ_LEN), EOS_ID, dtype=np.int64)
    attention_mask = np.zeros((batch_size, MAX_SEQ_LEN), dtype=np.int64)
    for i, text in enumerate(texts):
        enc = tokenizer.encode(text.lower(), add_special_tokens=False)
        ids = [BOS_ID] + enc.ids[: MAX_SEQ_LEN - 2] + [EOS_ID]
        n = len(ids)
        input_ids[i, :n] = ids
        attention_mask[i, :n] = 1
    return input_ids, attention_mask


def encode_texts(sess: ort.InferenceSession, tokenizer: Tokenizer, texts: list[str], batch_size: int = 64) -> np.ndarray:
    chunks = []
    for start in range(0, len(texts), batch_size):
        sub = texts[start : start + batch_size]
        ids, mask = tokenize_batch(tokenizer, sub)
        (embeds,) = sess.run(["text_embeds"], {"input_ids": ids, "attention_mask": mask})
        norms = np.linalg.norm(embeds, axis=1, keepdims=True)
        embeds = embeds / np.maximum(norms, 1e-12)
        chunks.append(embeds.astype(np.float32))
    return np.vstack(chunks)


def main() -> None:
    PACKS_DIR.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((MODELS_DIR / "leads_catalog.json").read_text())
    country_names = {c["code"]: c["name"] for c in catalog["countries"]}
    country_coords = {c["code"]: (c["lat"], c["lng"]) for c in catalog["countries"]}
    dim = int(catalog["dim"])
    logit_scale = float(catalog["logitScale"])

    admin1_path = fetch_cached("https://download.geonames.org/export/dump/admin1CodesASCII.txt", "admin1CodesASCII.txt")
    cities_zip_path = fetch_cached("https://download.geonames.org/export/dump/cities15000.zip", "cities15000.zip")

    # Parse admin1CodesASCII.txt: code (e.g. JP.27), name, asciiname, geonameid
    admin1_names: dict[tuple[str, str], str] = {}
    for line in admin1_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split("\t")
        if len(parts) < 3 or "." not in parts[0]:
            continue
        cc, a1 = parts[0].split(".", 1)
        name = parts[2].strip() or parts[1].strip()
        if cc in COUNTRY_TO_PACK and name:
            admin1_names[(cc, a1)] = name

    # Parse cities15000.txt inside zip
    cities_by_country: dict[str, list[dict]] = defaultdict(list)
    admin1_city_coords: dict[tuple[str, str], list[tuple[float, float, int]]] = defaultdict(list)

    with zipfile.ZipFile(cities_zip_path) as zf:
        raw_txt = zf.read("cities15000.txt").decode("utf-8", errors="ignore")
    for line in raw_txt.splitlines():
        cols = line.split("\t")
        if len(cols) < 15:
            continue
        name = cols[2].strip() or cols[1].strip()
        lat = float(cols[4])
        lng = float(cols[5])
        cc = cols[8].strip()
        a1 = cols[10].strip()
        pop = int(cols[14]) if cols[14].isdigit() else 0
        if cc not in COUNTRY_TO_PACK or not name:
            continue
        admin1_city_coords[(cc, a1)].append((lat, lng, pop))
        cities_by_country[cc].append({
            "name": name,
            "admin1": admin1_names.get((cc, a1), a1),
            "countryCode": cc,
            "kind": "city",
            "lat": round(lat, 4),
            "lng": round(lng, 4),
            "pop": pop,
        })

    # Load Text Q4 encoder + tokenizer
    tokenizer = Tokenizer.from_file(str(MODELS_DIR / "tokenizer" / "tokenizer.json"))
    text_sess = ort.InferenceSession(str(MODELS_DIR / "text_q4.onnx"), providers=["CPUExecutionProvider"])

    manifest_packs = []

    for pack_id, meta in MACRO_REGIONS.items():
        pack_countries = meta["countries"]
        entries: list[dict] = []

        # 1. Include all Admin-1 divisions for pack countries (up to 450)
        a1_entries = []
        for (cc, a1), a1_name in admin1_names.items():
            if cc not in pack_countries:
                continue
            pts = admin1_city_coords.get((cc, a1), [])
            if pts:
                # Pick highest-pop city coord as representative center for Admin-1
                pts.sort(key=lambda x: x[2], reverse=True)
                lat, lng, top_pop = pts[0]
            elif cc in country_coords:
                lat, lng = country_coords[cc]
                top_pop = 0
            else:
                continue
            a1_entries.append({
                "name": a1_name,
                "admin1": a1_name,
                "countryCode": cc,
                "kind": "region",
                "lat": round(lat, 4),
                "lng": round(lng, 4),
                "_pop": top_pop,
            })
        a1_entries.sort(key=lambda x: x["_pop"], reverse=True)
        for item in a1_entries[:450]:
            item.pop("_pop", None)
            entries.append(item)

        # 2. Ensure balanced top cities per country (min 15 per country, fill up to 900 cities)
        selected_city_keys = set()
        city_entries: list[dict] = []
        for cc in pack_countries:
            c_list = sorted(cities_by_country.get(cc, []), key=lambda x: x["pop"], reverse=True)
            for item in c_list[:20]:
                key = (item["countryCode"], item["name"])
                if key not in selected_city_keys:
                    selected_city_keys.add(key)
                    city_entries.append(item)

        remaining_cities = []
        for cc in pack_countries:
            for item in cities_by_country.get(cc, []):
                key = (item["countryCode"], item["name"])
                if key not in selected_city_keys:
                    remaining_cities.append(item)
        remaining_cities.sort(key=lambda x: x["pop"], reverse=True)
        for item in remaining_cities:
            if len(city_entries) >= 950:
                break
            city_entries.append(item)

        for item in city_entries:
            item_clean = {k: v for k, v in item.items() if k != "pop"}
            entries.append(item_clean)

        # Build 2-prompt ensemble matching StreetCLIP paper
        prompts1, prompts2 = [], []
        for e in entries:
            cname = country_names.get(e["countryCode"], e["countryCode"])
            if e["kind"] == "region":
                prompts1.append(f"A Street View photo in the region of {e['name']} in {cname}.")
                prompts2.append(f"A photo taken in {e['name']}, {cname}.")
            else:
                reg = e["admin1"]
                if reg and reg != e["name"]:
                    prompts1.append(f"A Street View photo close to the town of {e['name']} in the region of {reg} in {cname}.")
                else:
                    prompts1.append(f"A Street View photo close to the town of {e['name']} in {cname}.")
                prompts2.append(f"A Street View photo from {e['name']}, {cname}.")

        e1 = encode_texts(text_sess, tokenizer, prompts1)
        e2 = encode_texts(text_sess, tokenizer, prompts2)
        embs = e1 + e2
        embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
        embs_f16 = embs.astype("<f2")

        json_path = PACKS_DIR / f"{pack_id}_gazetteer.json"
        bin_path = PACKS_DIR / f"{pack_id}_gazetteer.f16.bin"
        bin_path.write_bytes(embs_f16.tobytes())
        json_path.write_text(
            json.dumps(
                {
                    "packId": pack_id,
                    "title": meta["title"],
                    "dim": dim,
                    "logitScale": logit_scale,
                    "entries": entries,
                }
            )
        )
        total_bytes = bin_path.stat().st_size + json_path.stat().st_size
        print(
            f"  Pack {pack_id:15s}: {len(entries):4d} places "
            f"({sum(1 for e in entries if e['kind']=='region')} admin1, "
            f"{sum(1 for e in entries if e['kind']=='city')} cities) -> {total_bytes/1024/1024:.2f} MB"
        )
        manifest_packs.append(
            {
                "id": pack_id,
                "title": meta["title"],
                "count": len(entries),
                "bytes": total_bytes,
                "countries": pack_countries,
            }
        )

    (PACKS_DIR / "manifest.json").write_text(json.dumps({"packs": manifest_packs}, indent=2))
    print(f"Saved manifest.json and all {len(manifest_packs)} regional gazetteer packs to {PACKS_DIR}")


if __name__ == "__main__":
    main()
