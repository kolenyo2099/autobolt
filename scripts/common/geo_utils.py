"""Shared geographic, dataset, prompt, and metric utilities for AutoBolt v4."""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
LEADS_CATALOG_PATH = ROOT_DIR / "public" / "models" / "leads_catalog.json"

MACRO_REGIONS: dict[str, dict] = {
    "east-asia": {
        "title": "East Asia",
        "countries": {"JP", "KR", "TW", "HK", "MO", "CN", "MN"},
        "names": {
            "japan", "south korea", "north korea", "korea", "republic of korea",
            "taiwan", "hong kong", "macau", "macao", "china", "mongolia",
        },
    },
    "north-america": {
        "title": "North America",
        "countries": {"US", "CA", "GL", "BM"},
        "names": {
            "united states", "united states of america", "usa", "us",
            "canada", "greenland", "bermuda",
        },
    },
    "west-central-eu": {
        "title": "Western & Central Europe",
        "countries": {
            "FR", "DE", "GB", "IE", "ES", "PT", "IT", "CH", "AT", "NL", "BE", "LU",
            "DK", "NO", "SE", "FI", "IS", "AD", "MC", "LI", "SM", "VA", "MT", "GI", "FO", "AX",
        },
        "names": {
            "france", "germany", "united kingdom", "uk", "great britain", "ireland",
            "spain", "portugal", "italy", "switzerland", "austria", "netherlands",
            "the netherlands", "belgium", "luxembourg", "denmark", "norway", "sweden",
            "finland", "iceland", "andorra", "monaco", "liechtenstein", "san marino",
            "vatican city", "malta", "faroe islands", "gibraltar", "isle of man",
            "jersey", "guernsey", "åland islands", "aland islands",
        },
    },
    "east-eu-cis": {
        "title": "Eastern Europe, Balkans & CIS",
        "countries": {
            "PL", "CZ", "SK", "HU", "RO", "BG", "GR", "HR", "SI", "RS", "BA", "ME",
            "MK", "AL", "XK", "EE", "LV", "LT", "UA", "BY", "MD", "RU", "GE", "AM",
            "AZ", "KZ", "KG", "UZ", "TM", "TJ", "CY",
        },
        "names": {
            "poland", "czechia", "czech republic", "slovakia", "hungary", "romania",
            "bulgaria", "greece", "croatia", "slovenia", "serbia", "bosnia",
            "bosnia and herzegovina", "montenegro", "north macedonia", "macedonia",
            "albania", "kosovo", "estonia", "latvia", "lithuania", "ukraine",
            "belarus", "moldova", "russia", "russian federation", "abkhazia",
            "georgia", "armenia", "azerbaijan", "kazakhstan", "kyrgyzstan",
            "uzbekistan", "turkmenistan", "tajikistan", "cyprus",
            "northern cyprus / cyprus", "sovereign base areas of akrotiri and dhekelia",
        },
    },
    "latam": {
        "title": "Latin America & Caribbean",
        "countries": {
            "MX", "GT", "BZ", "HN", "SV", "NI", "CR", "PA", "CU", "JM", "HT", "DO",
            "PR", "TT", "BB", "BS", "DM", "GD", "KN", "LC", "VC", "AG", "CW", "AW",
            "BR", "AR", "CL", "CO", "PE", "EC", "BO", "UY", "PY", "VE", "GY", "SR", "GF",
        },
        "names": {
            "mexico", "guatemala", "belize", "honduras", "el salvador", "nicaragua",
            "costa rica", "panama", "cuba", "jamaica", "haiti", "dominican republic",
            "puerto rico", "bahamas", "the bahamas", "barbados", "dominica", "grenada",
            "saint kitts and nevis", "saint lucia", "trinidad and tobago", "anguilla",
            "british virgin islands", "turks and caicos islands", "curacao", "curaçao",
            "brazil", "argentina", "chile", "colombia", "peru", "ecuador", "bolivia",
            "uruguay", "paraguay", "venezuela", "guyana", "suriname", "french guiana",
            "falkland islands",
        },
    },
    "sea-oceania": {
        "title": "SE Asia & Oceania",
        "countries": {
            "TH", "VN", "ID", "MY", "PH", "SG", "KH", "LA", "MM", "BN", "TL",
            "AU", "NZ", "PG", "FJ", "WS", "SB", "VU", "KI", "TO", "PF", "NC", "GU",
        },
        "names": {
            "thailand", "vietnam", "viet nam", "indonesia", "malaysia", "philippines",
            "singapore", "brunei", "east timor", "timor-leste", "cambodia", "laos",
            "lao pdr", "myanmar", "australia", "new zealand", "papua new guinea",
            "fiji", "samoa", "solomon islands", "vanuatu", "kiribati", "tonga",
            "french polynesia", "new caledonia", "guam",
        },
    },
    "south-asia": {
        "title": "South Asia",
        "countries": {"IN", "LK", "BD", "NP", "BT", "PK", "MV", "AF"},
        "names": {
            "india", "sri lanka", "bangladesh", "nepal", "bhutan", "pakistan",
            "maldives", "afghanistan",
        },
    },
    "mena-africa": {
        "title": "MENA & Africa",
        "countries": {
            "TR", "IL", "PS", "JO", "AE", "SA", "QA", "OM", "KW", "BH", "YE", "LB",
            "SY", "IQ", "IR", "MA", "TN", "DZ", "LY", "EG", "SD", "SS", "ET", "ER",
            "DJ", "SO", "KE", "UG", "TZ", "RW", "BI", "NG", "GH", "SN", "CI", "CM",
            "ML", "BF", "NE", "TD", "GM", "GN", "SL", "LR", "TG", "BJ", "GA", "CG",
            "CD", "AO", "ZM", "ZW", "MW", "MZ", "BW", "NA", "ZA", "SZ", "LS", "MG",
            "MU", "RE", "CV", "ST", "GQ", "CF", "KM", "MR", "GW",
        },
        "names": {
            "turkey", "türkiye", "israel", "palestinian", "palestinian territory",
            "palestine", "jordan", "united arab emirates", "uae", "saudi arabia",
            "qatar", "bahrain", "kuwait", "oman", "yemen", "lebanon", "syria", "iraq",
            "iran", "morocco", "tunisia", "algeria", "libya", "egypt", "sudan",
            "south sudan", "south africa", "kenya", "nigeria", "niger", "ghana",
            "senegal", "the gambia", "gambia", "mali", "mauritania", "cape verde",
            "cabo verde", "guinea-bissau", "guinea", "sierra leone", "liberia",
            "burkina faso", "benin", "togo", "equatorial guinea", "gabon",
            "congo-brazzaville", "republic of the congo", "democratic republic of the congo",
            "ivory coast", "côte d'ivoire", "cote d'ivoire", "cameroon", "chad",
            "central african republic", "são tomé and príncipe", "eritrea", "djibouti",
            "somalia", "comoros", "mauritius", "botswana", "eswatini", "swaziland",
            "lesotho", "namibia", "uganda", "tanzania", "rwanda", "burundi",
            "ethiopia", "madagascar", "malawi", "mozambique", "zambia", "zimbabwe",
            "angola", "réunion", "reunion",
        },
    },
}

COUNTRY_BY_CODE: dict[str, dict] = {}
CODE_TO_PACK: dict[str, str] = {}
NAME_TO_PACK: dict[str, str] = {}

for _pid, _meta in MACRO_REGIONS.items():
    for _cc in _meta["countries"]:
        CODE_TO_PACK[_cc.upper()] = _pid
    for _nm in _meta["names"]:
        NAME_TO_PACK[_nm.lower()] = _pid

# Extra ISO2 -> full English name fallback beyond leads_catalog.json
EXTRA_ISO2_NAMES = {
    "PR": "Puerto Rico", "GL": "Greenland", "BM": "Bermuda", "AD": "Andorra",
    "MC": "Monaco", "LI": "Liechtenstein", "SM": "San Marino", "MT": "Malta",
    "FO": "Faroe Islands", "GI": "Gibraltar", "AX": "Aland Islands",
    "BA": "Bosnia and Herzegovina", "ME": "Montenegro", "MK": "North Macedonia",
    "AL": "Albania", "XK": "Kosovo", "BY": "Belarus", "MD": "Moldova",
    "AM": "Armenia", "AZ": "Azerbaijan", "TM": "Turkmenistan", "TJ": "Tajikistan",
    "CY": "Cyprus", "BZ": "Belize", "HN": "Honduras", "SV": "El Salvador",
    "NI": "Nicaragua", "CU": "Cuba", "JM": "Jamaica", "HT": "Haiti",
    "TT": "Trinidad and Tobago", "BB": "Barbados", "BS": "Bahamas", "VE": "Venezuela",
    "GY": "Guyana", "SR": "Suriname", "GF": "French Guiana", "BN": "Brunei",
    "TL": "Timor-Leste", "PG": "Papua New Guinea", "FJ": "Fiji", "WS": "Samoa",
    "TO": "Tonga", "PF": "French Polynesia", "NC": "New Caledonia", "GU": "Guam",
    "MV": "Maldives", "AF": "Afghanistan", "PS": "Palestine", "KW": "Kuwait",
    "BH": "Bahrain", "YE": "Yemen", "LB": "Lebanon", "SY": "Syria", "IQ": "Iraq",
    "IR": "Iran", "DZ": "Algeria", "LY": "Libya", "SD": "Sudan", "SS": "South Sudan",
    "ER": "Eritrea", "DJ": "Djibouti", "SO": "Somalia", "BI": "Burundi",
    "CI": "Ivory Coast", "CM": "Cameroon", "ML": "Mali", "BF": "Burkina Faso",
    "NE": "Niger", "TD": "Chad", "GM": "Gambia", "GN": "Guinea", "SL": "Sierra Leone",
    "LR": "Liberia", "TG": "Togo", "BJ": "Benin", "GA": "Gabon", "CG": "Republic of the Congo",
    "CD": "Democratic Republic of the Congo", "AO": "Angola", "ZM": "Zambia",
    "ZW": "Zimbabwe", "MW": "Malawi", "MZ": "Mozambique", "NA": "Namibia",
    "SZ": "Eswatini", "LS": "Lesotho", "MU": "Mauritius", "RE": "Reunion",
    "CV": "Cape Verde", "ST": "Sao Tome and Principe", "MR": "Mauritania",
}

if LEADS_CATALOG_PATH.exists():
    _cat = json.loads(LEADS_CATALOG_PATH.read_text())
    for _c in _cat.get("countries", []):
        COUNTRY_BY_CODE[_c["code"].upper()] = _c


def iso2_to_country_name(code: str) -> str:
    c = (code or "").strip().upper()
    if c in COUNTRY_BY_CODE:
        return COUNTRY_BY_CODE[c]["name"]
    return EXTRA_ISO2_NAMES.get(c, c)


def iso2_to_meta(code: str) -> dict:
    c = (code or "").strip().upper()
    info = COUNTRY_BY_CODE.get(c, {})
    return {
        "name": info.get("name") or EXTRA_ISO2_NAMES.get(c, c),
        "driving": info.get("driving", "unknown"),
        "scripts": info.get("scripts", []),
    }


def resolve_pack_id(country: str | None = None, country_code: str | None = None) -> str | None:
    if country_code:
        pid = CODE_TO_PACK.get(country_code.strip().upper())
        if pid:
            return pid
    if country:
        low = country.strip().lower()
        pid = NAME_TO_PACK.get(low)
        if pid:
            return pid
        for k, v in NAME_TO_PACK.items():
            if k in low or low in k:
                return v
    return None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def parse_lat_lng(text: str) -> tuple[float, float] | None:
    # Prefer lines explicitly mentioning Coordinates / GPS if present
    coord_section = text
    m_sec = re.search(r"coordinates?\s*[:\-]\s*(.+)", text, re.I)
    if m_sec:
        coord_section = m_sec.group(1)
    for snippet in (coord_section, text):
        m = re.search(
            r"(-?\d{1,2}\.\d{1,6})\s*°?\s*([NS])?\s*[,/\s]+\s*(-?\d{1,3}\.\d{1,6})\s*°?\s*([EW])?",
            snippet,
            re.I,
        )
        if not m:
            continue
        lat, ns, lng, ew = float(m.group(1)), m.group(2), float(m.group(3)), m.group(4)
        if ns and ns.upper() == "S" and lat > 0:
            lat = -lat
        if ew and ew.upper() == "W" and lng > 0:
            lng = -lng
        if -90 <= lat <= 90 and -180 <= lng <= 180:
            return lat, lng
    return None


def parse_geoseek_solution(sol: str) -> tuple[str, str, str]:
    s = re.sub(r"</?answer>", "", str(sol or "")).strip()
    parts = [p.strip() for p in s.split(";")]
    return (
        parts[0] if len(parts) >= 1 else "",
        parts[1] if len(parts) >= 2 else "",
        parts[2] if len(parts) >= 3 else "",
    )


def country_matches(text_low: str, country: str, country_code: str = "") -> bool:
    c = (country or "").strip().lower()
    if c and len(c) >= 3 and c in text_low:
        return True
    aliases = {
        "united states": ["usa", "u.s.a", "u.s.", "united states of america"],
        "united kingdom": ["uk", "u.k.", "great britain", "england", "scotland", "wales"],
        "south korea": ["republic of korea", "korea"],
        "russia": ["russian federation"],
        "czechia": ["czech republic"],
        "netherlands": ["the netherlands", "holland"],
        "turkey": ["türkiye", "turkiye"],
    }
    for key, alts in aliases.items():
        if c == key or c in alts:
            if any(re.search(rf"\b{re.escape(a)}\b", text_low) for a in [key] + alts):
                return True
    return False


def region_or_city_matches(text_low: str, region: str, city: str) -> bool:
    reg_parts = [p.strip().lower() for p in re.split(r"[,/;]", region or "") if len(p.strip()) >= 3]
    if any(p in text_low for p in reg_parts):
        return True
    c = (city or "").strip().lower()
    if len(c) >= 3 and c in text_low:
        return True
    return False


class SpatialGridIndex:
    """Fast 0.1-degree (~11 km) spatial bucketing for O(1) >= min_km exclusion checks."""

    def __init__(self, cell_deg: float = 0.1):
        self.cell_deg = cell_deg
        self.buckets: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)

    def add(self, lat: float, lng: float) -> None:
        bx = int(math.floor(lat / self.cell_deg))
        by = int(math.floor(lng / self.cell_deg))
        self.buckets[(bx, by)].append((lat, lng))

    def has_within(self, lat: float, lng: float, min_km: float) -> bool:
        # 1 deg lat ~ 111 km; expand search radius conservatively
        dlat_cells = max(1, int(math.ceil((min_km / 110.0) / self.cell_deg)))
        cos_lat = max(0.15, abs(math.cos(math.radians(lat))))
        dlng_cells = max(1, int(math.ceil((min_km / (110.0 * cos_lat)) / self.cell_deg)))
        bx = int(math.floor(lat / self.cell_deg))
        by = int(math.floor(lng / self.cell_deg))
        for dx in range(-dlat_cells, dlat_cells + 1):
            for dy in range(-dlng_cells, dlng_cells + 1):
                for p_lat, p_lng in self.buckets.get((bx + dx, by + dy), ()):
                    if haversine_km(lat, lng, p_lat, p_lng) < min_km:
                        return True
        return False


def reconstruct_geoseek_splits(raw_val: list[dict]) -> tuple[list[dict], list[dict], set[str], set[str]]:
    """Reproduce exact eval_50 and train_pool from scripts/train/train_grpo_3b.py."""
    by_country: dict[str, list[dict]] = defaultdict(list)
    for item in raw_val:
        score = float(item.get("Locability Score", 0) or 0)
        if score < 3.5:
            continue
        country, region, city = parse_geoseek_solution(item.get("solution", ""))
        if not country or not region:
            continue
        m = re.search(r"(images/[^/?#]+\.(?:jpg|jpeg|png))", str(item.get("image_path", "")), re.I)
        if not m:
            continue
        by_country[country].append({
            "rel_img": m.group(1),
            "country": country,
            "region": region,
            "city": city,
            "lat": float(item.get("lat", 0.0)),
            "lng": float(item.get("lng", 0.0)),
            "score": score,
            "pack_id": resolve_pack_id(country=country),
        })

    rng = random.Random(42)
    for c in by_country:
        rng.shuffle(by_country[c])
    countries = sorted(by_country.keys())
    rng.shuffle(countries)

    eval_50: list[dict] = []
    for c in countries:
        high = [x for x in by_country[c] if x["score"] >= 5.5]
        if high:
            chosen = high[0]
            by_country[c].remove(chosen)
            eval_50.append(chosen)
            if len(eval_50) >= 50:
                break

    eval_imgs = {x["rel_img"] for x in eval_50}
    train_pool: list[dict] = []
    while True:
        added = False
        for c in countries:
            if by_country[c]:
                item = by_country[c].pop()
                if item["rel_img"] not in eval_imgs:
                    train_pool.append(item)
                added = True
        if not added:
            break

    v2_sft_imgs = {x["rel_img"] for x in train_pool[:600]}
    v3_grpo_imgs = {x["rel_img"] for x in (train_pool[600:] + train_pool[:600])[:240]}
    return eval_50, train_pool, v2_sft_imgs, v3_grpo_imgs


UNCONSTRAINED_PROMPT = (
    "Analyze this street-level photo for geolocation clues in 3 clear, detailed sections (mark unclear text as \"illegible\"):\n"
    "1. Visible Text, Scripts & Codes\n"
    "2. Distinctive Road, Architecture & Scene Clues\n"
    "3. Location Assessment (Country, Region/State, City/Area, and Coordinates: lat, lng)."
)


def make_locked_prompt(country: str) -> str:
    return (
        f"Confirmed country: {country}. Ignore country-level identification and dig down sub-nationally:\n"
        f"1. Sub-National Visual Clues (regional signage, local scripts, poles, road markings, architecture, terrain, vegetation)\n"
        f"2. Regional & Local Assessment (Region/State, City/Area, and Coordinates: lat, lng)."
    )


def make_adversarial_prompt(candidates: list[dict], locked_country: str | None = None) -> str:
    lines = []
    for idx, c in enumerate(candidates[:3]):
        letter = ["A", "B", "C"][idx]
        city = c.get("city") or c.get("region")
        src = c.get("sourceLabel", "Prior")
        lines.append(
            f"({letter}) [{src}] {city}, {c['region']}, {c['country']} (~{c['lat']:.2f}, {c['lng']:.2f})"
        )
    lock_line = (
        f"Confirmed country: {locked_country}. Focus on sub-national verification inside {locked_country}.\n"
        if locked_country
        else ""
    )
    return (
        f"AutoBolt Top-3 Visual Candidates (Closed-Loop Verification Challenge):\n"
        + "\n".join(lines)
        + "\n"
        + lock_line
        + "Note: Candidate (A) may be an incorrect prior — never confirm a candidate without matching visual proof.\n"
        + "Task: Inspect the image strictly for visible signs, scripts, license plates, utility poles, road markings, architecture, and climate. "
        + "Confirm the best-supported candidate above OR explicitly reject wrong/all candidates if visual evidence points elsewhere, and conclude with Country, Region/State, City/Area, and Coordinates: lat, lng."
    )
