"""Packs the 5,000 older areas into old_weights.npz, with one byte per number instead of four, and old_places.npz.

    uv run --python 3.12 --with numpy --with huggingface_hub python scripts/areas/older.py

Source: huggingface.co/Daggerabuse/geoguessr-streetclip-geocells, taught on OpenStreetView-5M with StreetCLIP. The
weights are CC BY-NC 4.0, the places of the areas CC BY-SA 4.0, which is why they stay in separate files.
"""
import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

REPO, VERSION = "Daggerabuse/geoguessr-streetclip-geocells", "e6dd63887ed5c1a43ae324d8067ffc3d8575f9d8"
cells = json.loads(Path(hf_hub_download(REPO, "cells.json", revision=VERSION)).read_text())
head = np.fromfile(hf_hub_download(REPO, "head_f32.bin", revision=VERSION), dtype="<f4").reshape(-1, 768)
step = np.abs(head).max(0) / 127
small = np.round(head / step).astype("i1")
lat, lon = (np.array(cells[f"centroid_{k}"], "f4") for k in ("lat", "lon"))
here = Path(__file__).parent
np.savez_compressed(here / "old_weights.npz", head=small, step=step.astype("f4"))
np.savez_compressed(here / "old_places.npz", lat=lat, lon=lon)
print(len(head), "areas; the weights are off by at most", float(np.abs(small * step - head).max()))
