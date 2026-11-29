# Experiment log: v4 (Nov 2026)

Everything tested since recovering the Colab/Kaggle work, with results. All accuracy numbers come from the **held-out test split** `regional_test_v4b`. It has 240 photos per macro-region, 1,920 in total, sourced from OSV-5M test and MP16 and kept ≥ 1 km from all training data. Results are scored with `scripts/eval/score_e2e.py` or `scripts/eval/eval_regional_ab.py`. Where a confidence interval is shown, it is a 90% paired bootstrap.

## TL;DR
1. **StreetCLIP's geocell answer is the most accurate thing we have.** Median error is 477 km, and 33.5% of photos land within 200 km.
2. **The app's current headline is the top city, and it's much worse.** Its median error is 762 km.
3. **The language model (Qwen3-VL geoagent-v4) makes location worse.** On the same 480 photos it scores 902 km vs the geocell's 502 km, and 12.9% vs 31.0% within 200 km. It is slightly better only at naming the country (+3 pts) and the region (+3.6 pts). It is now **optional** (opt-in panel, never the default answer).
4. **Regional LoRA packs:** 8 packs trained and 0 pass the held-out test gate. None ship.
5. **Speed and size work on the VLM succeeded technically:**
   - pack decode went from 10 to 44 tok/s;
   - the download went from 2.3 GB to 1.17 GB.
   - This is moot for accuracy, but kept for the optional panel.

## 1. End-to-end accuracy (app pipeline, dev harness `eval.html`)

| Answer | Photos | Country | Region named | Median km | ≤ 25 km | ≤ 200 km | ≤ 750 km |
|---|---|---|---|---|---|---|---|
| StreetCLIP geocell | 1,920 | 57.4% | – | **477** | – | **33.5%** | – |
| StreetCLIP top city | 1,920 | – | – | 762 | – | – | – |
| StreetCLIP geocell | 480 | 57.7% | – | **502** | – | **31.0%** | **59.0%** |
| StreetCLIP top city | 480 | 55.0% | 10.6% | 866 | – | 14.2% | 46.2% |
| StreetCLIP + VLM (no pack) | 480 | **60.8%** | **14.2%** | 902 | – | 12.9% | 44.4% |

- **VLM vs city:** region hit +0.4 to +6.5 pts; median km −82 to +158 (no significant distance gain).
- **Parsing:** VLM coordinates were missing on 92 of 480 photos (19%); those fall back to the city answer.
- **Per region, median km, VLM vs geocell:** the VLM is worse everywhere.

  | Region | VLM | Geocell |
  |---|---|---|
  | west-central-eu | 289 | 202 |
  | north-america | 628 | 369 |
  | south-asia | 879 | 360 |

- **Run files:**
  - `data/eval_runs/sc.json` (StreetCLIP, 1,920)
  - `data/eval_runs/vlm.json` (VLM, 480: 60 per pack, `local-q4`, `center` mode)

## 2. Regional LoRA packs (VLM, rank 10, SFT + GRPO)

**Gate:** on the test split, both of these must hold:
- hit Δ ≥ 0 and km Δ ≤ 0, with at least one CI excluding 0;
- parse rate ≥ 90%, and adversarial rejection no worse than base − 3.

| Pack | Wave | Result |
|---|---|---|
| east-asia | 1 | Fails test gate (was live; unshipped) |
| north-america | 1 | Fails: adversarial rejection 57.4 → 50.0; locked hit 39.2 → 41.2, km 544 → 511, CIs include 0 |
| west-central-eu | 1 | Passed old dev gate only; not shipped |
| east-eu-cis | 2 | Re-gate lost when the Colab runtime expired |
| sea-oceania | 2, 3 | Fails. Wave 3: hit Δ CI [−3.8, 3.8], km Δ CI [−98, 51] |
| mena-africa | 2, 3 | Fails. Wave 3: hit Δ CI [0.4, 8.3] but km Δ CI [−75, 12] and dev gate failed |
| latam, south-asia | 3 | Lost when the Colab runtime expired (not re-run: moot) |

- **Artifacts:** `data/v4_packs_recovered/{wave1,pilot_r1,pilot_r2,wave2,wave3}`.
- **Fixes along the way:**
  - The "reject all" scorer regex was undercounting rejections (v2 regex).
  - `auto` pack selection could attach unshipped packs; it now reads `packs/manifest.json`.
- **Why it didn't work:** packs tune a model whose location answer is already worse than StreetCLIP's geocell, and the signal from about 1,800 photos per pack is within noise.

## 3. VLM speed and size (ORT-web WebGPU)

| Change | Effect |
|---|---|
| KV cache kept on GPU (`preferredOutputLocation: gpu-buffer`) | Largest win for LoRA path |
| LoRA A-side as Mul + ReduceSum instead of tiny-N MatMul (141 → 21 µs per op) | `decoder_model_merged_lora3_q4f16.onnx` |
| Adapters uploaded once as GPU tensors (no per-step upload) | — |
| Single LoRA-capable decoder (zero adapters = base); base session released | One decoder in VRAM |
| Tied embeddings rebuilt from int4 lm_head (dropped `embed_tokens` file) | Repo branch `slim` |

- **Net result:**
  - pack decode 10.4 → 42–46 tok/s; isolated step 50 → 14 ms;
  - download 2,315 MB (with pack) / 1,345 MB (without) → 1,175 MB;
  - answers unchanged on samples.

## 4. Data
- **Harvest:** `harvest_extra.py` adds 6,000 extra labelled photos per region (OSV-5M train + Panoramax), with leakage checks against all eval splits. It is pushed to `kolenyo/autobolt-v4-data/extra/`.
  - east-asia: 5,418
  - east-eu-cis: 6,000
  - latam: 6,000
  - the rest are still running locally
- **Sources checked:**
  - Exhausted: GeoSeek.
  - Usable: OSV-5M (98 shards), Panoramax, GeoReSeT, NUS Global Streetscapes, Commons, YFCC.
  - Needs a token: Mapillary.
  - Not usable: Google Street View-derived sets (licence).
- **On more photos for the VLM:** they have low value, because the VLM is not the bottleneck. They are still useful as a **reference set for StreetCLIP retrieval** (see next steps).

## 5. Current StreetCLIP footprint

| Piece | Size |
|---|---|
| Vision encoder q4 (always) | 160 MB |
| Geocell head (5,000 cells) | 7.3 MB |
| Leads catalog + embeddings | 1 MB |
| Text encoder q4 | 92 MB (only loads for Custom Probe) |
| OSV-5M engine q4 | 198 MB (only for osv5m / dual engines) |

- The default path is about 170 MB.
- **Not yet measured end to end:** osv5m-q4, dual-q4, and multicrop.

## 6. Tooling added
- `eval.html` + `src/evalHarness.ts` + the vite `/__eval_dump` plugin (dev only): run the real app pipeline on test photos.
- `scripts/eval/score_e2e.py`: score app answers with bootstrap CIs.
- `scripts/eval/eval_regional_ab.py`: test-split gate (`ensure_split`, `paired_bootstrap`, `test_gate`).
- `scripts/eval/build_regional_eval.py`: built the 1,920-photo test split.
- `scripts/export/rewrite_lora_graph_inputs.py`, `scripts/export/build_pack_manifest.py`.

## 7. Reference-photo retrieval + compression check (2026-11-28)

**Script:** `scripts/eval/retrieval_experiment.py`.
- Embeddings are cached in `data/emb_cache/`.
- The model is full-precision StreetCLIP (fp16, PyTorch MPS).
- Settings were tuned on the dev split (640) and reported on the test split (1,920).
- References (30,670 photos) are `harvest_v4` without ROI crops, plus `harvest_extra`:
  - about 7,000 per region for east-asia, east-eu-cis and latam;
  - about 1,650 per region for the other five.
- Any reference within 1 km of a query is excluded.

### Retrieval results

| Answer (test, 1,920) | Refs per region | Median km | ≤ 25 km | ≤ 200 km | ≤ 750 km |
|---|---|---|---|---|---|
| Geocell (fp16) | – | **364** | 5.7% | **38.3%** | 64.9% |
| kNN over references | 500 | 531 | 5.8% | 28.3% | 59.2% |
| kNN over references | 2,000 | 406 | 9.1% | 34.3% | 64.0% |
| kNN over references | all (~3,800 avg) | 389 | **9.5%** | 35.2% | 64.6% |
| Geocell, then refine within 150 km | all | 377 | 8.5% | 36.1% | 64.9% |

**Refine vs geocell, by reference density:**

| Group | Geocell median | Refine median | Median Δ CI | ≤ 25 km |
|---|---|---|---|---|
| Dense regions (~7k refs) | 585 km | 568 km | [−31, +30] | 4.7 → 7.6% |
| Sparse regions (~1.65k refs) | 302 km | 312 km | [+0.7, +27] | 6.2 → 9.0% |

**What this means:**
- Retrieval at this density **about 1.6× more often lands within 25 km** (the "exact spot" leads).
- It does **not** improve the typical error: median is flat or slightly worse.
- It improves steadily with more references; 500 per region is too few to help.
- Region-wide sets of a few thousand photos are far too sparse for city-level matching. That needs dense local coverage (untested), plus a detail matcher for exact spots.

### Compression check

Same 1,920 photos, same preprocessing (`CLIPProcessor`):

| Vision encoder | Median km | ≤ 200 km | Notes |
|---|---|---|---|
| fp16 (PyTorch) | **364** | **38.3%** | – |
| App's `vision_q4.onnx` (ORT CPU) | 439 | 34.6% | cos vs fp16: mean 0.979, min 0.916 |
| App in browser (harness, `sc.json`) | 477 | 33.5% | – |

**What this means:**
- **4-bit compression costs about 75 km median.** The browser pipeline (preprocessing / WebGPU) costs another ~38 km.
- Together, that is more than anything retrieval gave.
- **Highest-value next step:** better quantization of the vision encoder, plus matching the browser preprocessing to `CLIPProcessor`. Options to try:
  - smaller blocks;
  - fp16 for sensitive layers;
  - int8;
  - AWQ- or GPTQ-style calibration on street photos.

## 8. Closing the compression + browser gap (2026-11-28)

### Browser preprocessing
Script: `scripts/eval/quant_sweep.py`; browser checks run via `eval.html` and saved to `data/eval_runs/gap*.json`.

Results on 240 test photos (every 8th), using the shipped 4-bit encoder:

| Run | Median km | ≤ 200 km |
|---|---|---|
| WebGPU + Python (`CLIPProcessor`) pixels | 492 | 32.9% |
| WASM + Python pixels | 492 | 32.9% |
| WebGPU + old canvas resize (= app before the fix) | 571 | 31.2% |
| WebGPU + new resize | **498** | 32.9% |
| Python full model (fp16) | 391 | 37.5% |

- **GPU maths was never the problem; the canvas resize was.** It cost about 80 km of median error.
- **Fix:** `src/engine/preprocess.ts` now does a Pillow-style antialiased bicubic resize, plus HF size rounding.
  - Pixels match Python to within 1 grey level.
  - It takes about 60 ms for normal photos and 240 ms for 12 MP (canvas pre-reduces to 4× the target first).
  - It applies to center, multicrop and ROI crops.

### Vision encoder compression
Variants re-quantized from fp32 with `MatMulNBits`, RTN.

| Variant | Size | Dev median (640) | Test median (1,920) | Test Δ vs shipped (90% CI) |
|---|---|---|---|---|
| Full fp32 | 1,218 MB | 169 km | 364 km | −98 to −45 km |
| **8-bit, block 32, symmetric** | **347 MB** | **167 km** | **367 km** | **−96 to −43 km** |
| 4-bit attention + 8-bit MLP | 297 MB | 187 km | – | – |
| 8-bit attention + 4-bit MLP | 247 MB | 193 km | – | – |
| 4-bit, edge layers fp32 | 372 MB | 203 km | 417 km | −47 to +5 km |
| 4-bit, block 32, symmetric | 196 MB | 207 km | 431 km | −33 to +18 km |
| 4-bit asymmetric, block 32 | 201 MB | 222 km | – | – |
| Shipped 4-bit, block 128 | 167 MB | 212 km | 439 km | – |

- 8-bit runs on WebGPU (ORT-web 1.31) at about 127 ms per photo. In the browser it scored 402 km vs 391 for fp16 on the 240-photo sample.
- **Takeaway:** 8-bit matches the full model; every 4-bit variant loses 40–75 km. Mixed variants recover only about half the loss, so the mixed test-split run was stopped as unnecessary.

### Leads view (480 VLM photos, q4 encoder)
How often the truth is within 200 km:

| Answer | Within 200 km |
|---|---|
| StreetCLIP single answer | 33.5% |
| StreetCLIP answer + top-5 hotspots | **56.9%** |
| VLM point | 10.6% |
| VLM finds it when StreetCLIP's list doesn't | 1.0% |

- **Country naming:** the VLM corrects StreetCLIP's wrong country on 58 photos and overturns a correct one on 43.

## 9. Data cleanup (2026-11-28)

**Photos deleted at the owner's request** (not needed for StreetCLIP accuracy work):
- `data/harvest_extra/` (27,624 photos)
- `data/harvest_v4/images/` (14,400 photos)
- `data/emb_cache/refs.npz`
- Hugging Face `kolenyo/autobolt-v4-data`: `extra/` and `packs/*_images.tar`. Both remain in that repo's git history.

**Kept:**
- `harvest_v4.json` (labels and coordinates)
- the training traces
- the OSM caches

**Consequence:** `scripts/eval/retrieval_experiment.py` needs reference photos again before it can be re-run.

**Model hosting:** the app's `.onnx` files are now served from Hugging Face `kolenyo/autobolt-models`.
