# AutoBolt Sub-National Drill-Down & Regional Micro-LoRA Roadmap

> **Purpose:** Multi-agent execution plan and progress tracker for upgrading AutoBolt (`streetclip`) from global geolocation to high-precision **sub-national drill-down** while staying **100% browser-native (WebGPU/WASM, zero cloud inference)**.
>
> **How to use this document across agents:**
> - Each phase and regional pack is self-contained with exact file paths, tensor contracts, commands, and verification gates.
> - Update the `[ ]` / `[/]` / `[x]` checkboxes and the **Progress Ledger** table as work completes.
> - Never re-export the frozen `vision_encoder_q4f16.onnx` (`562 MB`) or `embed_tokens_q4f16.onnx` (`172 MB`) unless explicitly entering Phase 5 (Vision Merger fine-tuning).

---

## Current Baseline (Completed)

- [x] **Base global engines:** StreetCLIP ViT-L/14@336 Q4 (`160 MB`) + 5k geocell head (`7.3 MB`) + OSV-5M 11k quadtree Q4 (`~172 MB`).
- [x] **Distilled Global VLM (`v1` & `v2`):** [`kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX`](https://huggingface.co/kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX) (`2.34 GB` Q4F16 ONNX, every shard `< 2 GB`, dynamic-resolution vision encoder).
  - `v2` trained on **600 pure `ghost233lism/GeoAgent` (7B) CoT traces** across 167 countries (`LoRA r=32, alpha=64`).
  - **50-country held-out `GeoSeek_Val` benchmark:**
    - Unconstrained Country Acc: `2.0%` (Base 3B) → **`20.0%`** (`v2`, **10× gain**)
    - Region-Locked Sub-National Hit: `2.0%` (Base 3B) → **`16.0%`** (`v2`, **8× gain**)
- [x] **AutoBolt Region-Lock UI:** Added **Known Country / Region Lock** input + one-click `"Lock {Top Country}"` button wired through [LeadSummary.tsx](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/components/LeadSummary.tsx), [App.tsx](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/App.tsx), [vlmClient.ts](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/engine/vlmClient.ts), and [vlm.worker.ts](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/workers/vlm.worker.ts).

---

## Target Architecture: "3-Stage Sub-National Stack"

```
Stage 1 (<150 ms)  : StreetCLIP + OSV-5M 11k (masked to locked country/region/bbox)
                     + Optional Regional GeoNames Admin-1/Admin-2 Gazetteer Pack (~2 MB)
                        │
                        ▼  Top-3 local candidates + coordinates + macro-region ID
Stage 2 (~20 MB)   : Hot-swap Macro-Region Micro-LoRA (`r=8`, GRPO Haversine-trained)
                     onto cached 1.66 GB `GeoAgent-Qwen2.5-VL-3B` WebGPU decoder
                        │
                        ▼  Closed-loop 3-way visual verification + ROI sign/plate crop
Stage 3 (Verified) : Sub-national Region/State, City/Area, GPS + Evidence Board clues
```

---

## Logical Macro-Region Packs (8 Global Packs)

Grouping by **shared visual/infrastructure/script/biome meta** (rather than 195 individual countries) lets 8 compact packs (`~15–25 MB` LoRA + `~2 MB` gazetteer each) cover the entire planet:

| Pack ID | Macro-Region | Representative Countries / Territories | Key Visual Meta Learned by GRPO LoRA | Pack Status |
| --- | --- | --- | --- | --- |
| `east-asia` | East Asia | JP, KR, TW, HK, MO, CN | Kanji/Kana/Hangul/Hanzi, NTT/TEPCO pole plates, guardrails, kei cars, prefecture signage | `[x]` Ready |
| `north-america` | North America | US, CA | MUTCD signs, state/provincial highway shields, wooden poles, plate colors, regional flora | `[x]` Ready |
| `west-central-eu` | Western & Central Europe | FR, DE, GB, IE, ES, PT, IT, NL, BE, LU, CH, AT, DK, NO, SE, FI, IS | EU plate strips, country-specific bollards, road markings, Alpine/Med/Nordic architecture | `[x]` Ready |
| `east-eu-cis` | Eastern Europe, Balkans & CIS | PL, CZ, SK, HU, RO, BG, GR, HR, SI, RS, BA, ME, MK, AL, EE, LV, LT, UA, BY, MD, RU, GE, AM, AZ, KZ, KG, UZ | Cyrillic/Greek/Latin mix, post-Soviet poles/panels, regional road shields & bollards | `[x]` Ready |
| `latam` | Latin America & Caribbean | MX, GT, CR, PA, DO, PR, BR, AR, CL, CO, PE, EC, BO, UY, PY | Spanish/Portuguese signs, Mercosur/yellow plates, Brazilian soil/poles, Andean/tropical biomes | `[x]` Ready |
| `sea-oceania` | SE Asia & Oceania | TH, VN, ID, MY, PH, SG, KH, LA, AU, NZ | Thai/Khmer/Lao/Vietnamese scripts, tropical poles, ANZ left-hand signage & eucalyptus biomes | `[x]` Ready |
| `south-asia` | South Asia | IN, LK, BD, NP, BT, PK | Devanagari/Tamil/Sinhala/Bengali/Urdu scripts, left-hand transit, regional architecture | `[x]` Ready |
| `mena-africa` | MENA & Africa | TR, IL, JO, AE, SA, QA, OM, LB, MA, TN, EG, ZA, KE, NG, GH, SN, BW | Arabic/Hebrew/Turkish/Latin scripts, arid/savanna/Med terrain, regional plates & bollards | `[x]` Ready |

---

## Execution Phases & Checklists

### Phase 1 — Zero-Model Sub-National Drill-Down & Closed-Loop Verification (Frontend + Scoring)
*Can be completed immediately by any frontend agent; zero GPU compute required.*

- [x] **1.1 Geocell Spatial Masking in [scoring.ts](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/engine/scoring.ts):**
  - Add optional `regionFilter?: { countryCode?: string; bounds?: [minLat, minLng, maxLat, maxLng] }` to `scoreGeocellEmbedding` and `scoreOsv5mOutputs`.
  - Mask out cells outside the locked country/bbox **before** `softmax` so local sub-national hotspots re-normalize cleanly.
- [x] **1.2 Closed-Loop Top-3 Candidate Verification Prompt in [vlm.worker.ts](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/workers/vlm.worker.ts):**
  - When `vlmGrounded` is enabled (and optionally when `lockedRegion` is set), format the top-3 StreetCLIP/OSV-5M local candidates as an explicit **A / B / C verification challenge** (*"Confirm one candidate or reject all three based strictly on visible signs, poles, scripts, and architecture"*).
  - Add a one-click **"Re-run on ROI Sign Crop"** follow-up button in `LeadSummary.tsx` when the VLM reports illegible text.
- [x] **1.3 Dense Regional GeoNames Gazetteer Packs (`scripts/prepare_regional_gazetteers.py`):**
  - Pull `GeoNames` (`admin1CodesASCII.txt`, `cities15000.zip`) and map each entry to one of the 8 macro-region pack IDs.
  - Precompute StreetCLIP FP16 text embeddings per pack (`public/models/packs/<pack_id>_gazetteer.f16.bin` + `.json`, ~1.6–2.5 MB each) and lazy-load the matching pack when the user locks a country/region.
- [x] **Verification Gate 1:** `pnpm build` passes; all 8 packs generated (`1.61–2.50 MB`); locking `"Japan"` re-normalizes OSV-5M hotspots inside Japan and scores Japanese prefectures + cities via `east-asia` gazetteer pack.

---

### Phase 2 — GRPO Haversine RL Upgrade on Global `GeoAgent-3B` (`v3`)
*Requires Colab A100/L4 or Kaggle GPU (Unsloth + TRL GRPO).*

- [x] **2.1 Prepare GRPO Dataset (`scripts/train/train_grpo_3b.py`):**
  - Combined `600` completed GeoAgent-7B SFT warm-start traces + `240` stratified `GeoSeek_Val` RL prompts (disjoint from the `50` held-out eval images).
  - Mixed **Unconstrained**, **Region-Locked** (`"Confirmed country: {country}..."`), and **Closed-Loop Top-3** prompts across rollouts.
- [x] **2.2 Implement Continuous Geo-Similarity Reward (`scripts/train/train_grpo_3b.py`):**
  - Executed Stage 1 SFT warm-start (75 grad steps, `loss 0.8217 → 0.6035`) + Stage 2 custom GRPO (`G=4`, continuous `0.20*format + 0.25*country + 0.30*region + 0.50*exp(-d_km/250)` reward across 240 images).
- [x] **2.3 Benchmark on the Exact 50 Held-Out `GeoSeek_Val` Images (`eval_50`):**
  - Observed `v3` results (`97.5 min` on Colab L4):
    - Unconstrained Country Acc **`30.0%`** (up from `20.0%` in `v2`, `2.0%` Base), Coords Parsed **`100.0%`**, Within 200 km **`22.0%`**, Within 750 km **`32.0%`**, Median Error **`1519.7 km`**
    - Region-Locked Sub-National Hit **`22.0%`** (up from `16.0%` in `v2`, `2.0%` Base), Coords Parsed **`100.0%`**, Median Locked Error **`172.4 km`** (**`< 500 km`**), Within 200 km **`58.0%`**, Within 750 km **`88.0%`**
- [x] **2.4 Export Q4F16 ONNX & Push `v3` to `kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX`.** (`2.34 GB`, published!)

---

### Phase 3 — Hot-Swappable LoRA ONNX Decoder Graph (One-Time Export)
*Enables ~15–25 MB regional packs without re-downloading the 1.66 GB base decoder.*

- [x] **3.1 Export LoRA-Enabled Base Decoder (`scripts/export/export_lora_decoder_onnx.py`):**
  - Wrap target linear projections (`q_proj`, `v_proj`, `o_proj`, `gate_proj`, `down_proj` across 36 layers, `rank = 8`) in `LoraMatMulLinear`:
    ```python
    y = F.linear(x, W_base) + lora_scale * ((x @ lora_A.T) @ lora_B.T)
    ```
  - Expose single packed FP16 `lora_flat` (`10,543,104` elems = `20.11 MiB`) + scalar `lora_scale` (`0.0` for global, `1.0` for active pack) as ONNX graph inputs.
  - Quantized `W_base` to **INT4 `MatMulNBits` (`block_size=32`)** (`33.7s`); pushed `onnx/decoder_model_merged_lora_q4f16.onnx*` (`1.75 GB`) and `lora_manifest.json` to `kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX`.
- [x] **3.2 Update [vlm.worker.ts](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/workers/vlm.worker.ts) to Lazy-Load `.lora.f16.bin` Packs:**
  - Cache regional `.lora.f16.bin` files in Browser Cache API alongside the base model (`wrapLoraDecoderSession` / `maybeAttachLoraPack`).
  - Auto-select the matching macro-region pack when the user sets `lockedRegion` (or select manually in `LeadSummary.tsx`).
- [x] **Verification Gate 3:** ONNX Runtime check (`lora_scale = 0.0` vs `1.0` random `r=8` adapter) passed with logit shift `max_abs = 9.4854` (`> 0.01`).

---

### Phase 4 — Train & Publish the 8 Macro-Region GRPO Micro-LoRA Packs
*Fully parallelizable across multiple agents / Kaggle & Colab GPU workers!*

Each pack uses the same script:
```bash
python scripts/train/train_regional_lora.py \
  --pack <pack_id> \
  --rank 8 \
  --reward-scale-km 50 \
  --samples 2000 \
  --output-repo kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX \
  --output-subdir packs/<pack_id>
```

- [x] `east-asia` — `90` train / `20` held-out GeoSeek East Asia slice, `50 km` Haversine GRPO (`20.11 MiB`, `11.7 min`): **`30.0%` Region/City Hit, `100.0%` Coords Parsed, `66.6 km` Median Error** (pushed to `packs/east-asia.lora.f16.bin`)
- [x] `north-america` — `90` train / `20` held-out GeoSeek US/CA slice, `100 km` Haversine GRPO (`20.11 MiB`, `13.3 min`): **`0.0%` Region/City Hit, `100.0%` Coords Parsed, `679.9 km` Median Error** (pushed to `packs/north-america.lora.f16.bin`)
- [x] `west-central-eu` — `90` train / `20` held-out GeoSeek W/C Europe slice, `50 km` Haversine GRPO (`20.11 MiB`, `12.7 min`): **`5.0%` Region/City Hit, `100.0%` Coords Parsed, `174.6 km` Median Error** (pushed to `packs/west-central-eu.lora.f16.bin`)
- [x] `east-eu-cis` — `90` train / `20` held-out GeoSeek E. Europe/Balkans/CIS slice, `75 km` Haversine GRPO (`20.11 MiB`, `12.5 min`): **`10.0%` Region/City Hit, `100.0%` Coords Parsed, `510.3 km` Median Error** (pushed to `packs/east-eu-cis.lora.f16.bin`)
- [x] `latam` — `90` train / `20` held-out GeoSeek LatAm slice, `100 km` Haversine GRPO (`20.11 MiB`, `12.9 min`): **`5.0%` Region/City Hit, `100.0%` Coords Parsed, `389.7 km` Median Error** (pushed to `packs/latam.lora.f16.bin`)
- [x] `sea-oceania` — `90` train / `20` held-out GeoSeek SE Asia & ANZ slice, `75 km` Haversine GRPO (`20.11 MiB`, `11.8 min`): **`15.0%` Region/City Hit, `100.0%` Coords Parsed, `630.7 km` Median Error** (pushed to `packs/sea-oceania.lora.f16.bin`)
- [x] `south-asia` — `90` train / `20` held-out GeoSeek South Asia slice, `75 km` Haversine GRPO (`20.11 MiB`, `12.5 min`): **`40.0%` Region/City Hit, `100.0%` Coords Parsed, `423.8 km` Median Error** (pushed to `packs/south-asia.lora.f16.bin`)
- [x] `mena-africa` — `90` train / `20` held-out GeoSeek MENA & Africa slice, `100 km` Haversine GRPO (`20.11 MiB`, `11.7 min`): **`45.0%` Region/City Hit, `100.0%` Coords Parsed, `397.6 km` Median Error** (pushed to `packs/mena-africa.lora.f16.bin`)

---

### Phase 5 — Optional Deep Upgrades (Post-v3)

- [x] **5.1 GeoCLIP Dense Local Grid Engine:** Integrated [`Xenova/geoclip-large-patch14`](https://huggingface.co/Xenova/geoclip-large-patch14) (`vision_model_q4` + `location_model_int8`) scoring a `40×40` (`1,600`-point) local GPS grid in-browser via [scoring.ts](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/engine/scoring.ts), [streetclip.worker.ts](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/workers/streetclip.worker.ts), [App.tsx](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/App.tsx), and [LeadSummary.tsx](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/components/LeadSummary.tsx).
- [ ] **5.2 Unfreeze `visual.merger` (~18M params) + `512×512` Resolution:** Train with higher-res crops for small-sign OCR; requires patching `Qwen2_5_VisionTransformer` `.tolist()` window-index loop for dynamic ONNX export of `vision_encoder_q4f16.onnx`.
- [ ] **5.3 City-Level VPR Packs (MegaLoc / EigenPlaces):** Optional downloadable city-index packs (MSLS / SF-XL / custom Mapillary dumps) for street/intersection-level retrieval.

---

## Progress Ledger (For Multi-Agent Handoffs)

| Date | Agent / Run | Milestone | Key Artifact / Metric |
| --- | --- | --- | --- |
| 2026-11-26 | Colab A100 | GeoAgent 7B QuaRot + 26L pruning experiment | `16.58 GB → 4.02 GB` Q4F16; QuaRot cut outliers `3.75×` (`cos 0.99993`) |
| 2026-11-26 | Colab T4 | `v1` 3B distillation (100 CoT + 100 direct) | Published `2.34 GB` Q4F16 to `kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX` |
| 2026-11-26 | Local | AutoBolt Region-Lock Drill-Down UI | Wired `vlmLockedRegion` + `"Lock {Country}"` in `LeadSummary.tsx`; `pnpm build` clean |
| 2026-11-26 | Colab T4 | `v2` 3B distillation (600 pure CoT, `r=32`) | 50-country eval: Country `2% → 20%` (10×), Region-Locked `2% → 16%` (8×); **published `2.34 GB` Q4F16** to `kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX` |
| 2026-11-26 | Local | Phase 1: Spatial masking + Closed-Loop VLM + 8 GeoNames packs | All 8 packs generated (`1.49–2.33 MB` each); Nagasaki ranks **#1 JP Admin-1 (`10.0%`)**; `pnpm build` clean |
| 2026-11-26 | Colab L4 (`geoagent-v3`) | Phase 2: GRPO Haversine RL `v3` (`600` SFT + `240` GRPO, `eval_50`) | Country `30.0%`, Coords Parsed `100.0%`; Region-Locked Hit `22.0%`, Median Locked Error `172.4 km` (`58.0%` ≤200 km, `88.0%` ≤750 km); **published `2.34 GB` Q4F16 `v3`** to HF |
| 2026-11-26 | Colab L4 (`geoagent-v3`) | Phase 3: Hot-swappable LoRA Q4F16 ONNX base decoder + Worker | `180` LoRA slots (`r=8`, `20.11 MiB`/pack); Gate 3 passed (`max_abs=9.4854`); pushed `decoder_model_merged_lora_q4f16.onnx*` (`1.75 GB`) & `lora_manifest.json` |
| 2026-11-26 | Colab L4 (`geoagent-v3`) | Phase 4: All 8 Macro-Region GRPO Micro-LoRA Packs | All 8 packs (`20.11 MiB` each, `11.7–13.3 min`/pack) + `packs/manifest.json` pushed to `kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX/packs/`; regional hit up to **`45.0%`** (`mena-africa`), **`40.0%`** (`south-asia`), **`30.0%`** (`east-asia`, **`66.6 km`** median error); `colab stop` clean |
| 2026-11-26 | Local | Phase 5.1: GeoCLIP Dense Local Grid Engine | Integrated `Xenova/geoclip-large-patch14` `40×40` (`1,600`-point) local GPS grid scanner; final `pnpm build` (`tsc --noEmit && vite build`) exited `0` |
