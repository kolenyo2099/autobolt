# AutoBolt v4 Roadmap — Ultra-Compact Base + High-Accuracy Swappable Heads

> **Purpose:** Multi-agent execution plan and progress tracker for upgrading AutoBolt (`streetclip`) from the `v3` `2.34 GB` model to an **ultra-compact browser-native VLM (`~615 MB` primary target)** paired with **high-accuracy, A/B-tested `~10–15 MB` macro-region Micro-LoRA heads** trained on diverse multi-source street-level datasets.
>
> **How to use this document across agents:**
> - Follow phases in order; every phase ends with a hard **Go / No-Go Verification Gate**.
> - Never publish a regional Micro-LoRA pack unless it beats the unadapted `v4` base on a held-out regional A/B split.
> - Update checkboxes (`[ ]` / `[/]` / `[x]`) and the **Progress Ledger** table as work completes.

---

## Starting Point: Observed `v3` Baseline & Known Gaps

From [ROADMAP_SUBNATIONAL_DRILLDOWN.md](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/ROADMAP_SUBNATIONAL_DRILLDOWN.md) and live Chrome WebGPU testing on `nagasaki.jpg`:

- **Verified working in Chrome WebGPU:**
  - `StreetCLIP + OSV-5M 5k` (`329 ms`), `GeoNames` regional gazetteers (`11–16 ms`), `GeoCLIP` (`Xenova/geoclip-large-patch14`) `40×40` grid, and `GeoAgent 3B Q4F16 (Distilled)` (`v3`) + hot-swapped `20.11 MiB` `east-asia` Micro-LoRA (`4.7 tok/s`).
  - `eval_50` held-out benchmark (`v3`): **Unconstrained** `30.0%` country / `100.0%` coords parsed (`1519.7 km` median); **Region-Locked** `22.0%` region/city hit / **`172.4 km` median error** (`58.0%` ≤200 km, `88.0%` ≤750 km).
- **Concrete gaps `v4` solves:**
  1. **Base footprint (`2.34 GB`) & speed (`4.7 tok/s`):** Too heavy for quick mobile/laptop first-load; larger model carries world facts redundantly when regional packs already specialize geography.
  2. **Under-trained regional packs (`90` imgs / `48` GRPO steps):** Without `1,500–3,000` regional images or a Base vs. `+Pack` A/B gate, broad regions (`north-america` `0.0%` hit, `latam` `5.0%` hit) lack signal.
  3. **Prompt confirmation bias ("Rubber-stamping Candidate A"):** In live Nagasaki testing, when GeoNames local cities listed `(A) Urayasu` ahead of StreetCLIP's `Nagasaki Prefecture`, the grounded VLM confirmed `Urayasu` instead of overriding it.

---

## Architecture Decision: Option B Primary + Gate-0 Safety Pivot

**Chosen Primary Target: Option B — `Qwen3.5-0.8B` (`~615 MB` Q4F16 WebGPU)** *(with a fast 20-minute Gate-0 fallback to **Option A — `Qwen3-VL-2B` (`~1.31 GB` Q4F16)** if `0.8B` fails the feasibility floor).*

### Why Option B (`Qwen3.5-0.8B`, `~615 MB`) Is the Right Bet
1. **3.8× Smaller First-Load & Faster Decode:** `~615 MB` Q4F16 fits comfortably inside browser RAM/VRAM limits on consumer laptops and phones and is already wired in [vlm.worker.ts](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/workers/vlm.worker.ts#L19-L26) via `onnx-community/Qwen3.5-0.8B-ONNX-OPT`.
2. **Cleaner Specialization Boundary with Regional Heads:** Instead of asking one `2.34 GB` global decoder to memorize every road sign, pole, and prefecture worldwide, the `0.8B` base focuses on **sign/script OCR, architecture/infrastructure description, and A/B/C verification**, while **rank-16 regional Micro-LoRA heads (`~10–15 MB` each on a `0.8B` hidden size)** inject dense macro-region geography on demand.
3. **Room for Higher Adapter Rank at Smaller Size:** Moving from `3B` (`r=8`, `20.11 MiB`) to `0.8B` allows **`r=16` (`~10–15 MiB`)** regional packs — doubling regional adaptation capacity while still staying smaller on the wire.
4. **Controlled Risk via Gate 0:** Before scaling 8 regional datasets or training all 8 packs, a single 20-minute distillation test on `eval_50` decides cleanly between keeping `Qwen3.5-0.8B` (`~615 MB`) or pivoting immediately to `Qwen3-VL-2B` (`~1.31 GB`).

> **Gate-0 Decision Rule:**
> - **Stay on Option B (`Qwen3.5-0.8B`, `~615 MB`)** if base `v4-0.8B` achieves on `eval_50`: Unconstrained Country Acc `>= 22%`, Region-Locked Hit `>= 20%`, Coords Parsed `>= 95%`, Locked Median Error `<= 250 km`, **AND** a 1-region pilot (`east-asia`) beats base `v4-0.8B` on the regional A/B split.
> - **Pivot to Option A (`Qwen3-VL-2B`, `~1.31 GB`)** if `0.8B` fails either floor or collapses on complex A/B/C rejection prompts.

---

## Multi-Source Data Strategy (For Base & Swappable Regional Heads)

Scaling regional packs from `90` → `1,500–3,000` high-locability images per macro-region by mixing complementary open sources:

| Source / Dataset | Access / License | Role in `v4` | Priority Macro-Regions |
| --- | --- | --- | --- |
| **`ghost233lism/GeoSeek`** | Hugging Face Dataset | Seed global CoT + held-out `eval_50` continuity | All 8 |
| **`osv5m/osv5m` (`osv5m-wds`)** | Hugging Face Dataset (1 km spatially split) | Massive balanced rural/suburban/highway coverage + Admin-1/2 labels | All 8 (especially `north-america`, `latam`, `east-eu-cis`, `mena-africa`) |
| **`globe-project/MP16-Reason` & `Jia-py/MP16-Pro` (`lingli1996/GLOBE`)** | Hugging Face Dataset | Diverse non-StreetView outdoor scenes + VLM reasoning traces | All 8 |
| **`LibraTree/GeoBench` / `LibraTree/GeoVistaBench`** | Hugging Face Dataset | High-res multi-source geolocation + zoom/crop clues (`LibraTree/GeoVista-RL-6k-7B` teacher) | All 8 |
| **`GeoComp` / `GeoCoT` (`ZiruiSongBest/Geocomp`)** | GitHub / Hugging Face | Human gameplay Geographical Chain-of-Thought patterns | Global base + hard regions |
| **`GeoReasoner` (`lingli1996/GeoReasoner`)** | GitHub / Hugging Face | Locatability-filtered street views (removes uninformative blank frames) | Regional filtering |
| **Panoramax (STAC / OGC Features API)** | `CC-BY-SA 4.0` / `LO v2.0` | Fresh European & global crowdsourced street panoramas | **`west-central-eu`**, `latam` |
| **KartaView + MSLS (Mapillary Street-Level Sequences)** | Open / Research (`MSLS`: 1.6M imgs / 30 cities) | Dense urban intersections, GPS + compass headings, seasonal diversity | **`north-america`**, **`latam`**, **`sea-oceania`**, **`east-asia`** |
| **Mapillary Traffic Sign Dataset (MTSD) & HF Regional Sign Subsets** | Computer-vision benchmark + HF subsets | Teaches LoRA heads regional highway shields, speed signs, and municipal typography | **`north-america`**, **`west-central-eu`**, **`east-eu-cis`** |
| **`yuiseki/wikipedia-geotagged` & `yuiseki/wikivoyage-geotagged`** | HF Dataset (`CC-BY-SA 4.0`) | Landmarks, local architecture notes, & geographic descriptions | **`south-asia`**, **`mena-africa`**, **`latam`** |
| **OpenStreetMap Reverse-Geocoding (`highway`, `ref`, `addr:postcode`, `admin_level=4/6`)** | `ODbL` | Grounds teacher CoT generation in verified road/postal metadata to prevent hallucinated text | All 8 regional teacher traces |

---

## Execution Phases & Checklists

### Phase 0 — A/B Evaluation Harness & Gate-0 (`0.8B` vs `2B`) Feasibility Check
*Must run first so all downstream work targets a proven base checkpoint and an honest A/B benchmark.*

- [x] **0.1 Build Standardized Regional A/B Eval Splits (`scripts/eval/build_regional_eval.py`):**
  - Generated frozen, leakage-free regional eval splits (`80` images per macro-region = `640` total across all 8 packs: `384` GeoSeek fresh + `128` OSV-5M test + `128` MP16-Reason outdoor, disjoint from `GeoSeek_Val` train & `eval_50` with `>= 1.0 km` verified separation) + frozen `eval_50` (`50` imgs), pushed to `kolenyo/autobolt-v4-eval`.
  - Created `scripts/common/geo_utils.py` and `scripts/eval/eval_regional_ab.py` to evaluate **`base` vs `base + pack`** (PEFT dir or packed `.lora.f16.bin`) side-by-side across `locked`, `adversarial`, and `unconstrained` modes (reporting `countryAccPct`, `regionOrCityHitPct`, `coordsParsedPct`, `medianErrorKm`, `within50KmPct`, `within200KmPct`, and `adversarialRejectionAccPct`).
- [x] **0.2 Baseline `Qwen3.5-0.8B` Gate-0 Pilot (`scripts/train/train_v4_pilot_08b.py`):**
  - Distilled `Qwen/Qwen3.5-0.8B` on the 600 completed `GeoAgent-7B` CoT traces + 120 `GeoSeek_Val` GRPO images, then evaluated on `eval_50` and `east-asia` regional A/B (`80` imgs).
  - **Observed `Qwen3.5-0.8B` Gate-0 Results (`85.2 min` on T4):**
    - `eval_50` Unconstrained: **`12.0%`** country (`100.0%` parsed, `1971.0 km` median) — **below `>= 22%` floor**
    - `eval_50` Region-Locked: **`12.0%`** hit (`88.0%` parsed, `271.0 km` median) — **below `>= 20%` hit / `<= 250 km` / `>= 95%` parsed floors**
    - `east-asia` `r=16` LoRA A/B (`80` imgs): Locked hit **`8.8% -> 36.2%` (`+27.4 pts`)**, median **`911.6 -> 121.2 km` (`-790.4 km`)**; Adversarial hit **`35.0% -> 85.0%` (`+50.0 pts`)**, rejection **`47.2% -> 77.8%` (`+30.6 pts`)**.
- [x] **Verification Gate 0 (Go / No-Go — Option A `Qwen/Qwen3-VL-2B-Instruct` LOCKED):**
  - `Qwen3.5-0.8B` failed `eval_50` base floors (`floorPass: false`).
  - **Option A (`Qwen/Qwen3-VL-2B-Instruct`, `~1.31 GB` Q4F16) Confirmed (`80.9 min` on T4, pilot of 600 SFT + 120 GRPO):**
    - `eval_50` Unconstrained: **`26.0%`** country (`>= 22%`), **`100.0%`** coords parsed (`>= 95%`), **`766.4 km`** median (over **2× better** than `v3`'s `1519.7 km`).
    - `eval_50` Region-Locked: **`98.0%`** country, **`18.0%`** (`9/50`) hit, **`100.0%`** parsed, **`182.9 km`** median (`<= 250 km`).
    - `east-asia` `r=8` LoRA (`180` synthetic pilot): Locked median **`118.4 -> 97.8 km` (`-20.6 km`)**, within 50 km `36.2% -> 40.0%`, within 200 km `52.5% -> 57.5%`; Adversarial hit **`57.5% -> 63.7%` (`+6.2 pts`)**, within 50 km **`55.0% -> 65.0%` (`+10.0 pts`)**, `72.2%` adv rejection. *(Note: `-53.8%` locked `countryAccPct` was caused solely by the pilot script's synthetic locked template omitting `- **Country:**`, which Phase 1.2 `generate_v4_traces.py` preserves.)*
  - **Decision:** Lock **Option A (`Qwen/Qwen3-VL-2B-Instruct`, target `kolenyo/GeoAgent-Qwen3-VL-2B-ONNX`, `r=10` `14.76 MiB` Micro-LoRAs, `< 1.4 GB` Q4F16 base)** for Phases 2–4.

---

### Phase 1 — Multi-Source Regional Dataset & Adversarial CoT Pipeline
*Prepares clean, verified, multi-scale regional datasets (`1,500–3,000` imgs/pack).*

- [x] **1.1 Open Imagery Harvester (`scripts/data/harvest_regional_sources.py`):**
  - Harvested `14,400` curated images (`1,800`/pack across all 8 macro-regions, including `1,148` roadside ROI sign/pole crops) from `osv5m/osv5m`, `globe-project/MP16-Reason`, `ghost233lism/GeoSeek`, Panoramax STAC, and KartaView, filtered with local StreetCLIP Q4 locability scoring and audited for `>= 1.0 km` separation from all `690` eval coordinates; pushed `harvest_v4.json` + `packs/<packId>_images.tar` to `kolenyo/autobolt-v4-data`.
- [x] **1.2 OSM-Grounded Dual-Teacher CoT Synthesis (`scripts/data/generate_v4_traces.py`):**
  - Synthesized `12,400` OSM-grounded CoT traces (`1,550`/pack across all 8 macro-regions: `south-asia`, `mena-africa`, `sea-oceania` on M4 Max MPS; `latam` on Colab T4; `east-asia`, `west-central-eu`, `north-america`, `east-eu-cis` on Kaggle `4× T4`), combining `ghost233lism/GeoAgent`, `LibraTree/GeoVista-RL-6k-7B` (`dtype=float16`, `use_cache=True`, `60`/pack), and `MP16-Reason` CoT in balanced 35% unconstrained/multi-scale + 30% locked + 35% adversarial A/B/C (~40% `wrong_A`/`none_match`).
  - Uploaded all 8 `traces/<packId>.jsonl` files to `kolenyo/autobolt-v4-data`.
- [x] **Verification Gate 1:** All 8 macro-regions verified (`1,550` valid traces/pack = `12,400` total on `kolenyo/autobolt-v4-data/traces/`), minimum coordinate distance `1.003 km` (`>= 1.0 km`) across all `690` eval coordinates (`eval_50` + `regional_eval_v4`).

---

### Phase 2 — Compact `v4` Base Training & Hot-Swappable `r=16` LoRA ONNX Export
*Produces the new compact global model repo (`kolenyo/GeoAgent-Qwen3.5-0.8B-ONNX` or `v4` branch if pivoted).*

- [x] **2.1 Distill & GRPO-Train Compact `v4` Global Base (`scripts/train/train_v4_base.py`):** *(Completed on Colab `v4-worker` T4 with `Qwen/Qwen3-VL-2B-Instruct`, pushed to public `kolenyo/autobolt-v4-base-pt`)*
  - Stage 1 SFT (`3,200` items = `400`/pack) + Stage 2 continuous Haversine GRPO (`320` items = `40`/pack).
  - `eval_50` vs `v3`: **Unconstrained** `20.0%` country / `100.0%` parsed / **`824.4 km` median** (`1.84×` better than `v3`'s `1519.7 km`); **Region-Locked** `100.0%` country / `20.0%` hit / `96.0%` parsed / **`154.4 km` median** (`60.0%` ≤ 200 km, beating `v3`'s `172.4 km` / `58.0%`).
- [x] **2.2 Export Hot-Swappable LoRA-Enabled Q4F16 ONNX Decoder (`scripts/export/export_v4_lora_onnx.py`):** *(Completed via ONNX Graph Surgery on upstream `decoder_model_merged_fp16.onnx`)*
  - Layout Self-Check passed across **`196`** weight matrices (`max_abs=0.000000`), replaced all `196` FP16 decoder matrices, quantized to INT4 `MatMulNBits` (`block_size=32`), and spliced `r=10` `AT_BT` `lora_flat` + `lora_scale` across **`140`** target slots (`7,741,440` FP16 elems = **`14.77 MiB`**).
  - Published public ONNX bundle to **`kolenyo/GeoAgent-Qwen3-VL-2B-ONNX`** (`private=False`).
- [x] **Verification Gate 2:** ORT Gate passed (`Check A1` `scale=0.0` zeros vs randn `max_abs=0.000000 <= 1e-5`; `Check A2` base vs `scale=0.0` real-embed parity `cos=0.9671`, `top1=525==525`; `Check B` `scale=1.0` `max_abs=8.8911 > 0.01`); full Q4F16 base bundle **`1283.8 MB`** (`< 1400 MB` limit).

---

### Phase 3 — Scale & A/B-Verify All 8 Macro-Region Micro-LoRA Packs
*Strictly gated: a pack only ships if `v4 + pack` measurably beats `v4` base. Trainer script `scripts/train/train_v4_regional_lora.py` written & compile-verified.*

- [ ] **3.1 Two-Region Pilot (`west-central-eu` + `north-america`):**
  - Train on `1,500–2,500` multi-source images (including Panoramax / KartaView / MTSD signs) with `r=16` SFT + tight `50–75 km` GRPO.
  - Run `eval_regional_ab.py` (`Base v4` vs `Base v4 + Pack`). Tune LR / KL-beta / crop mix until **both** median km error drops and sub-national hit rises by `>= +5 pts`.
- [ ] **3.2 Fan Out Remaining 6 Macro-Region Packs & Enforce A/B Ship Gate:**
  - [x] `east-asia` (`OSV-5M + GeoSeek + MSLS + MP16-Reason + OSM`) — A/B verified (`42.5% -> 45.0%` hit, `74.8 -> 60.7 km`, adv rejection `+8.3 pts`)
  - [x] `north-america` (`OSV-5M + KartaView + MTSD + GeoSeek`) — A/B verified (`28.7% -> 33.8%` **`+5.1 pts` hit**, `298.8 -> 226.6 km` **`-72.2 km` median**)
  - [ ] `west-central-eu` (`Panoramax + OSV-5M + MTSD + GeoSeek`) — A/B verified beats base
  - [ ] `east-eu-cis` (`OSV-5M + MP16-Reason + MTSD + GeoSeek`) — A/B verified beats base
  - [ ] `latam` (`OSV-5M + KartaView + MP16-Reason + GeoSeek`) — A/B verified beats base
  - [ ] `sea-oceania` (`OSV-5M + KartaView + GeoSeek + MSLS`) — A/B verified beats base
  - [ ] `south-asia` (`OSV-5M + GeoSeek + Wikipedia-geotagged + MP16-Reason`) — A/B verified beats base
  - [ ] `mena-africa` (`OSV-5M + GeoSeek + Panoramax + MP16-Reason`) — A/B verified beats base
- **Wave-1 results (old scorer) — failed gate:** `west-central-eu` (3 tries, ~no change), `east-eu-cis` (`-201 km` but hit flat), `latam` (SFT `+3.7` hit/`-17 km` but adv `-8.3`), `south-asia` (adv `-11.1`, `+38 km`). All recovered binaries in `data/v4_packs_recovered/`.
- **Scorer bug fixed (2026-11-28):** `check_adversarial_success` regex missed the trained rejection phrasing ("**Rejecting** all three candidates", "none of the **provided** candidates"), so packs that learned to reject were scored as failing. Fixed in `eval_regional_ab.py`; trainer now takes `--fresh-base` (re-measures Base under the same scorer), adds an `sft_half` (B×0.5) candidate, and saves raw `<pack>.preds.json`. Wave 2 re-runs all 6 remaining packs with this.
- **Held-out TEST split + bootstrap gate (2026-11-28):** `kolenyo/autobolt-v4-eval/regional_test_v4b.json` — **240/pack (1,920)**, 0 items within 1 km of the 14,400 training images or the 640 dev items (`build_regional_eval.py --out-name regional_test_v4b --exclude ...`). GeoSeek is exhausted, so it is 75% OSV-5M test + 25% MP16 (harder than the 80/pack dev split; compare deltas, not absolutes). Protocol: the 80/pack **dev** split only picks the stage (sft / sft_half / grpo); the **test** split decides shipping via `test_gate`: hit Δ ≥ 0, median-km Δ ≤ 0, at least one 90% paired-bootstrap CI excluding 0, parse ≥ 90%, adversarial rejection ≥ base − 3. `train_v4_regional_lora.py --test-split regional_test_v4b`; already-shipped packs re-checked with `eval_regional_ab.py --eval-file regional_test_v4b.json --lora-bin ...` (`testGatePass`).
- **Wave 3 (in flight):** SFT LR 3.5e-5 → **1.5e-4**, 2 epochs, GRPO LR 5e-5 (LoRA optimum ≈ 10× full-FT LR) for latam, south-asia (Colab L4) and sea-oceania, mena-africa (Colab T4; Kaggle queue stuck at its 2-session cap).
- [x] **3.3 Publish `packs/manifest.json` with A/B Deltas Stored Per Pack:** `scripts/export/build_pack_manifest.py --push` (lists only `shipApproved` packs whose `.bin` exists; re-run after each new pack).
  - Include `baseMedianKm`, `packMedianKm`, `baseHitPct`, `packHitPct`, and `bytes` inside each `<packId>.lora.json`.

---

### Phase 4 — AutoBolt Browser Integration & Live WebGPU Verification

- [x] **4.1 Fix Closed-Loop Prompt Lead Handoff in [App.tsx](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/App.tsx):**
  - Include **both** StreetCLIP's top Admin-1 region lead (e.g., `Nagasaki Prefecture, Japan`) **and** top GeoNames local cities + `GeoCLIP 1.6k Grid` top hotspot inside `contextLeadSummary`, rather than letting GeoNames city priors dominate slot `(A)` alone.
- [x] **4.2 Wire `v4` Compact Base & Regional Packs in [vlm.worker.ts](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/workers/vlm.worker.ts) & [LeadSummary.tsx](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/src/components/LeadSummary.tsx):**
  - Point default fast/compact VLM preset (`geoagent-v4` -> `kolenyo/GeoAgent-Qwen3-VL-2B-ONNX`) and model-namespaced Micro-LoRA loader (`${modelId}:${packId}` cache key), reusing `@huggingface/transformers`'s internal `baseDecoderSession.constructor.create` + `HfTensor` pattern and dynamic `patch_size * merge_size` alignment.
  - Display the pack's verified A/B gain (`+X.X% hit · -Y km` from `packs/manifest.json`) in the Micro-LoRA selector and active result metadata.
- [x] **4.3 Verification Gate 4 (Live Browser Smoke Test + Build):** *(2026-11-28, Chrome WebGPU on M4 Max, `vite preview`)*
  - `pnpm build` 0 errors. Nagasaki + `east-asia`, US sign + `north-america`, EU Panoramax (base): all completed, `0` runtime errors, pack attached (badge shows A/B delta).
  - Speed: base **44–56 tok/s**; with LoRA graph **10.4–10.7 tok/s** (meets `>= 10`). Cause of the 4× gap: the LoRA graph adds ~1,120 per-step ops (282 `Slice` + 281 `Reshape` + 281 `MatMul` … on `lora_flat`); making the adapter GPU-resident did not help. **Follow-up:** re-export with pre-split per-slot A/B inputs (or fold slices) to cut dispatch count.
  - No blind `(A)` confirmation, but on Nagasaki both base and `+east-asia` *over-reject* a correct `(A) Nagasaki` (→ Nishinomiya / Matsuyama). US: confirmed `(A)` Ohio (correct state). EU: picked Bruges (true: Germany).
  - `geoagent-v4` now gets the exact trained/eval prompt format (`buildV4TrainedPrompt` in `vlm.worker.ts`); unshipped packs are disabled in the selector.
  - `pnpm build` (`tsc --noEmit && vite build`) passes with `0` errors.
  - Live Chrome WebGPU test on `nagasaki.jpg` (plus 1 European Panoramax / 1 US sign sample) completes generation with `>= 10 tok/s` target on `0.8B`, attaches the regional LoRA pack cleanly (`0` runtime errors), and avoids blind `(A)` confirmation on Nagasaki.

### Phase 5 — Speed & Size Optimizations (2026-11-28, measured in Chrome WebGPU on M4 Max)

| Change | Effect | Where |
| --- | --- | --- |
| **KV cache kept on GPU for the LoRA session** (`preferredOutputLocation: present.* → gpu-buffer`, as transformers.js does for its own sessions) | Hand-built LoRA session was reading back + re-uploading the whole KV cache every token — main cause of the old 4× slowdown | `vlm.worker.ts` |
| **Per-slot LoRA graph** (`lora_At_i` / `lora_B_i` inputs; no Slice/Reshape/Mul; −700 nodes) | Bit-exact vs `lora_flat` graph on ORT CPU (`max|Δlogits| = 0.0`) | `scripts/export/rewrite_lora_graph_inputs.py` |
| **A-projection as `ReduceSum(Unsqueeze(x)·Aᵀ)` instead of `MatMul`** | ORT-web WebGPU `MatMul([1,2048]×[2048,10])` = **141 µs/op** (tiny-N, long-K; padding N, `Gemm(transB)`, `Aᵀ@xᵀ` all 80–240 µs) vs **21 µs** for Mul+ReduceSum; prefill also faster (151 vs 227 µs @ 400 tok) | same script |
| **Adapters uploaded once, GPU-resident** (`Tensor.fromGpuBuffer`) | Re-uploading 280 CPU tensors (15 MB) per step cost ~11 ms/token | `vlm.worker.ts` (`buildSlotFeeds`) |
| **One decoder session** (LoRA graph *is* the default decoder on HF branch `slim`; "no pack" = zero adapters) | No second 968 MB download / no second VRAM copy | HF `kolenyo/GeoAgent-Qwen3-VL-2B-ONNX@slim` |
| **Tied embeddings**: `embed_tokens` replaced by a JS row-gather + int4 dequant of the decoder's `lm_head` bytes (streamed from cache, 212 ms) | **−180 MB** download; cos 0.990–0.997 vs the old int4 embed (same tied matrix, independent rounding); same answers on samples | `createTiedEmbedSession` |

**Net:** decode with a pack **10.4 → 43–46 tok/s**, isolated decode step 50 → 14 ms (base 9.4 ms); download **2,315 MB (with pack) / 1,345 MB → 1,175 MB**; one decoder copy in VRAM.
Microbench note: 8-bit `MatMulNBits` with *constant* weights is the fastest A-projection (14 µs) but is slow when weights are graph inputs (101 µs) — only useful if adapters were baked per pack.

**Not done / next candidates** (from the Nov-2026 research brief): concise-CoT re-distillation (−40–60% output tokens), output-vocab trim (conflicts with tied-embedding gather unless full rows are kept), int2 QAT for middle MLPs (needs QAT run; ORT-web 2-bit support unverified in our build), WebGPU graph capture (needs static KV).

---

## Multi-Agent Handoff & Quick-Resume Guide

### Persisted Hugging Face Artifacts (Safe Across Restarts)
- **Frozen Eval Benchmark (`kolenyo/autobolt-v4-eval`):** `eval_50.json` (`50` imgs), `regional_eval_v4.json` (`640` imgs = `80`/pack across all 8 packs, with `standard` / `wrong_A` / `none_match` adversarial challenges), `eval_v4_images.tar.gz`.
- **Multi-Source Training Imagery & Traces (`kolenyo/autobolt-v4-data`):**
  - `harvest_v4.json` + all 8 `packs/<packId>_images.tar` (`14,400` total images, `1,800`/pack, `>= 1.0 km` from all eval coords).
  - `teacher_traces_600_v4.jsonl` (`600` grounded `GeoAgent-7B` CoT traces for `train_v4_pilot_08b.py` Stage 1 SFT).
  - `traces/<packId>.jsonl` (uploaded per pack by `generate_v4_traces.py`; check HF dataset files before starting a pack so completed packs are skipped).

### Local Workspace Files Created (Compile-Verified)
- [geo_utils.py](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/scripts/common/geo_utils.py) — shared `MACRO_REGIONS`, ISO2 metadata, Haversine, `SpatialGridIndex`, `eval_50` reconstruction, and prompts.
- [build_regional_eval.py](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/scripts/eval/build_regional_eval.py) & [eval_regional_ab.py](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/scripts/eval/eval_regional_ab.py) — Phase 0 frozen A/B eval suite (`--adapter` or `--lora-bin --manifest`).
- [train_v4_pilot_08b.py](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/scripts/train/train_v4_pilot_08b.py) — Phase 0.2 Gate-0 pilot (includes `Qwen3_5` `mm_token_type_ids` M-RoPE fix and 4-bit NF4 teacher fallback on 15 GB T4).
- [harvest_regional_sources.py](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/scripts/data/harvest_regional_sources.py) — Phase 1.1 harvester (complete).
- [generate_v4_traces.py](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/scripts/data/generate_v4_traces.py) — Phase 1.2 OSM-grounded dual-teacher synthesis (`--device mps|cuda`, `.partial.jsonl` incremental resume).
- [train_v4_base.py](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/scripts/train/train_v4_base.py) — Phase 2.1 global SFT + continuous Haversine GRPO + 8-pack base benchmark -> `kolenyo/autobolt-v4-base-pt`.
- [export_v4_lora_onnx.py](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/scripts/export/export_v4_lora_onnx.py) — Phase 2.2 **ONNX Graph Surgery** on upstream `decoder_model_merged_fp16.onnx` -> `MatMulNBits` Q4F16 -> `AT_BT` `lora_flat` + `lora_scale` (`r=16`, `102` slots = `14.16 MiB` on `0.8B`; or `r=8`/`r=10`, `140` slots = `11.81–14.76 MiB` on `2B`), plus Gate 2 ORT checks.
- [train_v4_regional_lora.py](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/scripts/train/train_v4_regional_lora.py) — Phase 3 regional `AT_BT` Micro-LoRA trainer with hard A/B ship gate.

### Operational Notes & Copy-Paste Resume Commands
- **Colab CLI Gotcha:** Use `colab ssh -i /tmp/colab_ed25519 -s <name> -- '<cmd>' </dev/null` instead of `colab exec` (which times out on 30s Jupyter websocket silences). Install `flash-linear-attention` on Colab (`pip install -q flash-linear-attention`) to accelerate `Qwen3.5-0.8B` Gated DeltaNet layers 3–5×. Try `--gpu L4` / `--gpu A100` first; if Colab returns 503/timeout, `--gpu T4` works reliably (account allows 1 active GPU runtime at a time; `572.53` compute units remaining, `0` active).
- **Resume Local M4 Max MPS Trace Synthesis (if `south-asia` / `mena-africa` / `sea-oceania` / `latam` still pending):**
  ```bash
  uv run --with torch --with torchvision --with transformers --with accelerate --with qwen-vl-utils --with huggingface_hub --with pillow \
    python3 -u scripts/data/generate_v4_traces.py --packs south-asia mena-africa sea-oceania latam --max-per-pack 1550 --batch-size 6 --max-new-tokens 160 --device mps --push
  ```
- **Run Gate-0 on Colab (reuses cached `teacher_traces_600_v4.jsonl` automatically):**
  ```bash
  PYTHONPATH=/content/streetclip HF_TOKEN=$(cat /content/.hf_token) python3 -u /content/streetclip/scripts/train/train_v4_pilot_08b.py --model-id Qwen/Qwen3.5-0.8B --n-grpo 120 --east-asia-samples 180
  # If Gate-0 fails on 0.8B, pivot immediately:
  PYTHONPATH=/content/streetclip HF_TOKEN=$(cat /content/.hf_token) python3 -u /content/streetclip/scripts/train/train_v4_pilot_08b.py --model-id Qwen/Qwen3-VL-2B-Instruct --n-grpo 120 --east-asia-samples 180
  ```
- **Phase 1.2 remaining packs -> Phase 2 -> Phase 3:**
  1. `python3 -u scripts/data/generate_v4_traces.py --packs east-asia west-central-eu north-america east-eu-cis --max-per-pack 1550 --push`
  2. `python3 -u scripts/train/train_v4_base.py --model-id <GATE0_MODEL> --push`
  3. `python3 -u scripts/export/export_v4_lora_onnx.py --merged-dir /content/v4_base/merged_v4_base --push`
  4. `python3 -u scripts/train/train_v4_regional_lora.py --pack <pack_id> --push` (start with `west-central-eu` + `north-america`, then remaining 6, then aggregate `packs/manifest.json`), followed by Phase 4 frontend wiring & `pnpm build` + Chrome WebGPU smoke test.

---

## Progress Ledger (For Multi-Agent Handoffs)

| Date | Agent / Run | Milestone | Key Artifact / Metric |
| --- | --- | --- | --- |
| 2026-11-27 | Local | `v4` Roadmap Created (Decision: Option B `Qwen3.5-0.8B` primary + Gate-0 `Qwen3-VL-2B` pivot) | [ROADMAP_V4_COMPACT_HEADS.md](file:///Users/guillen/Documents/apps%20production%20v1/streetclip/ROADMAP_V4_COMPACT_HEADS.md) |
| 2026-11-27 | Local | Phase 0.1: Frozen A/B Eval Splits & Harness (`build_regional_eval.py`, `eval_regional_ab.py`) | `50` `eval_50` + `640` `regional_eval_v4` (`80`/pack, `0` overlaps `<1 km`) pushed to `kolenyo/autobolt-v4-eval` |
| 2026-11-27 | Local | Phase 1.1: Multi-Source Harvester (`harvest_regional_sources.py`) | `14,400` curated imgs (`1,800`/pack, StreetCLIP-filtered, `>=1 km` from eval) pushed to `kolenyo/autobolt-v4-data` |
| 2026-11-27 | Colab T4 (`v4-worker`) | Phase 0.2 Gate-0 (`Qwen3.5-0.8B`) | `east-asia` LoRA A/B strong (`+27.4 pts` hit / `-790.4 km` locked; `+30.6 pts` adv rejection), **but Base `0.8B` failed `eval_50` floor** (`12.0%` country, `12.0%` locked hit, `271.0 km`) → **Pivoting to Option A (`Qwen3-VL-2B`)** |
| 2026-11-27 | Colab T4 (`v4-worker`) | **Verification Gate 0 (`Qwen/Qwen3-VL-2B-Instruct`) LOCKED** | `eval_50` unconst **`26.0%`** country / **`766.4 km`** median (`2×` better than `v3`); locked **`18.0%`** hit / **`182.9 km`** median / **`100%`** parsed; `east-asia` `r=8` `-20.6 km` locked & `+10.0 pts` `<=50 km` adv → **Locked Option A (`~1.31 GB` Q4F16)** |
| 2026-11-27 | Mac + Kaggle `4×T4` + Colab T4 | **Phase 1.2 & Verification Gate 1 PASS** | **`12,400`** OSM-grounded dual-teacher CoT traces (`1,550` × 8 packs) verified & pushed to `kolenyo/autobolt-v4-data/traces/`; min eval distance **`1.003 km`** (`0` leakage across `690` eval coords) |
| 2026-11-28 | Colab T4 (`v4-worker`) | **Phase 2.1 Global `v4` Base Complete** | `3,200` SFT + `320` GRPO (`Qwen/Qwen3-VL-2B-Instruct`) pushed to public `kolenyo/autobolt-v4-base-pt`; `eval_50` locked **`154.4 km` median** (`20.0%` hit, `60.0%` ≤200 km, `100%` country), unconst **`824.4 km`** |
| 2026-11-28 | Mac M4 Max (`128 GB`) | **Phase 2.2 & Verification Gate 2 PASS** | Graph surgery (`196` mats `0.000000` layout diff) -> Q4F16 **`1283.8 MB`** + `r=10` `AT_BT` `140` slots (**`14.77 MiB`**); ORT `scale=0` `0.000000`, `cos=0.9671`, `scale=1` `8.8911` -> published to public `kolenyo/GeoAgent-Qwen3-VL-2B-ONNX` |
| 2026-11-28 | Local | **Phase 4.1 & 4.2 Frontend Wiring** | Wired `geoagent-v4` default, model-namespaced LoRA cache, anti-rubber-stamping prompt & balanced `(A)`/`(B)`/`(C)` leads + A/B delta manifest UI; staged EU/US eval samples; `pnpm build` **`0` errors** |
| _Next_ | Kaggle `4×T4` + Colab `T4` | Phase 3 Regional Micro-LoRA Heads (`r=10`) | Launching 2-region pilot (`west-central-eu` + `north-america` on Kaggle `2×T4`) + `south-asia` on Colab `T4` |
