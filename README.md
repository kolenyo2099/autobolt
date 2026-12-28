# AutoBolt

AutoBolt suggests where an outdoor street photo may have been taken. It runs the StreetCLIP image model in the browser and returns the model's coordinate estimate and five ranked leads on a map, together with the error we measured. The photo never leaves the browser. The only network requests are for the model files (Hugging Face, pinned to one commit) and the ONNX Runtime WebAssembly file (jsDelivr, pinned to 1.31.1).

It is part of the Investigations Lab toolkit and is published at `/autobolt/` on the toolkit site.

## How accurate it is

All figures come from `EXPERIMENT_LOG.md`. They were measured by running this app's own pipeline in a browser (`eval.html`) on a held-out test split of 1,920 photos: 240 from each of eight world regions, taken from the OSV-5M test set and MP16, and kept at least 1 km from all training data.

| Answer (compact 4-bit model, centre framing) | Photos | Median error | Within 200 km |
|---|---|---|---|
| Geocell estimate, which AutoBolt shows first | 1,920 | 477 km | 33.5% |
| Geocell estimate or one of the five leads | 480 | n/a | 56.9% |
| Best-matching city name | 1,920 | 762 km | n/a |

The top country was right for 57.4% of the 1,920 photos. The 8-bit model matches the full-precision model offline (367 km median on the test split, against 439 km for the 4-bit model run the same way); in the browser it was measured only on a 240-photo sample, at 402 km against 498 km for the 4-bit model.

So half of the guesses are more than about 400 to 500 km off. AutoBolt is a way to decide where to start looking, not a way to locate a photo, and the interface says so on every screen.

## What was tried and dropped

The experiment log also covers a Qwen vision-language model and eight regional LoRA packs. The language model made location worse (902 km median against 502 km for the geocell on the same 480 photos), and none of the eight packs passed the held-out test gate. Both have been removed from the app. The OSV-5M baseline engine, GeoCLIP grid scan and regional GeoNames packs were never measured end to end and have been removed too. The experiments remain on the `experiments-2026-11` branch.

## Models and licence

| File | Where it loads from | Size |
|---|---|---|
| `vision_q4.onnx` (default) or `vision_q8.onnx` | `huggingface.co/kolenyo/autobolt-models`, commit `5db26d38877b1db399c73efcf2deb8158ae2700a` | 167 MB or 347 MB |
| `text_q4.onnx` (only for "Test your own labels") | same | 96 MB |
| Geocell head, place and clue labels, tokenizer | this site, `public/models/` | 9 MB |
| ONNX Runtime WebAssembly | `cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1` | 29 MB |

StreetCLIP ([geolocal/StreetCLIP](https://huggingface.co/geolocal/StreetCLIP)) and the geocell head ([Daggerabuse/geoguessr-streetclip-geocells](https://huggingface.co/Daggerabuse/geoguessr-streetclip-geocells), trained on OSV-5M) are both CC BY-NC 4.0, so AutoBolt may only be used non-commercially. Clue tables come from [geo-sleuth](https://github.com/Oldcircle/geo-sleuth) (MIT).

If you change the Hugging Face commit in `src/workers/streetclip.worker.ts`, re-run the evaluation first, because the accuracy figures in the interface (`MODELS` in `src/App.tsx`) describe that exact commit.

## Hosting

The site cannot host files over 25 MiB, so the `.onnx` files load from Hugging Face and the 27 MiB WebAssembly file from jsDelivr. ONNX Runtime runs single-threaded, so the page does not need `SharedArrayBuffer` or COOP/COEP headers. WebGPU does the work where the browser offers it; otherwise the model runs on the processor, which is much slower.

## Development

```bash
pnpm install
pnpm dev          # http://localhost:5173
pnpm typecheck
pnpm build        # writes the site to ../autobolt (do not commit dist/)
```

`eval.html` and `src/evalHarness.ts` are a dev-only harness that runs the app's pipeline over the test split in `data/eval_v4b/` and saves results for `scripts/eval/score_e2e.py`. They are not part of the build. The Python scripts in `scripts/` rebuild the quantized models, the geocell head and the label embeddings; see each script's header.

## The example

"Learn it step by step" opens `../learn/?autobolt`, which shows this page with `?learn` and leads through one photo: the damaged children's dental clinic in Chernihiv, Ukraine, taken on 3 April 2022. It is [Зруйнована дитяча поліклініка у Чернігові](https://commons.wikimedia.org/wiki/File:%D0%97%D1%80%D1%83%D0%B9%D0%BD%D0%BE%D0%B2%D0%B0%D0%BD%D0%B0_%D0%B4%D0%B8%D1%82%D1%8F%D1%87%D0%B0_%D0%BF%D0%BE%D0%BB%D1%96%D0%BA%D0%BB%D1%96%D0%BD%D1%96%D0%BA%D0%B0_%D1%83_%D0%A7%D0%B5%D1%80%D0%BD%D1%96%D0%B3%D0%BE%D0%B2%D1%96.jpg) by Star61, CC BY-SA 4.0, made smaller. The photo itself is in the toolkit (`tools/jepajepa/samples/chernihiv-dental-1.jpg`); `public/samples/clinic.jpg` is the small picture on the first page.

Nobody has to download the model for the example. `public/samples/known.json` holds what the small model made of this photo: the numbers it turned 22 parts of it into, and its answer to the two lines "Ukraine" and "Kazakhstan". Nothing in it is edited. It is used only with `?learn`, and only for exactly this photo, these parts and these lines; everything else goes to the model as usual. The areas, places and countries are worked out from these numbers in the page, so they follow when the areas change.

Record it again when the model changes, with the built page on a local server:

```bash
node scripts/record_example.cjs <the photo in the toolkit> http://localhost:4173/
```

The steps are in the toolkit, in `tools/learn/steps/autobolt.js`. They read the numbers in their texts from this page.
