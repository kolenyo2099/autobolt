# AutoBolt

Give AutoBolt a photo, and it shades the part of the world to search first and lists five places to check. It runs in the browser, on a computer or a phone, and the photo never leaves the device. Every answer says how often it was right on test photos: it is a way to decide where to look, not proof of where a photo was taken.

It is part of the [Investigations Lab](https://kolenyo2099.github.io/investigations_lab/) and is published there under `tools/autobolt/`.

## How accurate it is

| Test photos | Number | First country right | First place off by (half were closer) | One of five places within 200 km | True place inside the "5 / 8 / 9 of 10" areas, % | Size of those areas, million km² |
|---|---|---|---|---|---|---|
| **All outdoor photos** | 2,283 | 67% | 194 km | 76% | 62 / 90 / 97 | 0.062 / 0.78 / 5.2 |
| **All, with the larger model** | 2,283 | 66% | 190 km | 76% | 65 / 91 / 97 | 0.071 / 0.84 / 3.9 |
| Indoor photos | 560 | 15% | 1,992 km | 33% | 42 / 85 / 96 | 0.28 / 4.5 / 17 |
| Travel and everyday photos | 595 | 68% | 210 km | 79% | 70 / 95 / 99 | 0.053 / 0.78 / 5.7 |
| The same, countries in crisis | 278 | 41% | 481 km | 62% | 56 / 84 / 95 | 0.065 / 1.2 / 7.3 |
| Photos taken along roads | 1,000 | 79% | 177 km | 80% | 61 / 93 / 99 | 0.08 / 0.88 / 5.3 |
| The same, countries in crisis | 410 | 52% | 150 km | 70% | 58 / 84 / 93 | 0.035 / 0.47 / 3.5 |
| East Asia | 208 | 81% | 112 km | 83% | 67 / 94 / 99 | 0.051 / 0.47 / 3.3 |
| Eastern Europe, Balkans and Central Asia | 193 | 61% | 350 km | 68% | 52 / 92 / 99 | 0.099 / 1.2 / 6.2 |
| Latin America and Caribbean | 214 | 70% | 264 km | 75% | 64 / 92 / 99 | 0.096 / 1.3 / 7.7 |
| Middle East and Africa | 203 | 70% | 66 km | 84% | 67 / 94 / 99 | 0.028 / 0.4 / 2.9 |
| North America | 198 | 87% | 244 km | 83% | 58 / 94 / 99 | 0.13 / 1.4 / 9.4 |
| South Asia | 204 | 77% | 153 km | 77% | 63 / 90 / 97 | 0.066 / 0.87 / 5.5 |
| Southeast Asia and Oceania | 196 | 83% | 187 km | 83% | 76 / 95 / 99 | 0.081 / 0.97 / 5.6 |
| Western and Central Europe | 179 | 69% | 153 km | 84% | 64 / 96 / 100 | 0.062 / 0.49 / 3.5 |

The photos come from the OpenStreetView-5M test set (along roads, from Mapillary) and from Flickr (MP-16 and its published test set). AutoBolt was not taught with other photos by the same photographers or from the same drives, and the test photos along roads are at least 1 km from every teaching photo of that kind. People go by other names on Wikimedia Commons, so there we could only leave out photos that look like a test photo. The image model itself may have seen some of the Flickr photos, without their positions, because the model it is based on learned from pictures on the web. Half of the test photos set how much has to be shaded; the numbers above come from the other half. "Countries in crisis" are those listed as `CRISIS` in the source, such as Ukraine, Syria and Sudan.

Against the previous version, which knew only the 5,000 older areas, on all test photos:

| Test photos | Number | Median error before | Now | Country right before | Now | One of five within 200 km before | Now |
|---|---|---|---|---|---|---|---|
| Travel and everyday photos | 1,191 | 347 km | 224 km | 66% | 67% | 70% | 77% |
| The same, countries in crisis | 557 | 2,011 km | 307 km | 18% | 47% | 29% | 64% |
| Photos taken along roads | 2,000 | 432 km | 162 km | 67% | 80% | 58% | 81% |
| The same, countries in crisis | 820 | 903 km | 235 km | 32% | 52% | 46% | 68% |
| Indoor photos | 1,120 | 3,252 km | 1,967 km | 7% | 16% | 15% | 34% |

The countries in crisis differ a lot from each other:

| Country | Test photos | First country right | First place off by (half were closer) | One of five places within 200 km |
|---|---|---|---|---|
| Afghanistan | 69 | 45% | 150 km | 68% |
| Bangladesh | 80 | 70% | 135 km | 79% |
| Burkina Faso | 48 | 77% | 56 km | 81% |
| Central African Republic | 37 | 3% | 688 km | 46% |
| Chad | 38 | 0% | 3,082 km | 18% |
| DR Congo | 52 | 71% | 367 km | 73% |
| Eritrea | 4 | 0% | 3,390 km | 0% |
| Ethiopia | 73 | 71% | 157 km | 81% |
| Haiti | 64 | 55% | 107 km | 69% |
| Iran | 80 | 55% | 797 km | 54% |
| Iraq | 61 | 59% | 112 km | 75% |
| Israel | 80 | 33% | 66 km | 93% |
| Lebanon | 80 | 49% | 83 km | 81% |
| Libya | 48 | 10% | 1,803 km | 15% |
| Mali | 53 | 70% | 158 km | 79% |
| Myanmar | 80 | 63% | 171 km | 75% |
| Nigeria | 53 | 70% | 120 km | 85% |
| Palestine | 79 | 71% | 38 km | 99% |
| Somalia | 16 | 75% | 10 km | 94% |
| South Sudan | 23 | 13% | 2,434 km | 9% |
| Sudan | 37 | 32% | 3,102 km | 46% |
| Syria | 41 | 54% | 68 km | 88% |
| Ukraine | 49 | 33% | 580 km | 45% |
| Venezuela | 80 | 33% | 1,897 km | 46% |
| Yemen | 52 | 21% | 2,207 km | 23% |

`EXPERIMENT_LOG.md` has everything that was tried, including what did not help.

## How it works

1. StreetCLIP, an image model, turns the largest square in the middle of the photo into 768 numbers.
2. A small network compares them with 11,962 new areas, taught on 190,029 photos with known places, and with the 5,000 older areas. It also learned how far to trust the older ones for each photo. While it was taught, the photos of a country together counted as much as the square root of its population, and twice that in countries in crisis.
3. The result is one spread of weight over the world. The shaded search area, the five places and the countries all come from it, so they cannot disagree.
4. How much of the weight has to be shaded was set on test photos: the "8 of 10" area is as large as it had to be to hold the true place for 8 of 10 of them, in countries in crisis too.

A person can narrow the result with a country, with a clue such as the side of the road or a phone code, or by letting the model look at another part of the photo.

## Limits

- Fewer than 100 of the photos it learned from were taken in each of these 17 countries and territories, so expect less there: American Samoa, Anguilla, British Indian Ocean Territory, Burundi, Comoros, Congo, Equatorial Guinea, Marshall Islands, Montserrat, Nauru, Norfolk Island, Saint Helena, Saint Martin, Saint Pierre and Miquelon, South Georgia and South Sandwich Islands, Wallis and Futuna, Western Sahara.
- It learned mostly from travel photos and from photos taken along roads. Indoor photos are much harder. Close-ups, aerial views, night scenes and screenshots were not tested.
- It does not read signs and has no idea when a photo was taken.
- Crimea is counted as part of Ukraine.

## What it downloads

| File | From | Size |
|---|---|---|
| The image model, `vision_q4.onnx`, or the larger `vision_q8.onnx` if chosen | Hugging Face, `kolenyo/autobolt-models`, one fixed commit | 167 MB or 347 MB |
| `text_q4.onnx`, only for comparing a photo with your own words | same | 96 MB |
| ONNX Runtime WebAssembly 1.31.1 | jsDelivr | 29 MB |
| Areas, map and towns | this site | about 14 MB |

The models are kept in the browser after the first visit. Nothing else is contacted, except when someone follows a link to OpenStreetMap.

## Sources and licences

| Part | Source | Licence |
|---|---|---|
| Image and text model (StreetCLIP) | [geolocal/StreetCLIP](https://huggingface.co/geolocal/StreetCLIP) by Haas, Alberti and Skreta | CC BY-NC 4.0 |
| Weights of the 5,000 older areas | [Daggerabuse/geoguessr-streetclip-geocells](https://huggingface.co/Daggerabuse/geoguessr-streetclip-geocells) | CC BY-NC 4.0 |
| Weights of the 11,962 new areas | taught for AutoBolt on StreetCLIP's output, starting from the older areas | CC BY-NC 4.0 |
| Places of all areas | worked out from [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) (Mapillary), MP-16, a part of [YFCC100M](https://www.multimediacommons.org/) (Flickr) and [Wikimedia Commons](https://commons.wikimedia.org/) | CC BY-SA 4.0 |
| Towns | [GeoNames](https://www.geonames.org/) | CC BY 4.0 |
| Borders, provinces and populations | Natural Earth | public domain |
| Clue tables | [geo-sleuth](https://github.com/Oldcircle/geo-sleuth) | MIT |

AutoBolt is therefore for non-commercial use only. The weights and the places are kept in separate files because their licences differ. The author of the older areas asks that they are not used to locate private persons, and so do we.

## Working on it

```bash
npm install
npm run dev
npm test          # the sums, against the ones of the training script
npm run build     # writes dist/, which goes into tools/autobolt/ of the toolkit
```

WebGPU does the work where the browser offers it. Otherwise the processor does, which takes about 20 seconds per photo. ONNX Runtime uses one thread, so the page needs no special headers.

### Teaching the areas again

```bash
python scripts/areas/teach.py --work ~/autobolt-areas        # chooses, reads and teaches; a graphics chip helps
python scripts/areas/commons.py --work ~/autobolt-areas      # in a second window while teach.py reads: more photos from countries in crisis
python scripts/areas/pack.py ~/autobolt-areas ne_10m_admin_1_states_provinces.geojson out
node --experimental-strip-types scripts/areas/calibrate.mjs out --write
```

`teach.py` fetches public photos, keeps only their 768 numbers, and names what it needs at the top. `commons.py` does the same with Wikimedia Commons, slowly, because Wikimedia allows programs without an account ten questions a minute. `calibrate.mjs` uses the page's own code, decides how much has to be shaded, and writes the numbers shown on the page. If the model file changes, all three have to run again. `scripts/prepare_models.py` makes the compressed model files, and `scripts/areas/older.py` packs the older areas.

## The example

"Learn it step by step" opens `../learn/?autobolt`, which shows this page with `?learn` and leads through one photo: the damaged children's dental clinic in Chernihiv, Ukraine, taken on 3 April 2022. It is [Зруйнована дитяча поліклініка у Чернігові](https://commons.wikimedia.org/wiki/File:%D0%97%D1%80%D1%83%D0%B9%D0%BD%D0%BE%D0%B2%D0%B0%D0%BD%D0%B0_%D0%B4%D0%B8%D1%82%D1%8F%D1%87%D0%B0_%D0%BF%D0%BE%D0%BB%D1%96%D0%BA%D0%BB%D1%96%D0%BD%D1%96%D0%BA%D0%B0_%D1%83_%D0%A7%D0%B5%D1%80%D0%BD%D1%96%D0%B3%D0%BE%D0%B2%D1%96.jpg) by Star61, CC BY-SA 4.0, made smaller. The photo itself is in the toolkit (`tools/jepajepa/samples/chernihiv-dental-1.jpg`); `public/samples/clinic.jpg` is the small picture on the first page.

The areas were not taught with this photo or with others of the same clinic, and `commons.py` leaves them out. For the areas of 28 December 2026 the teaching photo most like it has a similarity of 0.84; for a test photo that is usually about 0.90. AutoBolt does better on this photo than on most from Ukraine, so the example also gives the number for that country from the table on the first page.

Nobody has to download the model for the example. `public/samples/known.json` holds what the small model made of this photo: the numbers it turned 22 parts of it into, and its answer to the two lines "Ukraine" and "Kazakhstan". Nothing in it is edited. It is used only with `?learn`, and only for exactly this photo, these parts and these lines; everything else goes to the model as usual. The areas, places and countries are worked out from these numbers in the page, so they follow when the areas change.

Record it again when the model changes, with the built page on a local server:

```bash
node scripts/record_example.cjs <the photo in the toolkit> http://localhost:4173/
```

The steps are in the toolkit, in `tools/learn/steps/autobolt.js`. They read the numbers in their texts from this page.

## Credits

Made by Guillen Torres with Claude. The sources are listed above.
