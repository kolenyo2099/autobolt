// Dev-only end-to-end harness (eval.html): runs the app's real StreetCLIP worker on the held-out test photos so the
// geocell answer can be scored offline with scripts/eval/score_e2e.py. This is how the accuracy figures shown in the
// app were measured. Not part of the production build (vite builds index.html only).
// Needs the test split in data/eval_v4b/ and `pnpm dev`; results are saved to data/eval_runs/<key>.json.
import { StreetClipClient } from './engine/client';
import { preprocessCenterCrop, preprocessMultiCrop } from './engine/preprocess';
import type { AnalysisMode, VisionPrecision } from './engine/types';

interface Item { id: string; packId: string; image_rel: string }
type Rec = Record<string, unknown>;

const state = { running: false, done: 0, total: 0, error: '', key: '' };
const results: Record<string, Rec[]> = {};
let sc: { client: StreetClipClient; precision: VisionPrecision } | null = null;

async function loadItems(perPack: number, split: string): Promise<Item[]> {
  const all = (await (await fetch(`/data/eval_v4b/${split}.json`)).json()) as Item[];
  const seen: Record<string, number> = {};
  return all.filter((x) => (seen[x.packId] = (seen[x.packId] ?? 0) + 1) <= perPack);
}

async function streetclip(precision: VisionPrecision) {
  if (!sc || sc.precision !== precision) {
    sc?.client.dispose();
    const client = new StreetClipClient();
    await client.init('auto', precision);
    sc = { client, precision };
  }
  return sc.client;
}

async function run(opts: { key: string; perPack?: number; split?: string; precision?: VisionPrecision; mode?: AnalysisMode }) {
  const { key, perPack = 240, split = 'regional_test_v4b', precision = 'q4', mode = 'center' } = opts;
  Object.assign(state, { running: true, done: 0, total: 0, error: '', key });
  results[key] = [];
  try {
    const items = await loadItems(perPack, split);
    state.total = items.length;
    const client = await streetclip(precision);
    for (const it of items) {
      const bmp = await createImageBitmap(await (await fetch(`/data/eval_v4b/${it.image_rel}`)).blob());
      const crops336 = mode === 'multicrop' ? preprocessMultiCrop(bmp, 336) : [preprocessCenterCrop(bmp, 336)];
      const a = await client.analyze({ crops336, mode });
      const r = a.regionsHierarchical[0];
      const c = a.citiesHierarchical[0];
      results[key].push({
        id: it.id,
        country: a.countries[0]?.name, countryProb: a.countries[0]?.prob,
        region: r ? { name: r.name, country: r.countryName, lat: r.lat, lng: r.lng } : null,
        city: c ? { name: c.name, region: c.region, country: c.countryName, lat: c.lat, lng: c.lng } : null,
        geocell: a.geocell ? { lat: a.geocell.lat, lng: a.geocell.lng, spreadKm: a.geocell.spreadKm } : null,
        hotspots: a.geocell?.hotspots.map((h) => ({ lat: h.lat, lng: h.lng })) ?? [],
      });
      bmp.close();
      state.done++;
      if (state.done % 200 === 0) await save(key);
    }
  } catch (e) {
    state.error = e instanceof Error ? e.message : String(e);
  } finally {
    await save(key);
    state.running = false;
  }
}

async function save(key: string): Promise<string> {
  return (await fetch(`/__eval_dump?key=${key}`, { method: 'POST', body: JSON.stringify(results[key] ?? []) })).text();
}

Object.assign(window, {
  evalRun: (opts: Parameters<typeof run>[0]) => { void run(opts); return 'started'; },
  evalState: () => ({ ...state }),
  evalSlice: (key: string, start: number, n: number) => JSON.stringify(results[key]?.slice(start, start + n) ?? []),
  evalSave: save,
});
document.getElementById('log')!.textContent += '\nready';
