// Dev-only end-to-end harness (eval.html): runs the app's real StreetCLIP worker and VLM client on the
// held-out test photos so "StreetCLIP alone" vs "StreetCLIP + VLM" can be scored offline
// (scripts/eval/score_e2e.py). Not part of the production build (vite builds index.html only).
import { StreetClipClient } from './engine/client';
import { buildContextLeadSummary } from './engine/leadSummary';
import { extractVlmImageRgb, preprocessCenterCrop, preprocessMultiCrop } from './engine/preprocess';
import type { AnalysisMode, EngineSource, LoraPackSelection, VlmModelId } from './engine/types';
import { VlmClient } from './engine/vlmClient';

interface Item { id: string; packId: string; image_rel: string }
type Rec = Record<string, unknown>;

const state = { running: false, done: 0, total: 0, error: '', key: '' };
const results: Record<string, Rec[]> = {};
let sc: { client: StreetClipClient; engine: EngineSource } | null = null;
let vc: VlmClient | null = null;

async function loadItems(perPack: number, split: string): Promise<Item[]> {
  const all = (await (await fetch(`/data/eval_v4b/${split}.json`)).json()) as Item[];
  const seen: Record<string, number> = {};
  return all.filter((x) => (seen[x.packId] = (seen[x.packId] ?? 0) + 1) <= perPack);
}

async function streetclip(engine: EngineSource) {
  if (!sc || sc.engine !== engine) {
    const client = new StreetClipClient();
    await client.init(engine, 'auto');
    sc = { client, engine };
  }
  return sc.client;
}

async function run(opts: {
  key: string; perPack?: number; split?: string; engine?: EngineSource; mode?: AnalysisMode;
  vlm?: VlmModelId | null; loraPack?: LoraPackSelection;
}) {
  const { key, perPack = 240, split = 'regional_test_v4b', engine = 'local-q4', mode = 'center', vlm = null, loraPack = 'none' } = opts;
  Object.assign(state, { running: true, done: 0, total: 0, error: '', key });
  results[key] = [];
  try {
    const items = await loadItems(perPack, split);
    state.total = items.length;
    const client = await streetclip(engine);
    for (const it of items) {
      const bmp = await createImageBitmap(await (await fetch(`/data/eval_v4b/${it.image_rel}`)).blob());
      const needs224 = engine === 'osv5m-q4' || engine === 'dual-q4';
      const crop = (s: number) => (mode === 'multicrop' ? preprocessMultiCrop(bmp, s) : [preprocessCenterCrop(bmp, s)]);
      const a = await client.analyze({ crops336: engine !== 'osv5m-q4' ? crop(336) : undefined, crops224: needs224 ? crop(224) : undefined, mode });
      const r = a.regionsHierarchical[0];
      const c = a.citiesHierarchical[0];
      const rec: Rec = {
        id: it.id,
        country: a.countries[0]?.name, countryProb: a.countries[0]?.prob,
        region: r ? { name: r.name, country: r.countryName, lat: r.lat, lng: r.lng } : null,
        city: c ? { name: c.name, region: c.region, country: c.countryName, lat: c.lat, lng: c.lng } : null,
        geocell: a.geocell ? { lat: a.geocell.lat, lng: a.geocell.lng, spreadKm: a.geocell.spreadKm } : null,
      };
      if (vlm) {
        vc ??= new VlmClient();
        const country = a.countries[0];
        const { data, width, height } = extractVlmImageRgb(bmp, null, 448);
        const out = await vc.analyze({
          modelId: vlm, imageData: data, width, height,
          contextLeadSummary: buildContextLeadSummary(a, null),
          loraPack, packCountryHint: country && country.prob >= 0.6 ? country.name : undefined,
        });
        rec.vlmText = out.text;
        rec.vlmPack = out.loraPackId ?? null;
      }
      bmp.close();
      results[key].push(rec);
      state.done++;
      if (state.done % 200 === 0) await save(key);
    }
  } catch (e) {
    state.error = e instanceof Error ? `${e.message}` : String(e);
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
