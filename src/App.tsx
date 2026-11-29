import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { About } from './components/About';
import { ClueBoard } from './components/ClueBoard';
import { PhotoStage } from './components/PhotoStage';
import { WorldMap } from './components/WorldMap';
import { StreetClipClient } from './engine/client';
import { applyEvidenceToResult } from './engine/evidenceBoard';
import { extractImageExif, haversineDistanceKm } from './engine/exif';
import {
  flipBitmapHorizontal,
  generateEdgeCornerCrops,
  preprocessCenterCrop,
  preprocessMultiCrop,
  preprocessRoiCrop,
} from './engine/preprocess';
import type {
  ActiveBackend,
  AnalysisMode,
  AnalysisResult,
  CustomProbeResult,
  EvidenceEntry,
  ExifMetadata,
  LoadProgress,
  RegionFilter,
  RoiRect,
  SamplePhoto,
  VisionPrecision,
} from './engine/types';
import { downloadEvidenceSheetPng } from './utils/evidenceSheet';
import { buildMarkdownBrief, downloadJsonBrief } from './utils/exportBrief';

// Measured accuracy, from EXPERIMENT_LOG.md (browser pipeline, held-out test photos). Update both together.
const MODELS: Record<VisionPrecision, { name: string; mb: number; median: number; measured: string; trade: string }> = {
  q4: {
    name: 'Compact',
    mb: 167,
    median: 477,
    measured: 'On our 1,920 test photos, half of the guesses were more than 477 km from the true location.',
    trade: 'A 167 MB download, measured on 1,920 test photos.',
  },
  q8: {
    name: 'More accurate',
    mb: 347,
    median: 402,
    measured: 'On a sample of 240 test photos, half of the guesses were more than 402 km from the true location.',
    trade:
      'A 347 MB download that matches the full-size model. On a 240-photo sample its median error was 402 km, against 498 km for the compact model.',
  },
};

const PRECISION_KEY = 'autobolt.visionPrecision';
function savedPrecision(): VisionPrecision {
  try {
    return localStorage.getItem(PRECISION_KEY) === 'q8' ? 'q8' : 'q4';
  } catch {
    return 'q4';
  }
}

type Screen = 'import' | 'check' | 'leads';
type ModelStatus = 'idle' | 'loading' | 'ready' | 'error';

const MODE_HINT: Record<AnalysisMode, string> = {
  center: 'The model looks at the largest square in the middle of the photo, as in the accuracy test.',
  multicrop: 'The model looks at three squares across the width and averages them, which suits wide photos and panoramas.',
  roi: 'Drag across the photo to draw a box around a sign, a building or another detail; the model then looks only inside it.',
};

const mb = (bytes: number) => `${Math.round(bytes / 1e6)} MB`;
const coord = (lat: number, lng: number) => `${lat.toFixed(4)}, ${lng.toFixed(4)}`;
const pct = (p: number) => `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;
const geolocatorHref = (lat: number, lng: number) => `../geolocator/#${lat.toFixed(5)},${lng.toFixed(5)}`;
const osmHref = (lat: number, lng: number) =>
  `https://www.openstreetmap.org/?mlat=${lat.toFixed(5)}&mlon=${lng.toFixed(5)}#map=9/${lat.toFixed(4)}/${lng.toFixed(4)}`;

function buildCrops(bitmap: ImageBitmap, mode: AnalysisMode, roi: RoiRect): Float32Array[] {
  if (mode === 'multicrop') return preprocessMultiCrop(bitmap, 336);
  if (mode === 'roi') return [preprocessRoiCrop(bitmap, roi, 336)];
  return [preprocessCenterCrop(bitmap, 336)];
}

export function App() {
  const clientRef = useRef<StreetClipClient | null>(null);
  const mapSvgRef = useRef<SVGSVGElement | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const objectUrlRef = useRef<string | null>(null);

  const [screen, setScreen] = useState<Screen>('import');
  const [samples, setSamples] = useState<SamplePhoto[]>([]);
  const [dragOver, setDragOver] = useState(false);

  const [precision, setPrecision] = useState<VisionPrecision>(savedPrecision);
  const [loadedPrecision, setLoadedPrecision] = useState<VisionPrecision | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus>('idle');
  const [progress, setProgress] = useState<LoadProgress | null>(null);
  const [backend, setBackend] = useState<ActiveBackend>('unknown');
  const [error, setError] = useState<string | null>(null);

  const [photo, setPhoto] = useState<{ url: string; name: string; bitmap: ImageBitmap } | null>(null);
  const [flipped, setFlipped] = useState<ImageBitmap | null>(null);
  const [mirrored, setMirrored] = useState(false);
  const [exif, setExif] = useState<ExifMetadata | null>(null);
  const [gpsRevealed, setGpsRevealed] = useState(false);

  const [mode, setMode] = useState<AnalysisMode>('center');
  const [roi, setRoi] = useState<RoiRect>({ x: 0.25, y: 0.25, w: 0.5, h: 0.5 });
  const [analyzing, setAnalyzing] = useState(false);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [countryFilter, setCountryFilter] = useState('');
  const [evidence, setEvidence] = useState<EvidenceEntry[]>([]);
  const [selectedCountry, setSelectedCountry] = useState<string | null>(null);
  const [activeLead, setActiveLead] = useState<number | null>(null);
  const [focusTarget, setFocusTarget] = useState<{ points: Array<{ lat: number; lng: number }>; seq: number } | null>(null);

  const [probeText, setProbeText] = useState('');
  const [probeTemplate, setProbeTemplate] = useState(true);
  const [probeBusy, setProbeBusy] = useState(false);
  const [probeMsg, setProbeMsg] = useState<string | null>(null);
  const [probeResult, setProbeResult] = useState<CustomProbeResult | null>(null);
  const [copied, setCopied] = useState(false);

  const model = MODELS[loadedPrecision ?? precision];

  useEffect(() => {
    const client = new StreetClipClient();
    clientRef.current = client;
    const unsub = client.onProgress((p) => (p.stage === 'text' ? setProbeMsg(p.message) : setProgress(p)));
    fetch('samples/manifest.json')
      .then((r) => (r.ok ? r.json() : []))
      .then((data: SamplePhoto[]) => setSamples(Array.isArray(data) ? data : []))
      .catch(() => {});
    return () => {
      unsub();
      client.dispose();
      clientRef.current = null;
    };
  }, []);

  const loadModel = useCallback(async (p: VisionPrecision) => {
    const client = clientRef.current;
    if (!client) return;
    setModelStatus('loading');
    setError(null);
    setProgress(null);
    try {
      const res = await client.init('auto', p);
      setBackend(res.backend);
      setLoadedPrecision(p);
      setModelStatus('ready');
    } catch (err) {
      setModelStatus('error');
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const filter = useMemo<RegionFilter | undefined>(() => {
    const c = result?.countries.find((x) => x.code === countryFilter);
    return countryFilter ? { countryCode: countryFilter, regionName: c?.name ?? countryFilter } : undefined;
  }, [countryFilter, result]);

  const activeBitmap = mirrored && flipped ? flipped : photo?.bitmap ?? null;

  const analyze = useCallback(
    async (bmp: ImageBitmap, m: AnalysisMode, box: RoiRect, f?: RegionFilter) => {
      const client = clientRef.current;
      if (!client) return;
      setAnalyzing(true);
      setError(null);
      try {
        const res = await client.analyze({ crops336: buildCrops(bmp, m, box), mode: m, regionFilter: f });
        setResult(res);
        setBackend(res.backend);
        setActiveLead(null);
        setProbeResult(null);
        if (res.geocell) setFocusTarget({ points: [res.geocell, ...res.geocell.hotspots.slice(0, 2)], seq: Date.now() });
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setAnalyzing(false);
      }
    },
    [],
  );

  // Analyse as soon as both the photo and the model are ready.
  useEffect(() => {
    if (modelStatus === 'ready' && activeBitmap && !result && !analyzing && !error) void analyze(activeBitmap, mode, roi, filter);
  }, [modelStatus, activeBitmap, result, analyzing, error, analyze, mode, roi, filter]);

  const loadBlob = useCallback(
    async (blob: Blob, name: string) => {
      let bitmap: ImageBitmap;
      try {
        bitmap = await createImageBitmap(blob);
      } catch {
        setError(`${name} could not be read as an image. Try a JPEG, PNG or WebP file.`);
        return;
      }
      const meta = await extractImageExif(blob);
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = URL.createObjectURL(blob);
      setPhoto((prev) => {
        prev?.bitmap.close();
        return { url: objectUrlRef.current!, name, bitmap };
      });
      setFlipped((prev) => {
        prev?.close();
        return null;
      });
      setMirrored(false);
      setExif(meta);
      setGpsRevealed(false);
      setEvidence([]);
      setCountryFilter('');
      setSelectedCountry(null);
      setMode('center');
      setResult(null);
      setError(null);
      setScreen('check');
      if (modelStatus === 'idle' || modelStatus === 'error') void loadModel(precision);
    },
    [modelStatus, loadModel, precision],
  );

  const pickFile = (files: FileList | null) => {
    const f = files?.[0];
    if (f) void loadBlob(f, f.name);
  };

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      for (const item of e.clipboardData?.items ?? []) {
        const f = item.type.startsWith('image/') ? item.getAsFile() : null;
        if (f) {
          void loadBlob(f, f.name || 'Pasted image');
          return;
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [loadBlob]);

  const loadSample = async (s: SamplePhoto) => {
    const r = await fetch(s.url);
    if (r.ok) await loadBlob(await r.blob(), s.title);
  };

  const rerun = (next: { mode?: AnalysisMode; roi?: RoiRect; bitmap?: ImageBitmap }) => {
    const bmp = next.bitmap ?? activeBitmap;
    if (bmp && modelStatus === 'ready') void analyze(bmp, next.mode ?? mode, next.roi ?? roi, filter);
  };

  const changeMode = (m: AnalysisMode) => {
    setMode(m);
    if (m !== 'roi') rerun({ mode: m });
  };

  const toggleMirror = async () => {
    if (!photo) return;
    const next = !mirrored;
    let bmp = photo.bitmap;
    if (next) {
      bmp = flipped ?? (await flipBitmapHorizontal(photo.bitmap));
      if (!flipped) setFlipped(bmp);
    }
    setMirrored(next);
    rerun({ bitmap: bmp });
  };

  const changeCountry = async (code: string) => {
    setCountryFilter(code);
    setSelectedCountry(code || null);
    const c = result?.countries.find((x) => x.code === code);
    try {
      const res = await clientRef.current!.rescore(code ? { countryCode: code, regionName: c?.name ?? code } : undefined);
      setResult(res);
      setActiveLead(null);
      if (res.geocell) setFocusTarget({ points: [res.geocell, ...res.geocell.hotspots.slice(0, 2)], seq: Date.now() });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const changePrecision = async (p: VisionPrecision) => {
    setPrecision(p);
    try {
      localStorage.setItem(PRECISION_KEY, p);
    } catch {
      /* private mode: the choice is not remembered */
    }
    if (modelStatus === 'idle') return;
    await loadModel(p);
    setResult(null); // re-analyse with the new model
  };

  const runProbe = async () => {
    const labels = probeText.split('\n').map((l) => l.trim()).filter(Boolean).slice(0, 40);
    if (!result || labels.length < 2) return;
    setProbeBusy(true);
    setProbeMsg('Preparing the text model');
    try {
      setProbeResult(await clientRef.current!.customProbe(result.imageEmbed, labels, probeTemplate));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setProbeBusy(false);
      setProbeMsg(null);
    }
  };

  const edgeCrops = useMemo(
    () => (mode === 'roi' && activeBitmap ? generateEdgeCornerCrops(activeBitmap) : []),
    [mode, activeBitmap],
  );

  const effective = useMemo(() => (result ? applyEvidenceToResult(result, evidence) : null), [result, evidence]);
  const g = effective?.geocell;
  const leadsReady = Boolean(effective) && !analyzing;
  const gpsKm = gpsRevealed && exif?.gps && g ? haversineDistanceKm(exif.gps.lat, exif.gps.lng, g.lat, g.lng) : null;

  const caveats: string[] = [];
  const split = effective?.confidence.bimodalWarning;
  if (split)
    caveats.push(
      `The model is split between two areas ${split.separationKm.toLocaleString()} km apart, around ${split.hotspotA} and around ${split.hotspotB}; check both.`,
    );
  if (filter) caveats.push(`The leads are limited to ${filter.regionName}.`);
  if (filter || mode !== 'center')
    caveats.push(
      `The accuracy figures were measured with the centre framing and no country limit, so they do not strictly describe this view.`,
    );

  const selectLead = (i: number) => {
    const h = g?.hotspots[i];
    if (!h) return;
    setActiveLead(i);
    setFocusTarget({ points: [h], seq: Date.now() });
  };

  const copyBrief = async () => {
    if (!effective || !photo) return;
    try {
      await navigator.clipboard.writeText(
        buildMarkdownBrief(effective, photo.name, exif, gpsRevealed, evidence, model.name.toLowerCase(), model.measured),
      );
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setError('The browser did not allow copying to the clipboard. Download the JSON or the sheet instead.');
    }
  };

  /* ---------- screens ---------- */

  const pct100 = progress && progress.totalBytes > 0 ? Math.round((progress.loadedBytes / progress.totalBytes) * 100) : null;

  const modelCheck = (() => {
    if (modelStatus === 'error')
      return { cls: 'bad', text: `The model could not be loaded: ${error}. Check the connection and reload the page.` };
    if (modelStatus === 'ready' && analyzing) return { cls: 'ok', text: 'The model is reading the photo.' };
    if (modelStatus === 'ready' && backend === 'wasm')
      return {
        cls: 'warn',
        text: 'This browser does not offer WebGPU, so the model runs on the processor. That works, but a photo can take a minute or more.',
      };
    if (modelStatus === 'ready') return { cls: 'ok', text: `The ${model.name.toLowerCase()} model is ready and runs on the graphics card (WebGPU).` };
    if (progress?.cached) return { cls: 'ok', text: 'Loading the model from this browser\'s cache.' };
    if (progress && progress.totalBytes > 1 && progress.stage === 'vision')
      return { cls: 'warn', text: `Downloading the model from Hugging Face: ${mb(progress.loadedBytes)} of ${mb(progress.totalBytes)}. This happens once; the browser keeps a copy.` };
    return { cls: 'warn', text: progress?.message ? `${progress.message}.` : 'Starting the model.' };
  })();

  const checks: Array<{ cls: string; text: string }> = [];
  if (photo) {
    const { width: w, height: h } = photo.bitmap;
    const short = Math.min(w, h);
    const ratio = Math.max(w, h) / short;
    checks.push(
      short < 336
        ? { cls: 'warn', text: `The photo is ${w.toLocaleString()} × ${h.toLocaleString()} pixels. Its short side is below the 336 pixels the model looks at, so it is enlarged and fine detail is lost.` }
        : { cls: 'ok', text: `The photo is ${w.toLocaleString()} × ${h.toLocaleString()} pixels, which is enough: the model looks at a 336-pixel square.` },
    );
    if (w / h >= 1.8)
      checks.push({ cls: 'warn', text: `The photo is wide (${ratio.toFixed(1)} to 1), so the centre square misses its sides. On the next screen you can switch the framing to three crops across the width.` });
    if (!exif) checks.push({ cls: 'ok', text: 'The file has no camera metadata (EXIF), which is usual for images saved from the web or social media.' });
    else {
      const cam = [exif.make, exif.model].filter(Boolean).join(' ');
      const when = exif.dateTimeOriginal ? exif.dateTimeOriginal.slice(0, 16).replace('T', ' ') : null;
      checks.push({
        cls: 'ok',
        text: `The file has camera metadata${cam ? ` naming the camera (${cam})` : ''}${when ? `${cam ? ' and' : ''} the capture time (${when})` : ''}.`,
      });
      if (exif.gps)
        checks.push({
          cls: 'warn',
          text: 'The file contains GPS coordinates. They stay hidden while you read the leads, so they do not bias you; you can reveal them afterwards to check the guess.',
        });
    }
    checks.push(modelCheck);
  }

  const nav = (
    <div className="seg" role="group" aria-label="Steps">
      <button type="button" className={screen === 'import' ? 'on' : ''} aria-current={screen === 'import' ? 'step' : undefined} onClick={() => setScreen('import')}>
        Photo
      </button>
      <button type="button" className={screen === 'check' ? 'on' : ''} aria-current={screen === 'check' ? 'step' : undefined} disabled={!photo} onClick={() => setScreen('check')}>
        Check
      </button>
      <button
        type="button"
        className={screen === 'leads' ? 'on' : ''}
        aria-current={screen === 'leads' ? 'step' : undefined}
        disabled={!effective}
        title={effective ? undefined : 'Leads appear once a photo has been analysed'}
        onClick={() => setScreen('leads')}
      >
        Leads
      </button>
    </div>
  );

  return (
    <div className="app">
      <header className="bar">
        <button className="brand" type="button" title="Back to the first screen" onClick={() => setScreen('import')}>
          <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
            <circle cx="10" cy="10" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.6" />
            <path d="M10 1v5M10 14v5M1 10h5M14 10h5" stroke="currentColor" strokeWidth="1.6" />
            <circle cx="10" cy="10" r="1.8" fill="currentColor" />
          </svg>
          <b>Investigations Lab</b>
          <span>AutoBolt</span>
        </button>
        {photo && (
          <div className="hdr-ds">
            <span className="ds-name" title={photo.name}>{photo.name}</span>
          </div>
        )}
        {nav}
        <div className="sp" />
      </header>

      {screen === 'import' && (
        <main
          className="screen wrap"
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            pickFile(e.dataTransfer.files);
          }}
        >
          <div className="imp">
            <div>
              <p className="eyebrow">Investigations Lab · AutoBolt</p>
              <h1>Suggest where a street photo was taken</h1>
              <p className="lede">
                AutoBolt compares an outdoor street photo with what the StreetCLIP model learned from street imagery around
                the world, and returns a ranked list of areas to search, shown on a map. The photo is read in this browser
                and never uploaded. The first time, the browser downloads the model ({model.mb} MB) from Hugging Face and a
                runtime file (29 MB) from the jsDelivr CDN, and keeps a copy; neither server receives your photo.
              </p>
              <p className="note">
                Treat the result as a lead, not a location. {MODELS[precision].measured} Use the leads to decide where to
                look, then confirm the place with other evidence, for example in Geolocator.
              </p>
              <div className={`drop${dragOver ? ' over' : ''}`}>
                <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
                  <rect x="5" y="8" width="24" height="18" rx="2" fill="none" stroke="currentColor" strokeWidth="1.6" />
                  <circle cx="13" cy="15" r="2.5" fill="none" stroke="currentColor" strokeWidth="1.6" />
                  <path d="M7 24l7-6 5 4 4-3 5 5" fill="none" stroke="currentColor" strokeWidth="1.6" />
                </svg>
                <strong>Drop a photo here</strong>
                <span className="muted">or</span>
                <div className="row">
                  <button className="btn pri lg" type="button" onClick={() => fileRef.current?.click()}>
                    Choose a photo
                  </button>
                </div>
                <span className="hint">You can also paste an image with Ctrl+V or Cmd+V. JPEG, PNG and WebP work.</span>
                <input
                  ref={fileRef}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    pickFile(e.target.files);
                    e.currentTarget.value = '';
                  }}
                />
              </div>
              {error && !photo && <p className="imp-msg err">{error}</p>}
              <details className="about">
                <summary>Model: {MODELS[precision].name.toLowerCase()}, {MODELS[precision].mb} MB</summary>
                <div className="seg" role="group" aria-label="Model size" style={{ marginTop: 10 }}>
                  {(['q4', 'q8'] as const).map((p) => (
                    <button key={p} type="button" className={precision === p ? 'on' : ''} onClick={() => void changePrecision(p)}>
                      {MODELS[p].name}
                    </button>
                  ))}
                </div>
                <p className="hint" style={{ marginTop: 6 }}>{MODELS[precision].trade}</p>
              </details>
              <About />
            </div>
            <div className="imp-side">
              <p className="eyebrow">Or try a sample</p>
              {samples.map((s) => (
                <button key={s.id} type="button" className="sample" onClick={() => void loadSample(s)}>
                  <img src={s.url} alt="" loading="lazy" />
                  <strong>{s.title}</strong>
                  <span>{s.subtitle}</span>
                  <span className="go">Use this photo</span>
                </button>
              ))}
            </div>
          </div>
        </main>
      )}

      {screen === 'check' && photo && (
        <main className="screen wrap">
          <div className="rev">
            <div>
              <p className="eyebrow">Check the photo</p>
              <h2>{photo.name}</h2>
              <ul className="checks">
                {checks.map((c, i) => (
                  <li key={i} className={`ck ${c.cls}`}>
                    <span className="ic" aria-hidden="true">{c.cls === 'ok' ? '✓' : c.cls === 'warn' ? '!' : '×'}</span>
                    <span>{c.text}</span>
                  </li>
                ))}
              </ul>
              {modelStatus === 'loading' && pct100 !== null && !progress?.cached && (
                <progress className="progress" max={100} value={pct100} aria-label="Model download" />
              )}
              <p className="note">
                The model learned from outdoor street photos. Indoor scenes, close-ups, aerial views and screenshots are
                outside what it knows, and its leads for them mean little.
              </p>
            </div>
            <div className="rev-side">
              <div className="preview">
                <img src={photo.url} alt={`Preview of ${photo.name}`} />
              </div>
              <button className="btn pri lg" type="button" disabled={!leadsReady} onClick={() => setScreen('leads')}>
                Show the leads
              </button>
              {!leadsReady && <p className="hint">The button turns on once the model has read the photo.</p>}
              {error && modelStatus !== 'error' && <p className="hint err">{error}</p>}
            </div>
          </div>
        </main>
      )}

      {screen === 'leads' && photo && effective && (
        <div className="screen exp">
          <aside className="side" aria-label="Photo and settings">
            <div className="side-h">
              <span className="fsec-h" style={{ margin: 0 }}>Photo</span>
              <button className="lnk" type="button" onClick={() => setScreen('import')}>Use another photo</button>
            </div>
            <PhotoStage
              url={photo.url}
              name={photo.name}
              mirrored={mirrored}
              drawing={mode === 'roi'}
              roi={roi}
              onChangeRoi={setRoi}
              onRoiDone={(box) => rerun({ roi: box })}
            />
            <p className="stage-meta">
              {photo.bitmap.width.toLocaleString()} × {photo.bitmap.height.toLocaleString()} pixels
              {analyzing ? '. Reading the photo.' : ''}
            </p>

            <section className="fsec">
              <h3 className="fsec-h">Framing</h3>
              <div className="seg full" role="group" aria-label="Framing">
                <button type="button" className={mode === 'center' ? 'on' : ''} onClick={() => changeMode('center')}>Centre</button>
                <button type="button" className={mode === 'multicrop' ? 'on' : ''} onClick={() => changeMode('multicrop')}>Wide</button>
                <button type="button" className={mode === 'roi' ? 'on' : ''} onClick={() => changeMode('roi')}>Box</button>
              </div>
              <p className="hint" style={{ marginTop: 6 }}>{MODE_HINT[mode]}</p>
              {mode === 'roi' && (
                <>
                  <p className="hint" style={{ marginTop: 8 }}>Or pick a corner or an edge, where small signs often are:</p>
                  <div className="edges">
                    {edgeCrops.map((c) => (
                      <button
                        key={c.id}
                        type="button"
                        title={c.label}
                        aria-label={`Focus on the ${c.label.toLowerCase()}`}
                        onClick={() => {
                          setRoi(c.roi);
                          rerun({ roi: c.roi });
                        }}
                      >
                        <img src={c.dataUrl} alt="" />
                      </button>
                    ))}
                  </div>
                </>
              )}
              <label className="chk" style={{ marginTop: 6 }}>
                <input type="checkbox" checked={mirrored} onChange={() => void toggleMirror()} />
                Mirror the photo
              </label>
              <p className="hint">Use this when text in the photo reads backwards, as in some reposted videos.</p>
            </section>

            <section className="fsec">
              <h3 className="fsec-h">Country</h3>
              <select aria-label="Limit the leads to one country" value={countryFilter} onChange={(e) => void changeCountry(e.target.value)}>
                <option value="">Any country</option>
                {[...(result?.countries ?? [])]
                  .sort((a, b) => a.name.localeCompare(b.name))
                  .map((c) => (
                    <option key={c.code} value={c.code}>{c.name}</option>
                  ))}
              </select>
              <p className="hint" style={{ marginTop: 6 }}>
                If other evidence already fixes the country, limit the leads to it and they are re-ranked inside it.
              </p>
            </section>

            <section className="fsec">
              <h3 className="fsec-h">Metadata in the file</h3>
              {exif ? (
                <dl className="kv">
                  {(exif.make || exif.model) && (<><dt>Camera</dt><dd>{[exif.make, exif.model].filter(Boolean).join(' ')}</dd></>)}
                  {exif.dateTimeOriginal && (<><dt>Taken</dt><dd className="mono">{exif.dateTimeOriginal.slice(0, 19).replace('T', ' ')}</dd></>)}
                  {exif.focalLength35mm && (<><dt>Lens</dt><dd>{exif.focalLength35mm} mm equivalent, about {Math.round(exif.hfovDeg ?? 0)}° wide</dd></>)}
                  <dt>GPS</dt>
                  <dd className={gpsRevealed ? 'mono' : undefined}>
                    {!exif.gps ? 'None in the file' : gpsRevealed ? coord(exif.gps.lat, exif.gps.lng) : 'Present, hidden for now'}
                  </dd>
                </dl>
              ) : (
                <p className="hint">The file has no camera metadata.</p>
              )}
              {exif?.gps && (
                <button className="btn sm" type="button" style={{ marginTop: 8 }} onClick={() => setGpsRevealed((v) => !v)}>
                  {gpsRevealed ? 'Hide the GPS position' : 'Reveal the GPS position'}
                </button>
              )}
              {gpsKm !== null && (
                <p className="hint" style={{ marginTop: 6 }}>
                  The GPS position in the file is {Math.round(gpsKm).toLocaleString()} km from the model estimate. GPS
                  metadata can be wrong or edited, so it is a check, not proof.
                </p>
              )}
            </section>

            <details className="fsec">
              <summary className="fsec-h">Look up a clue</summary>
              <ClueBoard
                result={result}
                entries={evidence}
                onAdd={(e) => setEvidence((prev) => [...prev, e])}
                onToggle={(id) => setEvidence((prev) => prev.map((e) => (e.id === id ? { ...e, active: !e.active } : e)))}
                onRemove={(id) => setEvidence((prev) => prev.filter((e) => e.id !== id))}
              />
            </details>

            <details className="fsec">
              <summary className="fsec-h">Test your own labels</summary>
              <div className="stack">
                <p className="hint">
                  Write places or descriptions, one per line, and the model ranks how well each matches this photo. The
                  first use downloads a 96 MB text model from Hugging Face. This ranking has not been tested for accuracy.
                </p>
                <textarea rows={5} placeholder={'Lisbon\nPorto\nA street in Brazil'} value={probeText} onChange={(e) => setProbeText(e.target.value)} aria-label="Labels to test, one per line" />
                <label className="chk" style={{ alignSelf: 'auto' }}>
                  <input type="checkbox" checked={probeTemplate} onChange={(e) => setProbeTemplate(e.target.checked)} />
                  Read each line as a place name
                </label>
                <button className="btn sm" type="button" disabled={probeBusy || !result || probeText.split('\n').filter((l) => l.trim()).length < 2} onClick={() => void runProbe()}>
                  {probeBusy ? (probeMsg ?? 'Working') : 'Rank these labels'}
                </button>
                {probeResult && (
                  <div className="bd" style={{ padding: 0 }}>
                    {probeResult.items.map((it) => (
                      <div key={it.label} className="bd-row" style={{ cursor: 'default' }}>
                        <span className="bd-lab"><span className="t">{it.label}</span></span>
                        <span className="bd-track">
                          <span className="bd-bar" style={{ width: `${Math.max(2, it.prob * 100)}%`, background: 'var(--s1)' }} />
                          <span className="bd-val">{pct(it.prob)}</span>
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </details>

            <details className="fsec">
              <summary className="fsec-h">Model</summary>
              <div className="seg full" role="group" aria-label="Model size">
                {(['q4', 'q8'] as const).map((p) => (
                  <button key={p} type="button" className={precision === p ? 'on' : ''} disabled={modelStatus === 'loading'} onClick={() => void changePrecision(p)}>
                    {MODELS[p].name}
                  </button>
                ))}
              </div>
              <p className="hint" style={{ marginTop: 6 }}>{MODELS[precision].trade}</p>
              {modelStatus === 'loading' && <p className="hint">{progress?.message ?? 'Loading'}{pct100 !== null ? ` (${pct100}%)` : ''}.</p>}
              <p className="hint" style={{ marginTop: 6 }}>Running on {backend === 'webgpu' ? 'the graphics card (WebGPU)' : 'the processor (WebAssembly)'}.</p>
              <button
                className="lnk"
                type="button"
                onClick={() => void clientRef.current?.clearCache().then(() => setProgress({ stage: 'ready', message: 'Downloaded models removed from this browser', loadedBytes: 1, totalBytes: 1 }))}
              >
                Remove the downloaded models from this browser
              </button>
            </details>
          </aside>

          <div className="main">
            <div>
              {g ? (
                <p className="headline">
                  The model's estimate is <b>{coord(g.lat, g.lng)}</b>
                  {g.nearestCity && g.distanceToCityKm != null
                    ? `, ${Math.round(g.distanceToCityKm)} km from ${g.nearestCity}, ${g.nearestCountry}, the nearest listed city`
                    : ''}
                  .{' '}
                  {model.measured} Search the ring and the numbered leads, not the point.
                </p>
              ) : (
                <p className="headline">The geocell head did not load, so there is no coordinate estimate for this photo.</p>
              )}
              {caveats.length > 0 && <p className="note">{caveats.join(' ')}</p>}
              {error && <p className="note err">{error}</p>}
            </div>

            <section className="card" aria-labelledby="h-map">
              <div className="card-h">
                <div>
                  <h3 id="h-map">Leads on the map</h3>
                  <p className="sub">The dashed ring has a radius of {model.median} km, the measured median error. Drag to pan and scroll to zoom.</p>
                </div>
              </div>
              <WorldMap
                countries={effective.countries}
                geocell={g}
                ringKm={model.median}
                svgRef={mapSvgRef}
                selectedCountryCode={selectedCountry}
                activeLead={activeLead}
                focusTarget={focusTarget}
                exifGps={gpsRevealed ? exif?.gps ?? null : null}
                onSelectCountry={(code) => setSelectedCountry((prev) => (prev === code ? null : code))}
                onSelectLead={selectLead}
              />
            </section>

            {g && (
              <section className="card" aria-labelledby="h-leads">
                <div className="card-h">
                  <div>
                    <h3 id="h-leads">Ranked leads</h3>
                    <p className="sub">
                      On 480 test photos, the true location was within 200 km of the estimate or one of these five leads 57% of the time. The
                      places named are the nearest of 252 listed cities, for orientation only.
                    </p>
                  </div>
                </div>
                <ol className="leads">
                  {g.hotspots.map((h, i) => (
                    <li key={h.cellId} className={`lead${activeLead === i ? ' on' : ''}`}>
                      <button className="n" type="button" aria-label={`Show lead ${i + 1} on the map`} onClick={() => selectLead(i)}>
                        {i + 1}
                      </button>
                      <div>
                        <div className="t mono">{coord(h.lat, h.lng)}</div>
                        {h.nearestCity && (
                          <div className="s">
                            Nearest listed city: {h.nearestCity}, {h.nearestCountry}
                            {h.distanceToCityKm != null ? `, ${Math.round(h.distanceToCityKm)} km away` : ''}
                          </div>
                        )}
                      </div>
                      <div className="w" title="Share of the model's weight on this cell">{pct(h.prob)}</div>
                      <div className="links">
                        <a className="lnk" href={geolocatorHref(h.lat, h.lng)}>Open in Geolocator</a>
                        <a className="lnk" href={osmHref(h.lat, h.lng)} target="_blank" rel="noopener noreferrer">
                          Open in OpenStreetMap
                        </a>
                      </div>
                    </li>
                  ))}
                </ol>
              </section>
            )}

            <section className="card" aria-labelledby="h-countries">
              <div className="card-h">
                <div>
                  <h3 id="h-countries">Countries</h3>
                  <p className="sub">
                    The top country was right for 57% of test photos.
                    {evidence.some((e) => e.active) ? ' The clues you applied have re-weighted this list.' : ''}
                  </p>
                </div>
              </div>
              <div className="bd">
                {effective.countries.slice(0, 8).map((c) => (
                  <button
                    key={c.code}
                    type="button"
                    className={`bd-row${selectedCountry === c.code ? ' on' : ''}`}
                    aria-pressed={selectedCountry === c.code}
                    onClick={() => setSelectedCountry((prev) => (prev === c.code ? null : c.code))}
                  >
                    <span className="bd-lab"><span className="t">{c.name}</span></span>
                    <span className="bd-track">
                      <span className="bd-bar" style={{ width: `${Math.max(1, (c.prob / effective.countries[0].prob) * 80)}%`, background: 'var(--pri)' }} />
                      <span className="bd-val">{pct(c.prob)}</span>
                    </span>
                  </button>
                ))}
              </div>
            </section>

            <section className="card" aria-labelledby="h-clues">
              <div className="card-h">
                <div>
                  <h3 id="h-clues">What the model sees</h3>
                  <p className="sub">The closest of a fixed set of descriptions for each kind of clue. These have not been tested against the true scene.</p>
                </div>
              </div>
              <div className="clues">
                {effective.visualAxes.map((a) => (
                  <div key={a.id} className="clue">
                    <h4>{a.title}</h4>
                    <p>{a.topItem.label}</p>
                    {a.items[1] && <p>then {a.items[1].label.toLowerCase()}</p>}
                  </div>
                ))}
              </div>
            </section>

            <details className="card">
              <summary className="card-h" style={{ cursor: 'pointer' }}>
                <div>
                  <h3>Named regions and cities</h3>
                  <p className="sub">Less accurate than the leads: half of the best-matching city names were more than 762 km off.</p>
                </div>
              </summary>
              <div className="bd">
                {effective.citiesHierarchical.slice(0, 6).map((c) => (
                  <div key={`${c.countryCode}-${c.name}`} className="bd-row" style={{ cursor: 'default' }}>
                    <span className="bd-lab"><span className="t">{c.name}, {c.countryName}</span></span>
                    <span className="bd-val">{pct(c.hierarchicalProb)}</span>
                  </div>
                ))}
                {effective.regionsHierarchical.slice(0, 4).map((r) => (
                  <div key={`${r.countryCode}-${r.name}`} className="bd-row" style={{ cursor: 'default' }}>
                    <span className="bd-lab"><span className="t">{r.name} (region), {r.countryName}</span></span>
                    <span className="bd-val">{pct(r.hierarchicalProb)}</span>
                  </div>
                ))}
              </div>
            </details>

            <section className="card" aria-labelledby="h-export">
              <div className="card-h">
                <div>
                  <h3 id="h-export">Keep a record</h3>
                  <p className="sub">The brief includes the accuracy sentence, so the leads are not read later as a location.</p>
                </div>
              </div>
              <div className="exp-btns">
                <button className="btn" type="button" onClick={() => void copyBrief()}>{copied ? 'Copied' : 'Copy the brief as text'}</button>
                <button className="btn" type="button" onClick={() => downloadJsonBrief(effective, photo.name, evidence)}>Download JSON</button>
                <button
                  className="btn"
                  type="button"
                  onClick={() =>
                    activeBitmap &&
                    void downloadEvidenceSheetPng({
                      imageBitmap: activeBitmap,
                      imageName: photo.name,
                      mode,
                      roi,
                      mapSvgEl: mapSvgRef.current,
                      result: effective,
                      measured: model.measured,
                    })
                  }
                >
                  Download a sheet (PNG)
                </button>
              </div>
            </section>

            <About />
          </div>
        </div>
      )}
    </div>
  );
}
