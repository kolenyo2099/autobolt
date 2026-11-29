import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { HeaderBar } from './components/HeaderBar';
import { ImageWorkbench } from './components/ImageWorkbench';
import { LeadSummary } from './components/LeadSummary';
import { WorldMap } from './components/WorldMap';
import { LeadDisclosures } from './components/LeadDisclosures';
import { ModelDialog } from './components/ModelDialog';
import { StreetClipClient } from './engine/client';
import { getMacroRegionForCountry } from './engine/macroRegions';
import { VlmClient } from './engine/vlmClient';
import { buildContextLeadSummary } from './engine/leadSummary';
import { extractImageExif } from './engine/exif';
import { applyEvidenceToResult } from './engine/evidenceBoard';
import {
  extractVlmImageRgb,
  flipBitmapHorizontal,
  preprocessCenterCrop,
  preprocessMultiCrop,
  preprocessRoiCrop,
} from './engine/preprocess';
import type {
  ActiveBackend,
  AnalysisMode,
  AnalysisResult,
  BackendMode,
  CustomProbeResult,
  EngineSource,
  EvidenceEntry,
  ExifMetadata,
  LoadProgress,
  LoraPackSelection,
  ModelBenchmark,
  RegionalPackResult,
  RegionFilter,
  RoiRect,
  SamplePhoto,
  VisionPrecision,
  VlmModelId,
  VlmProgress,
  VlmResult,
} from './engine/types';
import { downloadEvidenceSheetPng } from './utils/evidenceSheet';
import { buildMarkdownBrief, downloadJsonBrief } from './utils/exportBrief';

const PRECISION_KEY = 'autobolt.visionPrecision';
// The user picks the vision model size before anything downloads; the choice is remembered (the file is cached).
function savedPrecision(): VisionPrecision | null {
  const v = localStorage.getItem(PRECISION_KEY);
  return v === 'q4' || v === 'q8' ? v : null;
}

function formatBytes(bytes: number): string {
  if (!bytes) return '0 MB';
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function buildCrops(
  bitmap: ImageBitmap,
  mode: AnalysisMode,
  roi: RoiRect,
  size: number,
): Float32Array[] {
  if (mode === 'multicrop') return preprocessMultiCrop(bitmap, size);
  if (mode === 'roi') return [preprocessRoiCrop(bitmap, roi, size)];
  return [preprocessCenterCrop(bitmap, size)];
}

export function App() {
  const clientRef = useRef<StreetClipClient | null>(null);
  const currentObjectUrlRef = useRef<string | null>(null);
  const mapSvgRef = useRef<SVGSVGElement | null>(null);

  const [engineSource, setEngineSource] = useState<EngineSource>('local-q4');
  const [backendMode, setBackendMode] = useState<BackendMode>('auto');
  const [activeBackend, setActiveBackend] = useState<ActiveBackend>('unknown');

  const [benchmark, setBenchmark] = useState<ModelBenchmark | null>(null);
  const [samples, setSamples] = useState<SamplePhoto[]>([]);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);

  const [visionPrecision, setVisionPrecision] = useState<VisionPrecision | null>(savedPrecision);
  const [modelStatus, setModelStatus] = useState<'idle' | 'loading' | 'ready' | 'analyzing' | 'error'>(
    () => (savedPrecision() ? 'loading' : 'idle'),
  );
  const [loadProgress, setLoadProgress] = useState<LoadProgress | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [imageName, setImageName] = useState<string>('');
  const [imageBitmap, setImageBitmap] = useState<ImageBitmap | null>(null);
  const [isMirrored, setIsMirrored] = useState(false);
  const [flippedBitmap, setFlippedBitmap] = useState<ImageBitmap | null>(null);
  const [exif, setExif] = useState<ExifMetadata | null>(null);
  const [gpsRevealed, setGpsRevealed] = useState(false);

  const [evidenceEntries, setEvidenceEntries] = useState<EvidenceEntry[]>([]);

  const [mode, setMode] = useState<AnalysisMode>('center');
  const [roi, setRoi] = useState<RoiRect>({ x: 0.25, y: 0.25, w: 0.5, h: 0.5 });

  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [selectedCountryCode, setSelectedCountryCode] = useState<string | null>(null);
  const [selectedCityName, setSelectedCityName] = useState<string | null>(null);
  const [focusTarget, setFocusTarget] = useState<{
    points: Array<{ lat: number; lng: number }>;
    seq: number;
  } | null>(null);

  const [customProbeResult, setCustomProbeResult] = useState<CustomProbeResult | null>(null);
  const [probeLoading, setProbeLoading] = useState(false);
  const [probeProgressMsg, setProbeProgressMsg] = useState<string | null>(null);
  const [probeProgressRatio, setProbeProgressRatio] = useState<number | null>(null);

  const vlmClientRef = useRef<VlmClient | null>(null);
  const [vlmModelId, setVlmModelId] = useState<VlmModelId>('geoagent-v4');
  const [vlmGrounded, setVlmGrounded] = useState(true);
  const [vlmLockedRegion, setVlmLockedRegion] = useState('');
  const [vlmLoraPack, setVlmLoraPack] = useState<LoraPackSelection>('auto');
  const [vlmLoading, setVlmLoading] = useState(false);
  const [vlmProgress, setVlmProgress] = useState<VlmProgress | null>(null);
  const [vlmStreamText, setVlmStreamText] = useState('');
  const [vlmResult, setVlmResult] = useState<VlmResult | null>(null);
  const [vlmError, setVlmError] = useState<string | null>(null);
  const [vlmOpen, setVlmOpen] = useState(false);
  const [vlmPreviewUrl, setVlmPreviewUrl] = useState<string | null>(null);

  const [regionalPackResult, setRegionalPackResult] = useState<RegionalPackResult | null>(null);
  const [regionalPackLoading, setRegionalPackLoading] = useState(false);
  const [geoclipLoading, setGeoclipLoading] = useState(false);

  const [copiedBrief, setCopiedBrief] = useState(false);

  useEffect(() => {
    const assetUrl = (p: string) =>
      new URL(p.replace(/^\//, ''), new URL('./', window.location.href)).href;

    fetch(assetUrl('models/model_benchmark.json'))
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) setBenchmark(data as ModelBenchmark);
      })
      .catch(() => {});

    fetch(assetUrl('samples/manifest.json'))
      .then((r) => (r.ok ? r.json() : []))
      .then((data) => {
        if (Array.isArray(data)) {
          setSamples(
            (data as SamplePhoto[]).map((s) => ({
              ...s,
              url: assetUrl(s.url),
            })),
          );
        }
      })
      .catch(() => {});
  }, []);

  const initWorkerEngine = useCallback(async (source: EngineSource, backend: BackendMode, precision: VisionPrecision) => {
    const client = clientRef.current;
    if (!client) return false;
    setModelStatus('loading');
    setErrorMsg(null);
    setLoadProgress({
      stage: 'vision',
      message: 'Initializing inference runtime…',
      loadedBytes: 0,
      totalBytes: 0,
    });
    try {
      const res = await client.init(source, backend, precision);
      setActiveBackend(res.backend);
      setModelStatus('ready');
      return true;
    } catch (err) {
      setModelStatus('error');
      setErrorMsg(err instanceof Error ? err.message : String(err));
      return false;
    }
  }, []);

  useEffect(() => {
    const client = new StreetClipClient();
    clientRef.current = client;

    const unsub = client.onProgress((prog) => {
      if (prog.stage === 'text') {
        setProbeProgressMsg(prog.message);
        setProbeProgressRatio(prog.totalBytes > 0 ? prog.loadedBytes / prog.totalBytes : null);
      } else {
        setLoadProgress(prog);
      }
    });

    const saved = savedPrecision();
    if (saved) initWorkerEngine('local-q4', 'auto', saved);

    return () => {
      unsub();
      client.dispose();
      clientRef.current = null;
      vlmClientRef.current?.cancel();
      vlmClientRef.current = null;
    };
  }, [initWorkerEngine]);

  const resolveRegionFilter = useCallback(
    (lockedText: string, baseResult: AnalysisResult | null): RegionFilter | undefined => {
      const q = lockedText.trim().toLowerCase();
      if (!q || !baseResult) return undefined;
      const match = baseResult.countries.find(
        (c) => c.name.toLowerCase() === q || c.code.toLowerCase() === q,
      );
      if (match) return { countryCode: match.code, regionName: match.name };
      return { regionName: lockedText.trim() };
    },
    [],
  );

  const applyRegionDrilldown = useCallback(
    async (lockedText: string, baseResult: AnalysisResult | null) => {
      const client = clientRef.current;
      if (!client || !baseResult) {
        setRegionalPackResult(null);
        return;
      }
      const filter = resolveRegionFilter(lockedText, baseResult);
      const cc = filter?.countryCode;

      if (cc) {
        setSelectedCountryCode(cc);
      } else if (!lockedText.trim()) {
        setSelectedCountryCode(null);
      }

      try {
        const rescored = await client.rescore(filter);
        setResult(rescored);
        if (rescored.geocell) {
          setFocusTarget({
            points: [
              { lat: rescored.geocell.lat, lng: rescored.geocell.lng },
              ...rescored.geocell.hotspots.slice(0, 2).map((h) => ({ lat: h.lat, lng: h.lng })),
            ],
            seq: Date.now(),
          });
        }
      } catch {
        // Ignore if worker not yet analyzed
      }

      if (!cc || baseResult.imageEmbed.length === 0) {
        setRegionalPackResult(null);
        return;
      }
      const packId = getMacroRegionForCountry(cc);
      if (!packId) {
        setRegionalPackResult(null);
        return;
      }

      setRegionalPackLoading(true);
      try {
        const packRes = await client.scoreRegionalPack(baseResult.imageEmbed, packId, cc);
        setRegionalPackResult(packRes);
      } catch {
        setRegionalPackResult(null);
      } finally {
        setRegionalPackLoading(false);
      }
    },
    [resolveRegionFilter],
  );

  const handleChangeLockedRegion = useCallback(
    (nextLocked: string) => {
      setVlmLockedRegion(nextLocked);
      void applyRegionDrilldown(nextLocked, result);
    },
    [applyRegionDrilldown, result],
  );

  const runAnalysis = useCallback(
    async (
      bitmapOverride?: ImageBitmap,
      modeOverride?: AnalysisMode,
      roiOverride?: RoiRect,
      sourceOverride?: EngineSource,
    ) => {
      const client = clientRef.current;
      const bmp = bitmapOverride ?? ((isMirrored && flippedBitmap) ? flippedBitmap : imageBitmap);
      const activeMode = modeOverride ?? mode;
      const activeRoi = roiOverride ?? roi;
      const activeSource = sourceOverride ?? engineSource;
      if (!client || !bmp) return;

      setModelStatus('analyzing');
      setErrorMsg(null);
      try {
        const needs336 = activeSource !== 'osv5m-q4';
        const needs224 = activeSource === 'osv5m-q4' || activeSource === 'dual-q4';

        const crops336 = needs336 ? buildCrops(bmp, activeMode, activeRoi, 336) : undefined;
        const crops224 = needs224 ? buildCrops(bmp, activeMode, activeRoi, 224) : undefined;

        const activeFilter = vlmLockedRegion.trim()
          ? resolveRegionFilter(vlmLockedRegion, result)
          : undefined;

        const analysis = await client.analyze({
          crops336,
          crops224,
          mode: activeMode,
          regionFilter: activeFilter,
        });
        setResult(analysis);
        setActiveBackend(analysis.backend);
        setSelectedCountryCode(activeFilter?.countryCode ?? null);
        setSelectedCityName(analysis.citiesHierarchical[0]?.name ?? null);
        setCustomProbeResult(null);

        if (activeFilter?.countryCode && analysis.imageEmbed.length > 0) {
          const packId = getMacroRegionForCountry(activeFilter.countryCode);
          if (packId) {
            setRegionalPackLoading(true);
            client
              .scoreRegionalPack(analysis.imageEmbed, packId, activeFilter.countryCode)
              .then((p) => setRegionalPackResult(p))
              .catch(() => setRegionalPackResult(null))
              .finally(() => setRegionalPackLoading(false));
          } else {
            setRegionalPackResult(null);
          }
        } else {
          setRegionalPackResult(null);
        }

        const leadPoints: Array<{ lat: number; lng: number }> = [];
        if (analysis.geocell) {
          leadPoints.push({ lat: analysis.geocell.lat, lng: analysis.geocell.lng });
        }
        if (analysis.citiesHierarchical[0]) {
          leadPoints.push({
            lat: analysis.citiesHierarchical[0].lat,
            lng: analysis.citiesHierarchical[0].lng,
          });
        }
        if (leadPoints.length > 0) {
          setFocusTarget({ points: leadPoints, seq: Date.now() });
        }

        setModelStatus('ready');
      } catch (err) {
        setModelStatus('error');
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    },
    [imageBitmap, isMirrored, flippedBitmap, mode, roi, engineSource, vlmLockedRegion, resolveRegionFilter, result],
  );

  const loadBlobImage = useCallback(
    async (blob: Blob, name: string, sampleId: string | null) => {
      if (currentObjectUrlRef.current) {
        URL.revokeObjectURL(currentObjectUrlRef.current);
      }
      const url = URL.createObjectURL(blob);
      currentObjectUrlRef.current = url;

      const [bitmap, parsedExif] = await Promise.all([
        createImageBitmap(blob),
        extractImageExif(blob),
      ]);

      setImageUrl(url);
      setImageName(name);
      setActiveSampleId(sampleId);
      setImageBitmap((prev) => {
        prev?.close();
        return bitmap;
      });
      setIsMirrored(false);
      setFlippedBitmap((prev) => {
        prev?.close();
        return null;
      });
      setExif(parsedExif);
      setGpsRevealed(false);
      setEvidenceEntries([]);
      setVlmResult(null);
      setVlmStreamText('');
      setVlmError(null);
      setVlmProgress(null);
      setVlmPreviewUrl(null);

      if (modelStatus === 'ready') {
        await runAnalysis(bitmap, mode, roi, engineSource);
      }
    },
    [modelStatus, mode, roi, engineSource, runAnalysis],
  );

  const handleSelectFile = useCallback(
    (file: File) => {
      loadBlobImage(file, file.name, null);
    },
    [loadBlobImage],
  );

  const handleSelectSample = useCallback(
    async (sample: SamplePhoto) => {
      const resp = await fetch(sample.url);
      if (!resp.ok) return;
      const blob = await resp.blob();
      await loadBlobImage(blob, sample.title, sample.id);
    },
    [loadBlobImage],
  );

  const didAutoLoadRef = useRef(false);
  useEffect(() => {
    if (!didAutoLoadRef.current && samples.length > 0 && modelStatus === 'ready' && !imageBitmap) {
      didAutoLoadRef.current = true;
      handleSelectSample(samples[0]);
    }
  }, [samples, modelStatus, imageBitmap, handleSelectSample]);

  useEffect(() => {
    if (modelStatus === 'ready' && imageBitmap && !result) {
      runAnalysis(imageBitmap, mode, roi, engineSource);
    }
  }, [modelStatus, imageBitmap, result, mode, roi, engineSource, runAnalysis]);

  const handleChangeEngine = async (source: EngineSource, backend: BackendMode) => {
    setEngineSource(source);
    setBackendMode(backend);
    if (!visionPrecision) return; // nothing downloads until the user picks a model size
    const ok = await initWorkerEngine(source, backend, visionPrecision);
    if (ok && imageBitmap) {
      await runAnalysis(imageBitmap, mode, roi, source);
    }
  };

  const handleChoosePrecision = async (precision: VisionPrecision) => {
    localStorage.setItem(PRECISION_KEY, precision);
    setVisionPrecision(precision);
    setResult(null); // re-analyze the current photo with the newly chosen model
    await initWorkerEngine(engineSource, backendMode, precision);
  };

  const handleClearCache = async () => {
    await Promise.all([
      clientRef.current?.clearCache(),
      vlmClientRef.current?.clearCache(),
    ]);
    setLoadProgress({
      stage: 'ready',
      message: 'Browser model cache cleared.',
      loadedBytes: 1,
      totalBytes: 1,
    });
  };

  const getVlmClient = () => {
    if (!vlmClientRef.current) {
      const vc = new VlmClient();
      vc.onProgress((prog) => setVlmProgress(prog));
      vc.onToken(({ text }) => setVlmStreamText(text));
      vlmClientRef.current = vc;
    }
    return vlmClientRef.current;
  };

  const effectiveResult = useMemo(
    () => (result ? applyEvidenceToResult(result, evidenceEntries) : null),
    [result, evidenceEntries],
  );

  const activeBitmap = (isMirrored && flippedBitmap) ? flippedBitmap : imageBitmap;

  const handleToggleMirror = async () => {
    if (!imageBitmap) return;
    if (!isMirrored) {
      const flipped = flippedBitmap ?? (await flipBitmapHorizontal(imageBitmap));
      if (!flippedBitmap) setFlippedBitmap(flipped);
      setIsMirrored(true);
      if (modelStatus === 'ready') {
        await runAnalysis(flipped, mode, roi, engineSource);
      }
    } else {
      setIsMirrored(false);
      if (modelStatus === 'ready') {
        await runAnalysis(imageBitmap, mode, roi, engineSource);
      }
    }
  };

  const handleRunVlmCheck = async (
    targetModelId: VlmModelId,
    grounded: boolean,
    roiOverride?: RoiRect,
  ) => {
    const bmp = activeBitmap;
    if (!bmp || vlmLoading) return;
    setVlmOpen(true);
    setVlmModelId(targetModelId);
    setVlmGrounded(grounded);
    setVlmLoading(true);
    setVlmError(null);
    setVlmResult(null);
    setVlmStreamText('');
    setVlmProgress({
      stage: 'loading',
      message: 'Preparing quantized Qwen-VL runtime…',
      loadedBytes: 0,
      totalBytes: 0,
    });

    try {
      const activeRoi = roiOverride ?? (mode === 'roi' ? roi : null);
      const { data, width, height, previewUrl, isCropped } = extractVlmImageRgb(bmp, activeRoi, 448);
      setVlmPreviewUrl(previewUrl);

      let contextLeadSummary: string | undefined;
      if (grounded && effectiveResult) {
        contextLeadSummary = buildContextLeadSummary(effectiveResult, regionalPackResult);
      }

      const vc = getVlmClient();
      const vlmOut = await vc.analyze({
        modelId: targetModelId,
        imageData: data,
        width,
        height,
        contextLeadSummary,
        isRoiCrop: isCropped,
        lockedRegion: vlmLockedRegion.trim() || undefined,
        loraPack: vlmLoraPack,
        packCountryHint:
          effectiveResult && effectiveResult.countries[0]?.prob >= 0.6 ? effectiveResult.countries[0].name : undefined,
      });
      setVlmResult(vlmOut);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (!msg.includes('cancelled')) {
        setVlmError(msg);
      }
    } finally {
      setVlmLoading(false);
    }
  };

  const handleStopVlm = () => {
    vlmClientRef.current?.cancel();
    setVlmLoading(false);
    setVlmProgress(null);
  };

  const handleScanGeoClipGrid = async () => {
    const client = clientRef.current;
    const bmp = activeBitmap;
    const baseRes = effectiveResult;
    if (!client || !bmp || !baseRes || geoclipLoading) return;

    // Compute local bounding box from locked country cities or top geocell/city +/- 6 deg
    const lockedFilter = resolveRegionFilter(vlmLockedRegion, baseRes);
    const cc = lockedFilter?.countryCode ?? selectedCountryCode;
    const pts: Array<{ lat: number; lng: number }> = [];
    if (cc) {
      for (const c of baseRes.citiesGlobal) {
        if (c.countryCode === cc) pts.push({ lat: c.lat, lng: c.lng });
      }
      for (const r of baseRes.regionsGlobal) {
        if (r.countryCode === cc) pts.push({ lat: r.lat, lng: r.lng });
      }
    }
    if (pts.length === 0 && baseRes.geocell) {
      pts.push({ lat: baseRes.geocell.lat, lng: baseRes.geocell.lng });
    } else if (pts.length === 0 && baseRes.citiesHierarchical[0]) {
      pts.push({ lat: baseRes.citiesHierarchical[0].lat, lng: baseRes.citiesHierarchical[0].lng });
    }
    if (pts.length === 0) return;

    let minLat = 90;
    let maxLat = -90;
    let minLng = 180;
    let maxLng = -180;
    for (const p of pts) {
      minLat = Math.min(minLat, p.lat);
      maxLat = Math.max(maxLat, p.lat);
      minLng = Math.min(minLng, p.lng);
      maxLng = Math.max(maxLng, p.lng);
    }
    const padLat = Math.max(2.0, (maxLat - minLat) * 0.25);
    const padLng = Math.max(2.0, (maxLng - minLng) * 0.25);
    const bounds: [number, number, number, number] = [
      Math.max(-85, minLat - padLat),
      Math.max(-180, minLng - padLng),
      Math.min(85, maxLat + padLat),
      Math.min(180, maxLng + padLng),
    ];

    setGeoclipLoading(true);
    setErrorMsg(null);
    try {
      const crops224 = buildCrops(bmp, mode, roi, 224);
      const scan = await client.scanGeoClipGrid({ crops224, bounds, gridSide: 40 });
      setResult((prev) => (prev ? { ...prev, geocell: scan.geocell } : prev));
      setFocusTarget({
        points: [
          { lat: scan.geocell.lat, lng: scan.geocell.lng },
          ...scan.geocell.hotspots.slice(0, 2).map((h) => ({ lat: h.lat, lng: h.lng })),
        ],
        seq: Date.now(),
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setGeoclipLoading(false);
    }
  };

  const handleRunCustomProbe = async (labels: string[], useStreetTemplate: boolean) => {
    if (!clientRef.current || !result) return;
    setProbeLoading(true);
    setProbeProgressMsg('Preparing Text Q4 encoder…');
    setProbeProgressRatio(null);
    setErrorMsg(null);
    try {
      const probeRes = await clientRef.current.customProbe(
        result.imageEmbed,
        labels,
        useStreetTemplate,
      );
      setCustomProbeResult(probeRes);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setProbeLoading(false);
      setProbeProgressMsg(null);
      setProbeProgressRatio(null);
    }
  };

  const handleCopyBrief = async () => {
    if (!effectiveResult) return;
    const md = buildMarkdownBrief(
      effectiveResult,
      imageName,
      exif,
      gpsRevealed,
      vlmResult,
      evidenceEntries,
    );
    await navigator.clipboard.writeText(md);
    setCopiedBrief(true);
    setTimeout(() => setCopiedBrief(false), 2000);
  };

  const handleDownloadEvidencePng = async () => {
    if (!effectiveResult || !activeBitmap) return;
    await downloadEvidenceSheetPng({
      imageBitmap: activeBitmap,
      imageName,
      mode,
      roi,
      mapSvgEl: mapSvgRef.current,
      result: effectiveResult,
      exif,
      gpsRevealed,
      vlmResult,
      evidenceEntries,
    });
  };

  const selectedCity =
    effectiveResult?.citiesHierarchical.find((c) => c.name === selectedCityName) ??
    effectiveResult?.citiesGlobal.find((c) => c.name === selectedCityName) ??
    effectiveResult?.citiesHierarchical[0] ??
    null;

  const modelSizeLabel = benchmark
    ? `${benchmark.sizesMB.local_vision_q4.toFixed(0)} MB`
    : '160 MB';

  const osv5mSizeLabel = benchmark?.sizesMB.local_osv5m_q4
    ? `${benchmark.sizesMB.local_osv5m_q4.toFixed(0)} MB`
    : '~172 MB';

  const geocellsSizeLabel = benchmark?.sizesMB.local_geocells_f16
    ? `${benchmark.sizesMB.local_geocells_f16.toFixed(1)} MB`
    : '7.3 MB';

  const progressPct =
    loadProgress && loadProgress.totalBytes > 0
      ? Math.min(100, Math.round((loadProgress.loadedBytes / loadProgress.totalBytes) * 100))
      : undefined;

  return (
    <div className="app-shell">
      <HeaderBar
        backend={activeBackend}
        backendMode={backendMode}
        engineSource={engineSource}
        lastResult={effectiveResult}
        status={modelStatus}
        copiedBrief={copiedBrief}
        onChangeEngine={handleChangeEngine}
        onCopyBrief={handleCopyBrief}
        onDownloadJson={() =>
          effectiveResult && downloadJsonBrief(effectiveResult, imageName, vlmResult, evidenceEntries)
        }
        onDownloadEvidencePng={handleDownloadEvidencePng}
      />

      {modelStatus === 'idle' && (
        <div className="loader-banner" role="region" aria-label="Choose a model">
          <div className="loader-banner-row">
            <span>
              <strong>Choose a StreetCLIP model to download.</strong> It runs entirely in your browser and is cached
              after the first download.
            </span>
          </div>
          <div className="loader-banner-row" style={{ gap: '0.5rem', flexWrap: 'wrap', justifyContent: 'flex-start' }}>
            <button type="button" className="btn btn-primary" onClick={() => handleChoosePrecision('q8')}>
              High accuracy · {benchmark?.sizesMB.local_vision_q8?.toFixed(0) ?? '331'} MB
            </button>
            <button type="button" className="btn" onClick={() => handleChoosePrecision('q4')}>
              Compact · {benchmark?.sizesMB.local_vision_q4?.toFixed(0) ?? '160'} MB
            </button>
            <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
              High accuracy matches the full model; Compact is about 70 km less precise on a typical photo.
            </span>
          </div>
        </div>
      )}

      {(modelStatus === 'loading' || errorMsg) && (
        <div className="loader-banner" role="status" aria-live="polite">
          <div className="loader-banner-row">
            <span>
              {errorMsg ? (
                <strong style={{ color: 'var(--danger)' }}>Error: {errorMsg}</strong>
              ) : (
                loadProgress?.message ?? 'Loading ONNX model…'
              )}
            </span>
            {loadProgress && loadProgress.totalBytes > 0 && !errorMsg && (
              <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                {formatBytes(loadProgress.loadedBytes)} / {formatBytes(loadProgress.totalBytes)} (
                {progressPct}%)
              </span>
            )}
          </div>
          {modelStatus === 'loading' && !errorMsg && (
            <progress
              className="scl-progress"
              aria-label="Model loading progress"
              max={100}
              value={progressPct}
            />
          )}
        </div>
      )}

      <main className="workspace-grid">
        <ImageWorkbench
          imageUrl={imageUrl}
          imageName={imageName}
          imageBitmap={activeBitmap}
          isMirrored={isMirrored}
          samples={samples}
          activeSampleId={activeSampleId}
          mode={mode}
          roi={roi}
          exif={exif}
          gpsRevealed={gpsRevealed}
          topCityCoords={
            effectiveResult?.geocell
              ? {
                  name: effectiveResult.geocell.nearestCity
                    ? `OSV-5M Est. near ${effectiveResult.geocell.nearestCity}`
                    : 'OSV-5M Est.',
                  lat: effectiveResult.geocell.lat,
                  lng: effectiveResult.geocell.lng,
                }
              : effectiveResult?.citiesHierarchical[0]
                ? {
                    name: effectiveResult.citiesHierarchical[0].name,
                    lat: effectiveResult.citiesHierarchical[0].lat,
                    lng: effectiveResult.citiesHierarchical[0].lng,
                  }
                : null
          }
          analyzing={modelStatus === 'analyzing'}
          modelReady={modelStatus === 'ready'}
          vlmLoading={vlmLoading}
          vlmModelId={vlmModelId}
          vlmGrounded={vlmGrounded}
          onSelectFile={handleSelectFile}
          onSelectSample={handleSelectSample}
          onChangeMode={(nextMode) => {
            setMode(nextMode);
            if (activeBitmap && modelStatus === 'ready' && nextMode !== 'roi') {
              runAnalysis(activeBitmap, nextMode, roi, engineSource);
            }
          }}
          onChangeRoi={setRoi}
          onToggleMirror={handleToggleMirror}
          onRunAnalysis={(modeOverride, roiOverride) =>
            runAnalysis(activeBitmap ?? undefined, modeOverride, roiOverride)
          }
          onRunVlmOnRoi={(mId, g, r) => handleRunVlmCheck(mId, g, r)}
          onToggleRevealGps={() => setGpsRevealed((v) => !v)}
        />

        <div className="right-column">
          <LeadSummary
            result={effectiveResult}
            analyzing={modelStatus === 'analyzing'}
            hasImage={Boolean(activeBitmap)}
            vlmModelId={vlmModelId}
            vlmGrounded={vlmGrounded}
            vlmLockedRegion={vlmLockedRegion}
            vlmLoraPack={vlmLoraPack}
            vlmLoading={vlmLoading}
            vlmProgress={vlmProgress}
            vlmStreamText={vlmStreamText}
            vlmResult={vlmResult}
            vlmError={vlmError}
            vlmOpen={vlmOpen}
            vlmPreviewUrl={vlmPreviewUrl}
            regionalPackResult={regionalPackResult}
            regionalPackLoading={regionalPackLoading}
            geoclipLoading={geoclipLoading}
            evidenceEntries={evidenceEntries}
            onChangeVlmModel={setVlmModelId}
            onChangeVlmGrounded={setVlmGrounded}
            onChangeVlmLockedRegion={handleChangeLockedRegion}
            onChangeVlmLoraPack={setVlmLoraPack}
            onToggleVlmOpen={setVlmOpen}
            onRunVlmCheck={(mId, g) => handleRunVlmCheck(mId, g)}
            onRerunVlmOnRoi={() => {
              setMode('roi');
              void handleRunVlmCheck(vlmModelId, vlmGrounded, roi);
            }}
            onScanGeoClipGrid={handleScanGeoClipGrid}
            onFocusCoords={(lat, lng) =>
              setFocusTarget({ points: [{ lat, lng }], seq: Date.now() })
            }
            onStopVlm={handleStopVlm}
            onApplyEvidence={(entry) =>
              setEvidenceEntries((prev) =>
                prev.some((e) => e.id === entry.id) ? prev : [...prev, entry],
              )
            }
          />

          <WorldMap
            countries={effectiveResult?.countries ?? []}
            cities={
              selectedCountryCode
                ? (effectiveResult?.citiesGlobal ?? []).filter((c) => c.countryCode === selectedCountryCode)
                : effectiveResult?.citiesHierarchical ?? []
            }
            geocell={effectiveResult?.geocell}
            svgRef={mapSvgRef}
            selectedCountryCode={selectedCountryCode}
            selectedCity={selectedCity}
            focusTarget={focusTarget}
            exifGps={gpsRevealed ? exif?.gps ?? null : null}
            onSelectCountry={(code) =>
              setSelectedCountryCode((prev) => (prev === code ? null : code))
            }
            onSelectCity={(city) => {
              setSelectedCityName(city.name);
              setSelectedCountryCode(city.countryCode);
            }}
          />

          <LeadDisclosures
            result={effectiveResult}
            engineSource={engineSource}
            backendMode={backendMode}
            selectedCountryCode={selectedCountryCode}
            selectedCity={selectedCity}
            customProbeResult={customProbeResult}
            probeLoading={probeLoading}
            probeProgressMsg={probeProgressMsg}
            probeProgressRatio={probeProgressRatio}
            modelSizeLabel={modelSizeLabel}
            osv5mSizeLabel={osv5mSizeLabel}
            geocellsSizeLabel={geocellsSizeLabel}
            backend={activeBackend}
            evidenceEntries={evidenceEntries}
            onAddEvidence={(entry) =>
              setEvidenceEntries((prev) => [...prev, entry])
            }
            onToggleEvidence={(id) =>
              setEvidenceEntries((prev) =>
                prev.map((e) => (e.id === id ? { ...e, active: !e.active } : e)),
              )
            }
            onRemoveEvidence={(id) =>
              setEvidenceEntries((prev) => prev.filter((e) => e.id !== id))
            }
            onClearEvidence={() => setEvidenceEntries([])}
            onChangeEngine={handleChangeEngine}
            onSelectCountry={setSelectedCountryCode}
            onSelectCity={(city) => {
              setSelectedCityName(city.name);
              setFocusTarget({ points: [{ lat: city.lat, lng: city.lng }], seq: Date.now() });
            }}
            onFocusCoords={(lat, lng) =>
              setFocusTarget({ points: [{ lat, lng }], seq: Date.now() })
            }
            onRunCustomProbe={handleRunCustomProbe}
          />
        </div>
      </main>

      <ModelDialog
        benchmark={benchmark}
        engineSource={engineSource}
        backendMode={backendMode}
        visionPrecision={visionPrecision}
        onChangeEngine={handleChangeEngine}
        onChangePrecision={handleChoosePrecision}
        onClearCache={handleClearCache}
      />
    </div>
  );
}
