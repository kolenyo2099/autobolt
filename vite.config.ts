import { defaultClientConditions, defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { mkdirSync, writeFileSync } from 'node:fs';
import type { Plugin } from 'vite';

// Dev-only: lets eval.html (src/evalHarness.ts) save end-to-end eval results to data/eval_runs/<key>.json.
const evalDump = (): Plugin => ({
  name: 'eval-dump',
  apply: 'serve',
  configureServer(server) {
    server.middlewares.use('/__eval_dump', (req, res) => {
      const key = new URL(req.url ?? '', 'http://x').searchParams.get('key')?.replace(/[^\w-]/g, '');
      if (req.method !== 'POST' || !key) return void (res.statusCode = 400, res.end());
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        mkdirSync('data/eval_runs', { recursive: true });
        writeFileSync(`data/eval_runs/${key}.json`, body);
        res.end('ok');
      });
    });
  },
});

// Builds straight into the toolkit folder the portal links (../autobolt), with relative paths so it works from
// any sub-path. No COOP/COEP headers: ONNX Runtime runs single-threaded, so nothing needs SharedArrayBuffer.
export default defineConfig({
  base: './',
  plugins: [react(), evalDump()],
  // Use ONNX Runtime's builds that fetch their 27 MiB WebAssembly file at run time (from jsDelivr, see the worker)
  // instead of bundling it: the site cannot host files over 25 MiB.
  resolve: { conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions] },
  optimizeDeps: {
    exclude: ['onnxruntime-web', '@huggingface/transformers'],
  },
  worker: {
    format: 'es',
  },
  build: {
    target: 'esnext',
    outDir: '../autobolt',
    emptyOutDir: true,
  },
});
