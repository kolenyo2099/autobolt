import { defineConfig } from 'vite';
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

export default defineConfig({
  base: './',
  plugins: [react(), evalDump()],
  server: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web', '@huggingface/transformers'],
  },
  worker: {
    format: 'es',
  },
  build: {
    target: 'esnext',
  },
});
