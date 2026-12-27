import { defaultClientConditions, defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Relative paths, so the built page works from any folder. No COOP/COEP headers: ONNX Runtime runs single-threaded,
// so nothing needs SharedArrayBuffer.
export default defineConfig({
  base: './',
  plugins: [react()],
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
    outDir: 'dist',
  },
});
