import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const distDir = path.join(rootDir, 'dist');
const distOrtDir = path.join(distDir, 'ort');
const distModelsDir = path.join(distDir, 'models');

const MAX_GITHUB_PAGES_FILE = 48 * 1024 * 1024;
const MAX_TOTAL_BYTES = 950 * 1024 * 1024;

if (!fs.existsSync(distDir)) {
  throw new Error('dist/ does not exist. Run "pnpm build" first.');
}

// 1. Trim unused ONNX Runtime WASM files in dist/ort/
const KEEP_ORT = new Set([
  'ort-wasm-simd-threaded.asyncify.wasm',
  'ort-wasm-simd-threaded.asyncify.mjs',
]);
if (fs.existsSync(distOrtDir)) {
  let removed = 0;
  for (const name of fs.readdirSync(distOrtDir)) {
    if (!KEEP_ORT.has(name)) {
      fs.rmSync(path.join(distOrtDir, name), { force: true });
      removed++;
    }
  }
  console.log(`[prepare-pages-dist] Trimmed ${removed} unused WASM files from dist/ort/`);
}

// 2. ONNX models are served from Hugging Face (kolenyo/autobolt-models), not Pages: drop them from dist/
if (fs.existsSync(distModelsDir)) {
  for (const name of fs.readdirSync(distModelsDir)) {
    if (name.endsWith('.onnx')) fs.rmSync(path.join(distModelsDir, name), { force: true });
  }
}

// 3. Ensure .nojekyll exists for GitHub Pages
fs.writeFileSync(path.join(distDir, '.nojekyll'), '');

// 4. Verify per-file and total sizes
let totalBytes = 0;
let maxFile = { rel: '', size: 0 };
function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(p);
    } else if (entry.isFile()) {
      const sz = fs.statSync(p).size;
      totalBytes += sz;
      if (sz > maxFile.size) {
        maxFile = { rel: path.relative(distDir, p), size: sz };
      }
      if (sz > MAX_GITHUB_PAGES_FILE) {
        throw new Error(
          `File ${path.relative(distDir, p)} is ${(sz / 1048576).toFixed(2)} MiB (> 48 MiB limit)`,
        );
      }
    }
  }
}
walk(distDir);

if (totalBytes > MAX_TOTAL_BYTES) {
  throw new Error(
    `Total dist size ${(totalBytes / 1048576).toFixed(1)} MiB exceeds ${MAX_TOTAL_BYTES / 1048576} MiB limit`,
  );
}

console.log(
  `[prepare-pages-dist] Verified dist/: ${(totalBytes / 1048576).toFixed(1)} MiB total, largest file ${maxFile.rel} (${(maxFile.size / 1048576).toFixed(1)} MiB)`,
);
