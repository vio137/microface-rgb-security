// Reports real bundle sizes (raw and gzip) of dist/. Fails if the initial transfer budget is exceeded.
import { readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { join, relative } from 'node:path';

const BUDGET_INITIAL_GZ = 300 * 1024;
const walk = (d) => readdirSync(d).flatMap((f) => {
  const p = join(d, f);
  return statSync(p).isDirectory() ? walk(p) : [p];
});
const files = walk('dist').map((p) => {
  const buf = readFileSync(p);
  return { file: relative('dist', p), raw: buf.length, gz: /\.(js|css|html|svg|json|wasm)$/.test(p) ? gzipSync(buf).length : buf.length };
});
const deferred = (f) => f.file.startsWith('models/') || f.file.startsWith('mediapipe/') || f.file.startsWith('ort/');
const initial = files.filter((f) => !deferred(f) && !/^assets\/(landmark|vision|ort|sface)/.test(f.file));
const sum = (a, k) => a.reduce((s, f) => s + f[k], 0);
const report = {
  initialRawBytes: sum(initial, 'raw'), initialGzipBytes: sum(initial, 'gz'),
  deferredRawBytes: sum(files.filter(deferred), 'raw'), deferredGzipBytes: sum(files.filter(deferred), 'gz'),
  budgetInitialGzipBytes: BUDGET_INITIAL_GZ,
  files: files.sort((a, b) => b.raw - a.raw)
};
writeFileSync('dist/size-report.json', JSON.stringify(report, null, 2));
for (const f of report.files) console.log(String(f.raw).padStart(10), String(f.gz).padStart(10), f.file);
console.log(`initial: ${report.initialRawBytes} B raw / ${report.initialGzipBytes} B gzip (budget ${BUDGET_INITIAL_GZ})`);
console.log(`deferred (model + wasm): ${report.deferredRawBytes} B raw / ${report.deferredGzipBytes} B gzip`);
if (report.initialGzipBytes > BUDGET_INITIAL_GZ) { console.error('INITIAL BUNDLE OVER BUDGET'); process.exit(1); }
