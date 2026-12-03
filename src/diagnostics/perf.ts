import { mean } from '../core/util';

export interface AssetInfo { name: string; transfer: number; encoded: number; decoded: number; ms: number }

/** Real measurements only. Values that the browser cannot report are returned as null. */
export class PerfStats {
  private frameTimes: number[] = [];
  private inference: number[] = [];
  private worker: number[] = [];
  private busyMs = 0;
  private sinceMs: number | null = null;
  modelInitMs: number | null = null;
  delegate = '-';
  frames = 0;

  reset(): void {
    this.frameTimes = []; this.inference = []; this.worker = []; this.busyMs = 0; this.sinceMs = null; this.frames = 0;
  }

  record(now: number, inferenceMs: number, workerMs: number | null, procMs: number): void {
    if (this.sinceMs === null) this.sinceMs = now;
    this.frames++;
    this.frameTimes.push(now); if (this.frameTimes.length > 60) this.frameTimes.shift();
    this.inference.push(inferenceMs); if (this.inference.length > 120) this.inference.shift();
    if (workerMs !== null) { this.worker.push(workerMs); if (this.worker.length > 120) this.worker.shift(); }
    this.busyMs += procMs;
  }

  get fps(): number {
    const n = this.frameTimes.length;
    if (n < 2) return 0;
    return ((n - 1) * 1000) / (this.frameTimes[n - 1] - this.frameTimes[0]);
  }
  get avgInferenceMs(): number | null { return this.inference.length ? mean(this.inference) : null; }
  get avgWorkerMs(): number | null { return this.worker.length ? mean(this.worker) : null; }
  /** Main-thread busy time (landmark inference + canvas work) as a share of wall-clock time since the first frame. */
  cpuBusyPct(now: number): number | null {
    if (this.sinceMs === null || now <= this.sinceMs) return null;
    return (this.busyMs / (now - this.sinceMs)) * 100;
  }
  memoryMB(): number | null {
    const m = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
    return m ? m.usedJSHeapSize / 1048576 : null;
  }
}

export function assetSizes(): AssetInfo[] {
  return (performance.getEntriesByType('resource') as PerformanceResourceTiming[])
    .filter((e) => /\.(js|css|wasm|task|html)(\?|$)/.test(e.name) || e.name.endsWith('/'))
    .map((e) => ({ name: e.name.replace(location.origin, ''), transfer: e.transferSize, encoded: e.encodedBodySize, decoded: e.decodedBodySize, ms: e.duration }));
}

/** Cross-origin requests observed by the browser this page load (verifies the "no upload" claim). */
export function crossOriginRequests(): string[] {
  return (performance.getEntriesByType('resource') as PerformanceResourceTiming[])
    .map((e) => e.name).filter((n) => { try { return new URL(n).origin !== location.origin; } catch { return false; } });
}

export function capabilities(): Record<string, boolean> {
  const wasmSimd = (() => {
    try { return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11])); } catch { return false; }
  })();
  return {
    'Secure context (HTTPS)': window.isSecureContext,
    'Camera API': !!navigator.mediaDevices?.getUserMedia,
    'Web Workers': typeof Worker !== 'undefined',
    'WebAssembly': typeof WebAssembly !== 'undefined',
    'WASM SIMD': wasmSimd,
    'WebGPU (optional)': 'gpu' in navigator,
    'WebCrypto': !!crypto?.subtle,
    'IndexedDB': typeof indexedDB !== 'undefined',
    'WebAuthn (optional)': typeof PublicKeyCredential !== 'undefined',
    'requestVideoFrameCallback': 'requestVideoFrameCallback' in HTMLVideoElement.prototype
  };
}
