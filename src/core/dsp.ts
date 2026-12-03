/** Small, allocation-light DSP helpers. All pure functions so they run in workers and in unit tests. */

export function toGray(rgba: Uint8ClampedArray | Uint8Array, out?: Uint8Array): Uint8Array {
  const n = rgba.length >> 2;
  const g = out && out.length === n ? out : new Uint8Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) g[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
  return g;
}

/** FNV-1a over raw 8-bit luma. Any pixel change gives a different hash: used for duplicate-frame detection. */
export function hashGray(g: Uint8Array): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < g.length; i++) {
    h ^= g[i];
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

export function laplacianVar(g: Uint8Array, w: number, h: number, x0 = 1, y0 = 1, x1 = w - 1, y1 = h - 1): number {
  let s = 0, s2 = 0, n = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = y * w + x;
      const v = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w];
      s += v; s2 += v * v; n++;
    }
  }
  if (!n) return 0;
  const m = s / n;
  return s2 / n - m * m;
}

/** In-place iterative radix-2 complex FFT. */
export function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { const tr = re[i]; re[i] = re[j]; re[j] = tr; const ti = im[i]; im[i] = im[j]; im[j] = ti; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

export interface SpectrumStats { hfRatio: number; moirePeak: number }

/**
 * 2D spectrum statistics of a square gray patch (power-of-two side).
 * hfRatio: share of non-DC power at radial frequency > 0.25 cycles/pixel.
 * moirePeak: largest spectral bin relative to the mean power of its own radial ring (isolated spikes
 * suggest periodic structure such as a display pixel grid or moire; natural skin gives a smooth decay).
 */
export function spectrumStats(g: Uint8Array, n: number): SpectrumStats {
  const re = new Float64Array(n * n), im = new Float64Array(n * n);
  const win = new Float64Array(n);
  for (let i = 0; i < n; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  let mean = 0;
  for (let i = 0; i < n * n; i++) mean += g[i];
  mean /= n * n;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) re[y * n + x] = (g[y * n + x] - mean) * win[y] * win[x];
  const rr = new Float64Array(n), ri = new Float64Array(n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) { rr[x] = re[y * n + x]; ri[x] = im[y * n + x]; }
    fft(rr, ri);
    for (let x = 0; x < n; x++) { re[y * n + x] = rr[x]; im[y * n + x] = ri[x]; }
  }
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) { rr[y] = re[y * n + x]; ri[y] = im[y * n + x]; }
    fft(rr, ri);
    for (let y = 0; y < n; y++) { re[y * n + x] = rr[y]; im[y * n + x] = ri[y]; }
  }
  const half = n >> 1;
  const ringSum = new Float64Array(half + 1), ringCnt = new Float64Array(half + 1);
  const P = new Float64Array(n * n);
  let total = 0, hf = 0;
  for (let y = 0; y < n; y++) {
    const fy = y <= half ? y : y - n;
    for (let x = 0; x < n; x++) {
      const fx = x <= half ? x : x - n;
      const r = Math.hypot(fx, fy);
      const p = re[y * n + x] ** 2 + im[y * n + x] ** 2;
      P[y * n + x] = p;
      const ri2 = Math.round(r);
      if (ri2 >= 3 && ri2 <= half) { ringSum[ri2] += p; ringCnt[ri2]++; total += p; if (r / n > 0.25) hf += p; }
    }
  }
  let peak = 0;
  for (let y = 0; y < n; y++) {
    const fy = y <= half ? y : y - n;
    for (let x = 0; x < n; x++) {
      const fx = x <= half ? x : x - n;
      const ri2 = Math.round(Math.hypot(fx, fy));
      if (ri2 < 8 || ri2 > half * 0.9) continue;
      const mu = ringSum[ri2] / Math.max(1, ringCnt[ri2]);
      if (mu > 1e-9) peak = Math.max(peak, P[y * n + x] / mu);
    }
  }
  return { hfRatio: total > 0 ? hf / total : 0, moirePeak: peak };
}

/** Best integer translation (dx,dy) of `cur` relative to `prev` over pixels selected by `mask`. */
export function globalShift(
  prev: Uint8Array, cur: Uint8Array, w: number, h: number,
  mask: (x: number, y: number) => boolean, range = 3, stride = 2
): { dx: number; dy: number; sad: number } {
  let best = Infinity, bdx = 0, bdy = 0;
  for (let dy = -range; dy <= range; dy++) {
    for (let dx = -range; dx <= range; dx++) {
      let sad = 0, n = 0;
      for (let y = range; y < h - range; y += stride) {
        for (let x = range; x < w - range; x += stride) {
          if (!mask(x, y)) continue;
          sad += Math.abs(cur[y * w + x] - prev[(y - dy) * w + (x - dx)]);
          n++;
        }
      }
      if (!n) return { dx: 0, dy: 0, sad: 0 };
      sad /= n;
      if (sad < best - 1e-9 || (Math.abs(sad - best) < 1e-9 && Math.abs(dx) + Math.abs(dy) < Math.abs(bdx) + Math.abs(bdy))) {
        best = sad; bdx = dx; bdy = dy;
      }
    }
  }
  return { dx: bdx, dy: bdy, sad: best };
}

/** Plain DFT-free spectral peak search for a 1-D signal (used by rPPG). Returns best frequency in Hz and SNR. */
export function dominantFrequency(sig: number[], fs: number, fLo: number, fHi: number): { f: number; snr: number } {
  const n = 1 << Math.ceil(Math.log2(Math.max(64, sig.length * 4)));
  const re = new Float64Array(n), im = new Float64Array(n);
  const m = sig.reduce((a, b) => a + b, 0) / sig.length;
  for (let i = 0; i < sig.length; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / Math.max(1, sig.length - 1));
    re[i] = (sig[i] - m) * w;
  }
  fft(re, im);
  const df = fs / n;
  let best = 0, bf = 0, tot = 0, cnt = 0;
  const lo = Math.max(1, Math.floor(fLo / df)), hi = Math.min(n / 2 - 1, Math.ceil(fHi / df));
  const pw: number[] = [];
  for (let k = lo; k <= hi; k++) { const p = re[k] ** 2 + im[k] ** 2; pw.push(p); tot += p; cnt++; if (p > best) { best = p; bf = k * df; } }
  if (!cnt || tot <= 0) return { f: 0, snr: 0 };
  // signal = power within +-0.1 Hz of the peak, noise = the rest of the band
  const band = Math.max(1, Math.round(0.1 / df));
  const kPeak = Math.round(bf / df) - lo;
  let sp = 0;
  for (let k = Math.max(0, kPeak - band); k <= Math.min(pw.length - 1, kPeak + band); k++) sp += pw[k];
  const noise = Math.max(1e-12, tot - sp);
  return { f: bf, snr: sp / noise };
}
