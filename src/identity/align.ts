/** ArcFace/SFace 112x112 reference landmarks: left eye, right eye, nose tip, mouth left, mouth right. */
export const TEMPLATE_112: [number, number][] = [
  [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]
];

export interface Similarity { c: number; s: number; tx: number; ty: number }

/** Five points from the 478-point MediaPipe mesh (normalised x,y pairs), in pixels, ordered image-left to image-right. */
export function fivePoints(lm: ArrayLike<number>, w: number, h: number): [number, number][] {
  const p = (i: number): [number, number] => [lm[i * 2] * w, lm[i * 2 + 1] * h];
  const eyes = [p(468), p(473)].sort((a, b) => a[0] - b[0]);
  const mouth = [p(61), p(291)].sort((a, b) => a[0] - b[0]);
  return [eyes[0], eyes[1], p(1), mouth[0], mouth[1]];
}

/** Least-squares similarity transform (scale, rotation, translation) mapping src onto dst: dst = R*src + t. */
export function similarity(src: [number, number][], dst: [number, number][]): Similarity {
  const n = src.length;
  let msx = 0, msy = 0, mdx = 0, mdy = 0;
  for (let i = 0; i < n; i++) { msx += src[i][0]; msy += src[i][1]; mdx += dst[i][0]; mdy += dst[i][1]; }
  msx /= n; msy /= n; mdx /= n; mdy /= n;
  let a = 0, b = 0, norm = 0;
  for (let i = 0; i < n; i++) {
    const sx = src[i][0] - msx, sy = src[i][1] - msy, dx = dst[i][0] - mdx, dy = dst[i][1] - mdy;
    a += sx * dx + sy * dy; b += sx * dy - sy * dx; norm += sx * sx + sy * sy;
  }
  if (norm < 1e-9) throw new Error('degenerate landmarks');
  const c = a / norm, s = b / norm;
  return { c, s, tx: mdx - (c * msx - s * msy), ty: mdy - (s * msx + c * msy) };
}

export function apply(t: Similarity, x: number, y: number): [number, number] {
  return [t.c * x - t.s * y + t.tx, t.s * x + t.c * y + t.ty];
}

/** Rough usability check: eyes level enough, face large enough for a 112 px crop. */
export function alignQuality(pts: [number, number][], t: Similarity): { ok: boolean; reason: string } {
  const eyeDist = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]);
  const scale = Math.hypot(t.c, t.s);
  if (eyeDist < 28) return { ok: false, reason: 'face too small or far away' };
  if (scale > 2.2) return { ok: false, reason: 'face too small (would be upscaled a lot)' };
  return { ok: true, reason: 'ok' };
}

/** Draws the aligned 112x112 face from a video/canvas source. */
export function alignedCrop(src: CanvasImageSource, lm: ArrayLike<number>, w: number, h: number, out: HTMLCanvasElement | OffscreenCanvas): ImageData | null {
  const pts = fivePoints(lm, w, h);
  const t = similarity(pts, TEMPLATE_112);
  if (!alignQuality(pts, t).ok) return null;
  out.width = 112; out.height = 112;
  const ctx = out.getContext('2d', { willReadFrequently: true }) as CanvasRenderingContext2D;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, 112, 112);
  ctx.setTransform(t.c, t.s, -t.s, t.c, t.tx, t.ty);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, 0, 0, w, h);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  return ctx.getImageData(0, 0, 112, 112);
}
