import { describe, expect, it } from 'vitest';
import { parseOutputs, l2 } from '../../src/identity/student';

const r = (n: number, f: (i: number) => number): Float32Array => Float32Array.from({ length: n }, (_, i) => f(i));

describe('student output parsing', () => {
  it('normalizes the embedding', () => {
    const raw = [r(512, (i) => (i === 0 ? 3 : 0)), r(478 * 3, () => 0.5), r(3, () => 0), r(1, () => 0), r(5, () => 0), r(6, () => 0), r(4, () => 0), r(28 * 28, () => 0.5)];
    const out = parseOutputs(raw);
    expect(out.emb.length).toBe(512);
    expect(out.emb[0]).toBeCloseTo(1, 6);
    let s = 0; for (const a of out.emb) s += a * a;
    expect(s).toBeCloseTo(1, 5);
  });

  it('softmaxes pad logits and sigmoids quality', () => {
    const raw = [r(512, () => 0.1), r(478 * 3, () => 0), r(3, (i) => [0, 4, 0][i]), r(1, () => 2.1972246), r(5, () => 0), r(6, () => 0), r(4, () => 0), r(28 * 28, () => 0.5)];
    const out = parseOutputs(raw);
    expect(out.pad[1]).toBeGreaterThan(0.95);
    let s = 0; for (const a of out.pad) s += a;
    expect(s).toBeCloseTo(1, 6);
    expect(out.qual).toBeCloseTo(0.9, 3);
  });

  it('keeps det and attr raw and rejects wrong output counts', () => {
    const raw = [r(512, () => 0.1), r(478 * 3, () => 0), r(3, () => 0), r(1, () => 0), r(5, (i) => i), r(6, (i) => -i), r(4, () => 10), r(28 * 28, (i) => i / 784)];
    const out = parseOutputs(raw);
    expect(Array.from(out.det)).toEqual([0, 1, 2, 3, 4]);
    expect(Array.from(out.attr).map((v) => v + 0)).toEqual([0, -1, -2, -3, -4, -5]);
    expect(1 / out.attr[0]).toBe(-Infinity); // raw sign preserved
    expect(out.occ[0]).toBeCloseTo(1, 3); // sigmoid(10)
    expect(out.depth.length).toBe(28 * 28);
    expect(out.depth[783]).toBeCloseTo(783 / 784, 6);
    expect(() => parseOutputs(raw.slice(0, 7))).toThrow();
  });

  it('l2 handles the zero vector', () => {
    const z = l2(r(4, () => 0));
    expect(Array.from(z)).toEqual([0, 0, 0, 0]);
  });
});
