import { describe, expect, it } from 'vitest';
import { studentLmToXy, studentAttrToBlend, studentToFrameSignals } from '../../src/identity/student-adapter';
import type { StudentOutputs } from '../../src/identity/student';

const r = (n: number, f: (i: number) => number): Float32Array => Float32Array.from({ length: n }, (_, i) => f(i));

const outputs = (attr: number[]): StudentOutputs => ({
  emb: r(128, () => 0.01), lm: r(478 * 3, (i) => i / (478 * 3)), pad: r(3, (i) => [0.1, 0.8, 0.1][i]),
  qual: 0.9, det: r(5, () => 0), attr: Float32Array.from(attr), occ: r(4, () => 0), depth: r(28 * 28, () => 0.5),
});

describe('student adapters', () => {
  it('drops z from landmarks and keeps xy order', () => {
    const xy = studentLmToXy(r(478 * 3, (i) => i));
    expect(xy.length).toBe(956);
    expect(xy[0]).toBe(0); expect(xy[1]).toBe(1); expect(xy[2]).toBe(3);
    expect(() => studentLmToXy(r(10, () => 0))).toThrow();
  });

  it('maps open eyes to low blink and closed eyes to high blink', () => {
    const open = studentAttrToBlend(Float32Array.from([0.35, 0.35, 0, 0, 0, 0]));
    expect(open.eyeBlinkLeft).toBeCloseTo(0, 5);
    const closed = studentAttrToBlend(Float32Array.from([0.05, 0.05, 0, 0, 0, 0]));
    expect(closed.eyeBlinkLeft).toBeGreaterThan(0.85);
  });

  it('maps gaze and mouth to blendshape keys the engines read', () => {
    const b = studentAttrToBlend(Float32Array.from([0.3, 0.3, 0.25, 0, 0.25, 0.8]));
    expect(b.eyeLookOutLeft).toBeCloseTo(1, 5); // strong right gaze
    expect(b.eyeLookInRight).toBeCloseTo(1, 5);
    expect(b.jawOpen).toBeCloseTo(1, 5);
    expect(b.mouthSmileLeft).toBeCloseTo(0.8, 5);
  });

  it('rejects a wrong attr length', () => {
    expect(() => studentAttrToBlend(r(4, () => 0))).toThrow();
  });

  it('packages frame signals', () => {
    const s = studentToFrameSignals(outputs([0.3, 0.3, 0, 0, 0, 0]));
    expect(s.lm.length).toBe(956);
    expect(s.padReal).toBeCloseTo(0.8, 5);
    expect(s.quality).toBe(0.9);
    expect(s.blend.eyeBlinkLeft).toBeLessThan(0.2);
  });
});
