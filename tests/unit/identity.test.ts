import { describe, expect, it } from 'vitest';
import { alignQuality, apply, similarity, TEMPLATE_112 } from '../../src/identity/align';
import { ID_ALPHABET, IdentityRegistry, newId, THRESH } from '../../src/identity/registry';
import { MemoryKV } from '../../src/storage/kv';
import { SecureStorageEngine } from '../../src/storage/secure';

const rng = (seed: number) => () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; };
function unit(r: () => number, d = 128): number[] {
  const v = Array.from({ length: d }, () => r() * 2 - 1); const n = Math.hypot(...v); return v.map((x) => x / n);
}
/** A noisy sample of a "person" vector. */
function sample(base: number[], r: () => number, noise: number): number[] {
  const v = base.map((x) => x + (r() * 2 - 1) * noise); const n = Math.hypot(...v); return v.map((x) => x / n);
}
const mk = () => { const kv = new MemoryKV(); return { kv, reg: new IdentityRegistry(new SecureStorageEngine(kv), kv) }; };

describe('alignment', () => {
  it('recovers a known similarity transform', () => {
    const th = 0.3, sc = 2.0, tx = 15, ty = -7;
    const src = TEMPLATE_112.map(([x, y]) => [sc * (Math.cos(th) * x - Math.sin(th) * y) + tx, sc * (Math.sin(th) * x + Math.cos(th) * y) + ty] as [number, number]);
    const t = similarity(src, TEMPLATE_112);
    src.forEach((p, i) => { const q = apply(t, p[0], p[1]); expect(q[0]).toBeCloseTo(TEMPLATE_112[i][0], 3); expect(q[1]).toBeCloseTo(TEMPLATE_112[i][1], 3); });
  });
  it('rejects tiny faces', () => {
    const src = TEMPLATE_112.map(([x, y]) => [x * 0.2, y * 0.2] as [number, number]);
    expect(alignQuality(src, similarity(src, TEMPLATE_112)).ok).toBe(false);
  });
});

describe('IDs', () => {
  it('are 6 chars from the unambiguous alphabet and have no obvious bias', () => {
    const counts = new Map<string, number>();
    for (let i = 0; i < 20000; i++) { const id = newId(); expect(id).toMatch(/^[A-HJKM-NP-Z2-9]{6}$/); for (const c of id) counts.set(c, (counts.get(c) ?? 0) + 1); }
    expect(counts.size).toBe(ID_ALPHABET.length);
    const exp = (20000 * 6) / ID_ALPHABET.length;
    for (const n of counts.values()) expect(Math.abs(n - exp) / exp).toBeLessThan(0.1);
  });
});

describe('IdentityRegistry', () => {
  const r = rng(7);
  const alice = unit(r), bob = unit(r);
  it('enrolls, signs, verifies and identifies the same person again', async () => {
    const { reg } = mk();
    const res = await reg.enroll([0, 1, 2, 3, 4].map(() => sample(alice, r, 0.04)), 'Alice', 'm');
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.person.id).toMatch(/^[A-Z2-9]{6}$/);
    expect(await reg.verify(res.person)).toBe(true);
    const id = await reg.identify(sample(alice, r, 0.04));
    expect(id.state).toBe('MATCH');
    if (id.state === 'MATCH') expect(id.id).toBe(res.person.id);
  });
  it('refuses a duplicate enrollment and points to the existing ID', async () => {
    const { reg } = mk();
    const a = await reg.enroll([0, 1, 2, 3].map(() => sample(alice, r, 0.04)), 'Alice', 'm');
    const again = await reg.enroll([0, 1, 2, 3].map(() => sample(alice, r, 0.04)), 'Alice again', 'm');
    expect(again.ok).toBe(false);
    if (!again.ok && again.reason === 'duplicate' && a.ok) expect(again.existing.id).toBe(a.person.id);
    expect((await reg.list()).length).toBe(1);
  });
  it('keeps two different people separate with different IDs', async () => {
    const { reg } = mk();
    const a = await reg.enroll([0, 1, 2, 3].map(() => sample(alice, r, 0.04)), 'Alice', 'm');
    const b = await reg.enroll([0, 1, 2, 3].map(() => sample(bob, r, 0.04)), 'Bob', 'm');
    expect(a.ok && b.ok).toBe(true);
    if (a.ok && b.ok) {
      expect(a.person.id).not.toBe(b.person.id);
      const ia = await reg.identify(sample(alice, r, 0.04)); const ib = await reg.identify(sample(bob, r, 0.04));
      expect(ia.state === 'MATCH' && ia.id).toBe(a.person.id); expect(ib.state === 'MATCH' && ib.id).toBe(b.person.id);
    }
  });
  it('returns NO_MATCH for a stranger and EMPTY for an empty registry', async () => {
    const { reg } = mk();
    expect((await reg.identify(alice)).state).toBe('EMPTY');
    await reg.enroll([0, 1, 2, 3].map(() => sample(alice, r, 0.04)), 'Alice', 'm');
    expect((await reg.identify(unit(r))).state).toBe('NO_MATCH');
  });
  it('rejects inconsistent samples (two different people in one enrollment)', async () => {
    const { reg } = mk();
    const res = await reg.enroll([alice, alice, bob, bob].map((b) => sample(b, r, 0.02)), 'Mixed', 'm');
    expect(res.ok).toBe(false);
  });
  it('detects tampering with stored embeddings or ID', async () => {
    const { reg } = mk();
    const res = await reg.enroll([0, 1, 2, 3].map(() => sample(alice, r, 0.04)), 'Alice', 'm');
    if (!res.ok) throw new Error('enroll');
    expect(await reg.verify({ ...res.person, id: 'AAAAAA' })).toBe(false);
    const e = res.person.embeddings.map((x) => [...x]); e[0][0] += 0.2;
    expect(await reg.verify({ ...res.person, embeddings: e })).toBe(false);
  });
  it('rename and delete work; thresholds are sane', async () => {
    const { reg } = mk();
    const res = await reg.enroll([0, 1, 2, 3].map(() => sample(alice, r, 0.04)), 'Alice', 'm');
    if (!res.ok) throw new Error('enroll');
    expect(await reg.rename(res.person.id, 'Al')).toBe(true);
    expect((await reg.list())[0].label).toBe('Al');
    expect(await reg.verify((await reg.list())[0])).toBe(true);
    expect(await reg.remove(res.person.id)).toBe(true);
    expect((await reg.list()).length).toBe(0);
    expect(THRESH.duplicate).toBeLessThanOrEqual(THRESH.match);
  });
});
