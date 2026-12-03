import { describe, expect, it } from 'vitest';
import { ACTION_POOL, ChallengeSession, generateSequence } from '../../src/active-liveness/challenge';
import { secureInt } from '../../src/core/util';

describe('challenge generation', () => {
  it('uses distinct actions from the pool and is not a fixed sequence', () => {
    const seen = new Set<string>();
    for (let i = 0; i < 60; i++) {
      const s = generateSequence(3);
      expect(new Set(s).size).toBe(3);
      s.forEach((a) => expect(ACTION_POOL).toContain(a));
      seen.add(s.join(','));
    }
    expect(seen.size).toBeGreaterThan(15);
  });
  it('secureInt is uniform enough and in range', () => {
    const c = new Array(5).fill(0);
    for (let i = 0; i < 5000; i++) c[secureInt(5)]++;
    c.forEach((n) => expect(n).toBeGreaterThan(800));
    expect(() => secureInt(0)).toThrow();
  });
  it('every session has a unique nonce', () => {
    const n = new Set(Array.from({ length: 50 }, () => new ChallengeSession(0).nonce));
    expect(n.size).toBe(50);
  });
});

describe('challenge session verification', () => {
  const mk = () => new ChallengeSession(0, 3, 8000, 60000);
  it('accepts in-order completion within the window', () => {
    const s = mk(); const c = s.issueNext(0)!;
    expect(s.complete(s.nonce, 0, c.action, 3000)).toEqual({ ok: true });
    expect(s.issueNext(3000)!.seq).toBe(1);
  });
  it('rejects expired challenges', () => {
    const s = mk(); const c = s.issueNext(0)!;
    expect(s.isExpired(8001)).toBe(true);
    expect(s.complete(s.nonce, 0, c.action, 8001)).toEqual({ ok: false, reason: 'expired' });
  });
  it('rejects a replayed completion', () => {
    const s = mk(); const c = s.issueNext(0)!;
    s.complete(s.nonce, 0, c.action, 1000); s.issueNext(1000);
    expect(s.complete(s.nonce, 0, c.action, 1500)).toEqual({ ok: false, reason: 'replayed' });
  });
  it('rejects out-of-order, wrong nonce, wrong action and not-yet-issued', () => {
    const s = mk(); const c = s.issueNext(0)!;
    expect(s.complete(s.nonce, 1, s.items[1].action, 1000)).toEqual({ ok: false, reason: 'order' });
    expect(s.complete('deadbeef', 0, c.action, 1000)).toEqual({ ok: false, reason: 'nonce' });
    const other = ACTION_POOL.find((a) => a !== c.action)!;
    expect(s.complete(s.nonce, 0, other, 1000)).toEqual({ ok: false, reason: 'action' });
    const s2 = mk();
    expect(s2.complete(s2.nonce, 0, s2.items[0].action, 100)).toEqual({ ok: false, reason: 'not-issued' });
  });
  it('a challenge never outlives the session cap', () => {
    const s = new ChallengeSession(0, 2, 8000, 5000); const c = s.issueNext(4000)!;
    expect(c.expiresAt).toBe(5000);
  });
});
