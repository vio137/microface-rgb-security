import type { ChallengeAction } from '../core/types';
import { secureInt, secureNonce } from '../core/util';

export const ACTION_POOL: ChallengeAction[] = [
  'turn_left', 'turn_right', 'look_up', 'tilt_head', 'smile', 'raise_brows'
];

export const ACTION_TEXT: Record<ChallengeAction, string> = {
  turn_left: 'Turn your head to your left',
  turn_right: 'Turn your head to your right',
  look_up: 'Tilt your chin up',
  tilt_head: 'Tilt your head to one side',
  smile: 'Smile',
  raise_brows: 'Raise your eyebrows'
};

export interface Challenge {
  seq: number;
  action: ChallengeAction;
  issuedAt: number | null;
  expiresAt: number | null;
}

export type CompleteResult = { ok: true } | { ok: false; reason: 'nonce' | 'expired' | 'replayed' | 'order' | 'not-issued' | 'action' };

/** Uniform random sequence without immediate repeats, drawn from a CSPRNG (Fisher-Yates with rejection sampling). */
export function generateSequence(n: number, rng: Crypto = globalThis.crypto): ChallengeAction[] {
  if (n < 1 || n > ACTION_POOL.length) throw new RangeError('bad challenge length');
  const pool = [...ACTION_POOL];
  for (let i = pool.length - 1; i > 0; i--) {
    const j = secureInt(i + 1, rng);
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  return pool.slice(0, n); // distinct actions: also means no immediate repeat
}

/**
 * One authentication attempt: unique nonce, sequence numbers, per-challenge expiry and single use.
 * The sequence lives only in memory for this attempt and is never persisted.
 */
export class ChallengeSession {
  readonly nonce: string;
  readonly items: Challenge[];
  private consumed = new Set<number>();
  private next = 0;
  readonly createdAt: number;

  constructor(
    now: number,
    readonly count = 3,
    readonly windowMs = 12000,
    readonly sessionMaxMs = 150000,
    rng: Crypto = globalThis.crypto
  ) {
    this.nonce = secureNonce(16, rng);
    this.createdAt = now;
    this.items = generateSequence(count, rng).map((action, seq) => ({ seq, action, issuedAt: null, expiresAt: null }));
  }

  /** Issue the next challenge (starts its expiry clock). Returns null when all are complete. */
  issueNext(now: number): Challenge | null {
    const c = this.items[this.next];
    if (!c) return null;
    if (c.issuedAt === null) { c.issuedAt = now; c.expiresAt = Math.min(now + this.windowMs, this.createdAt + this.sessionMaxMs); }
    return c;
  }

  current(): Challenge | null { return this.items[this.next] ?? null; }

  isExpired(now: number): boolean { return this.windowExpired(now) || this.sessionExpired(now); }

  /** The per-challenge response window ran out (the whole attempt may still be alive). */
  windowExpired(now: number): boolean {
    const c = this.current();
    return !!c && c.expiresAt !== null && now > c.expiresAt;
  }

  /** The absolute cap for the whole attempt ran out. */
  sessionExpired(now: number): boolean { return now > this.createdAt + this.sessionMaxMs; }

  /** Put the current challenge back to un-issued so the engine can re-issue it with a fresh window. */
  resetCurrent(): void {
    const c = this.current();
    if (c) { c.issuedAt = null; c.expiresAt = null; }
  }

  get done(): boolean { return this.next >= this.items.length; }

  /** Verify and consume a claimed completion. Rejects wrong nonce, expiry, replays and out-of-order claims. */
  complete(nonce: string, seq: number, action: ChallengeAction, now: number): CompleteResult {
    if (nonce !== this.nonce) return { ok: false, reason: 'nonce' };
    if (this.consumed.has(seq)) return { ok: false, reason: 'replayed' };
    const c = this.items[seq];
    if (!c || seq !== this.next) return { ok: false, reason: 'order' };
    if (c.issuedAt === null || c.expiresAt === null) return { ok: false, reason: 'not-issued' };
    if (now > c.expiresAt) return { ok: false, reason: 'expired' };
    if (action !== c.action) return { ok: false, reason: 'action' };
    this.consumed.add(seq);
    this.next++;
    return { ok: true };
  }
}
