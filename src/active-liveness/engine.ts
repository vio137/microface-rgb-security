import type { ChallengeAction, Evidence, FrameSample } from '../core/types';
import { evidence, unknown } from '../core/types';
import { median } from '../core/util';
import { browLevel, pitchIndex, rollDeg, smileLevel, yawIndex } from '../face/landmarks';
import { Challenge, ChallengeSession } from './challenge';

/** Thresholds are uncalibrated starting values: see docs/VALIDATION.md. */
export const THRESH = { yaw: 0.07, pitch: 0.05, roll: 12, blink: 0.55, smile: 0.5, brow: 0.5 };

/** Minimum real time from the last at-rest frame to reaching the target (a one-frame teleport is rejected). */
export const MIN_RAMP_MS = 70;

export interface Baseline { yaw: number; pitch: number; roll: number }

export function poseOf(f: FrameSample): { yaw: number; pitch: number; roll: number } | null {
  if (!f.lm || f.faces !== 1) return null;
  return { yaw: yawIndex(f.lm), pitch: pitchIndex(f.lm), roll: rollDeg(f.lm) };
}

/** Normalised response of an action: >= 1 means the action is performed. */
export function actionLevel(action: ChallengeAction, f: FrameSample, b: Baseline): number {
  const p = poseOf(f);
  if (!p) return 0;
  switch (action) {
    case 'turn_left': return (p.yaw - b.yaw) / THRESH.yaw;
    case 'turn_right': return -(p.yaw - b.yaw) / THRESH.yaw;
    case 'look_up': return -(p.pitch - b.pitch) / THRESH.pitch;
    case 'tilt_head': return Math.abs(p.roll - b.roll) / THRESH.roll;
    case 'smile': return smileLevel(f.blend) / THRESH.smile;
    case 'raise_brows': return browLevel(f.blend) / THRESH.brow;
  }
}

const HEAD: ChallengeAction[] = ['turn_left', 'turn_right', 'look_up', 'tilt_head'];
export interface StepResult { seq: number; action: ChallengeAction; ok: boolean; reason: string; onsetMs?: number; peak?: number }

interface StepState {
  phase: 'release' | 'armed' | 'rising' | 'holding';
  trail: number;       // frames with level > 0.25 before crossing
  holdStart: number | null;
  holdFrames: number;
  onsetAt: number | null;
  peak: number;
  wrongFrames: number;
  coarse: boolean;     // reached target without an intermediate frame (slow camera): demands a longer hold
  restT: number;       // time of the last frame still at rest (level <= 0.4)
}

/**
 * Active challenge-response verifier. Feed frames with `push`. It checks the right action, in the right
 * order, a human-plausible reaction time, a gradual trajectory (not a single-frame jump), expiry and freshness.
 */
export class ActiveLivenessEngine {
  private baseline: Baseline | null = null;
  private baseSamples: Baseline[] = [];
  private st: StepState = this.fresh();
  readonly results: StepResult[] = [];
  failed: string | null = null;
  started = false;
  /** Attempts used on the current challenge (first try + retries). */
  retries = 0;
  /** No new prompt is issued before this time: the get-ready pause between prompts. */
  readyUntil = 0;
  /** Why the current challenge is being retried, or null on the first attempt. */
  lastRetry: string | null = null;

  constructor(readonly session: ChallengeSession, private minReactionMs = 150, private maxAttempts = 3, private readyDelayMs = 1800) {}

  private fresh(): StepState {
    return { phase: 'release', trail: 0, holdStart: null, holdFrames: 0, onsetAt: null, peak: 0, wrongFrames: 0, coarse: false, restT: -1 };
  }

  get hasBaseline(): boolean { return this.baseline !== null; }

  /** Learn the neutral pose from a few single-face frames before the first challenge. */
  calibrate(f: FrameSample): boolean {
    const p = poseOf(f);
    if (!p) return false;
    this.baseSamples.push(p);
    if (this.baseSamples.length >= 6) {
      this.baseline = {
        yaw: median(this.baseSamples.map((s) => s.yaw)),
        pitch: median(this.baseSamples.map((s) => s.pitch)),
        roll: median(this.baseSamples.map((s) => s.roll))
      };
      return true;
    }
    return false;
  }

  push(f: FrameSample): void {
    if (this.failed || this.session.done || !this.baseline) return;
    const now = f.t;
    let ch = this.session.current();
    if (!ch) return;
    if (ch.issuedAt === null) {
      if (now < this.readyUntil) return; // get-ready pause: never fire prompts back to back
      ch = this.session.issueNext(now); this.st = this.fresh(); this.started = true; if (!ch) return;
    }
    if (this.session.sessionExpired(now)) { this.fail(ch.seq, ch.action, 'expired'); return; }
    if (this.session.windowExpired(now)) { this.attempt(ch, now, 'expired'); return; }

    const lvl = actionLevel(ch.action, f, this.baseline);
    const s = this.st;
    s.peak = Math.max(s.peak, lvl);

    // The wrong head movement performed instead of the requested action breaks the expected order.
    if (HEAD.includes(ch.action) && f.lm && f.faces === 1) {
      for (const other of HEAD) {
        if (other === ch.action) continue;
        if (actionLevel(other, f, this.baseline) > 1.6 && lvl < 0.4) s.wrongFrames++;
      }
      if (s.wrongFrames >= 8) { this.attempt(ch, now, 'wrong-action'); return; }
    }

    if (s.phase === 'release') {
      s.restT = now;
      if (lvl < 0.4) s.phase = 'armed';
      return;
    }
    if (s.phase === 'armed') {
      if (lvl <= 0.4) s.restT = now;
      if (lvl > 0.4) { s.phase = 'rising'; s.onsetAt = now; s.trail = lvl < 1 ? 1 : 0; if (now - (ch.issuedAt ?? now) < this.minReactionMs) { this.attempt(ch, now, 'too-fast'); return; } }
      return;
    }
    if (s.phase === 'rising') {
      if (lvl < 0.25) { s.phase = 'armed'; s.trail = 0; return; }
      if (lvl >= 1) {
        // require a gradual ramp (>= 1 intermediate frame between rest and the target), not a one-frame jump
        // Frame-rate independent: either an intermediate frame was seen, or the move from rest to target took
        // at least MIN_RAMP_MS of real time. A genuine fast move on a ~12 FPS camera can skip the intermediate frame.
        if (s.trail < 1 && now - s.restT < MIN_RAMP_MS) { this.attempt(ch, now, 'no-trajectory'); return; }
        s.coarse = s.trail < 1; s.phase = 'holding'; s.holdStart = now; s.holdFrames = 1;
      } else s.trail++;
      return;
    }
    if (s.phase === 'holding') {
      if (lvl >= 1) {
        s.holdFrames++;
        const needMs = 120 * (s.coarse ? 2 : 1);
        if (s.holdFrames >= (s.coarse ? 3 : 2) && now - (s.holdStart ?? now) >= needMs) {
          const r = this.session.complete(this.session.nonce, ch.seq, ch.action, now);
          if (!r.ok) { this.attempt(ch, now, r.reason); return; }
          this.results.push({ seq: ch.seq, action: ch.action, ok: true, reason: 'done', onsetMs: (s.onsetAt ?? now) - (ch.issuedAt ?? now), peak: s.peak });
          this.st = this.fresh();
          this.retries = 0;
          this.lastRetry = null;
          this.readyUntil = now + this.readyDelayMs; // pause so the user can read and reset before the next prompt
        }
      } else { s.phase = 'rising'; s.holdFrames = 0; }
    }
  }

  /** One attempt missed: record it, then re-issue the same challenge with a fresh window; only fail after maxAttempts. */
  private attempt(ch: Challenge, now: number, reason: string): void {
    this.retries++;
    if (this.retries >= this.maxAttempts) { this.fail(ch.seq, ch.action, reason); return; }
    this.results.push({ seq: ch.seq, action: ch.action, ok: false, reason });
    this.lastRetry = reason;
    this.session.resetCurrent();
    this.st = this.fresh();
    this.readyUntil = now + 1200; // short breather, then the same prompt comes back
  }

  private fail(seq: number, action: ChallengeAction, reason: string): void {
    this.failed = reason;
    this.results.push({ seq, action, ok: false, reason });
  }

  evidence(): Evidence {
    const m = { done: this.results.filter((r) => r.ok).length, total: this.session.count, nonce: this.session.nonce.slice(0, 8) };
    if (this.failed) return evidence('ActiveLivenessEngine', 'FAIL', `challenge failed: ${this.failed}`, 0, m);
    if (this.session.done) return evidence('ActiveLivenessEngine', 'PASS', 'all challenges completed in order', 1, m);
    if (!this.baseline) return unknown('ActiveLivenessEngine', 'calibrating neutral pose', m);
    return unknown('ActiveLivenessEngine', 'challenge in progress', m);
  }
}
