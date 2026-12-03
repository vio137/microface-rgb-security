import { describe, expect, it } from 'vitest';
import { ChallengeSession } from '../../src/active-liveness/challenge';
import { ActiveLivenessEngine } from '../../src/active-liveness/engine';
import type { ChallengeAction } from '../../src/core/types';
import { frame, type FaceOpts } from '../helpers';

const target = (a: ChallengeAction, k: number): FaceOpts => {
  switch (a) {
    case 'turn_left': return { yaw: 28 * k };
    case 'turn_right': return { yaw: -28 * k };
    case 'look_up': return { pitch: 18 * k };
    case 'tilt_head': return { roll: 25 * k };
    case 'close_eyes': return { blink: 0.05 + 0.9 * k };
    case 'smile': return { smile: 0.02 + 0.9 * k };
    case 'raise_brows': return { brow: 0.05 + 0.9 * k };
  }
};

function run(session: ChallengeSession, behave: (a: ChallengeAction, step: number, t: number) => FaceOpts | null, maxMs = 90000, dt = 100) {
  const eng = new ActiveLivenessEngine(session);
  let t = 0;
  for (let i = 0; i < 8; i++, t += dt) eng.calibrate(frame(t, {}));
  const start = t;
  while (t - start < maxMs && !eng.failed && !session.done) {
    const ch = session.current();
    const opts = behave(ch?.action ?? 'smile', ch?.seq ?? 0, t - (ch?.issuedAt ?? t));
    eng.push(frame(t, opts ?? {}));
    t += dt;
  }
  return eng;
}

// a person: neutral 0.6s, ramps up over 0.8s, holds 0.6s, then stays
const human = (a: ChallengeAction, _s: number, since: number): FaceOpts => {
  const k = since < 700 ? 0 : Math.min(1, (since - 700) / 800);
  return target(a, k);
};

describe('ActiveLivenessEngine', () => {
  it('PASSes when the user performs every random challenge in order', () => {
    for (let r = 0; r < 12; r++) {
      const e = run(new ChallengeSession(0, 3), human);
      expect(e.evidence().state).toBe('PASS');
      expect(e.results.filter((x) => x.ok).length).toBe(3);
    }
  });
  it('does nothing before neutral calibration and is UNKNOWN while pending', () => {
    const e = new ActiveLivenessEngine(new ChallengeSession(0, 2));
    expect(e.evidence().state).toBe('UNKNOWN');
  });
  it('FAILs on expiry when the user does nothing', () => {
    const e = run(new ChallengeSession(0, 2, 3000), () => ({}), 10000);
    expect(e.evidence().state).toBe('FAIL');
    expect(e.failed).toBe('expired');
  });
  it('FAILs an instant jump with no gradual trajectory on a fast camera (spliced/injected frames)', () => {
    const e = run(new ChallengeSession(0, 2), (a, _s, since) => target(a, since < 700 ? 0 : 1), 90000, 33);
    expect(e.failed).toBe('no-trajectory');
  });
  it('PASSes a genuinely fast move on a slow (~10 FPS) camera that skips the intermediate frame', () => {
    const e = run(new ChallengeSession(0, 2), (a, _s, since) => target(a, since < 700 ? 0 : 1), 90000, 100);
    expect(e.evidence().state).toBe('PASS');
  });
  it('FAILs when the response is faster than a human could react', () => {
    const e = run(new ChallengeSession(0, 2), (a, _s, since) => target(a, Math.min(1, since / 60)));
    expect(['too-fast', 'no-trajectory']).toContain(e.failed);
  });
  it('FAILs when a different head movement is performed instead', () => {
    const s = new ChallengeSession(0, 2);
    // force a head challenge first
    s.items[0].action = 'turn_left';
    const e = run(s, (_a, _s, since) => target('turn_right', since < 700 ? 0 : Math.min(1, (since - 700) / 800)));
    expect(e.failed).toBe('wrong-action');
  });
  it('does not accept a pre-held action: user must release first', () => {
    const s = new ChallengeSession(0, 2); s.items[0].action = 'smile';
    const e = run(s, (a) => target(a, a === 'smile' ? 1 : 0), 4000);
    expect(e.evidence().state).not.toBe('PASS');
  });
});
