import type { Evidence, Profile, State } from '../core/types';

export interface RiskInput {
  face: Evidence; passive: Evidence; active: Evidence; pad: Evidence; deepfake: Evidence;
  rppg: Evidence; scenelock: Evidence; temporal: Evidence; capture: Evidence; identity: Evidence;
}
export type EngineKey = keyof RiskInput;

export interface Decision {
  state: 'PASS' | 'FAIL' | 'UNKNOWN';
  profile: Profile;
  livenessVerified: boolean;
  identityVerified: boolean;
  /** Display-only 0..1 summary. The decision never comes from this number. */
  risk: number;
  disagreement: number;
  reasons: string[];
  label: string;
}

/** Engines whose FAIL always rejects, regardless of everything else. */
const MANDATORY_REJECT: EngineKey[] = ['face', 'capture', 'temporal', 'active', 'pad', 'passive', 'deepfake', 'scenelock'];

export const REQUIRED: Record<Profile, EngineKey[]> = {
  STANDARD: ['face', 'active'],
  HIGH: ['face', 'active', 'passive', 'pad', 'temporal'],
  MAXIMUM: ['face', 'active', 'passive', 'pad', 'temporal', 'capture', 'scenelock', 'deepfake', 'identity']
};

/** Staged rule engine: mandatory rejections, then required evidence per profile, then uncertainty. Never averages scores. */
export function decide(input: RiskInput, profile: Profile): Decision {
  const reasons: string[] = [];
  const states = (Object.keys(input) as EngineKey[]).map((k) => ({ k, s: input[k].state }));

  for (const k of MANDATORY_REJECT) {
    if (input[k].state === 'FAIL') reasons.push(`${input[k].engine}: ${input[k].reason}`);
  }
  // identity mismatch is a rejection only when a model produced it
  if (input.identity.state === 'FAIL') reasons.push(`${input.identity.engine}: ${input.identity.reason}`);

  const decided = states.filter((x) => x.s === 'PASS' || x.s === 'FAIL');
  const fails = decided.filter((x) => x.s === 'FAIL').length;
  const disagreement = decided.length ? Math.min(fails, decided.length - fails) / (decided.length / 2) : 0;
  const risk = riskScore(input);

  if (reasons.length) {
    return { state: 'FAIL', profile, livenessVerified: false, identityVerified: false, risk: Math.max(risk, 0.8), disagreement, reasons, label: 'REJECTED' };
  }

  const missing: string[] = [];
  for (const k of REQUIRED[profile]) {
    const e = input[k];
    if (e.state !== 'PASS') missing.push(`${e.engine} is ${e.state}${e.reason ? ` (${e.reason})` : ''}`);
  }
  const identityVerified = input.identity.state === 'PASS';
  if (missing.length) {
    return { state: 'UNKNOWN', profile, livenessVerified: false, identityVerified, risk, disagreement, reasons: missing, label: 'NOT ENOUGH EVIDENCE' };
  }
  return {
    state: 'PASS', profile, livenessVerified: true, identityVerified, risk, disagreement,
    reasons: identityVerified ? [] : ['Identity was not verified: no recognition model is installed. This confirms a live face, not who it is.'],
    label: identityVerified ? 'LIVE + IDENTITY MATCH' : 'LIVE FACE (IDENTITY NOT VERIFIED)'
  };
}

const W: Record<EngineKey, number> = { face: 1, passive: 1, active: 2, pad: 2, deepfake: 0.5, rppg: 0.25, scenelock: 1, temporal: 1.5, capture: 0.5, identity: 1 };
function riskScore(input: RiskInput): number {
  let num = 0, den = 0;
  for (const k of Object.keys(input) as EngineKey[]) {
    const s: State = input[k].state;
    if (s === 'UNAVAILABLE') continue;
    den += W[k];
    num += W[k] * (s === 'PASS' ? 0 : s === 'UNKNOWN' ? 0.5 : 1);
  }
  return den ? Math.round((num / den) * 100) / 100 : 1;
}
