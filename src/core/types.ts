/** Every engine returns structured evidence in one of four states. UNKNOWN is never PASS. */
export type State = 'PASS' | 'FAIL' | 'UNKNOWN' | 'UNAVAILABLE';

export type MetricValue = number | string | boolean | null;

export interface Evidence {
  engine: string;
  state: State;
  /** 0..1 confidence that the engine's check passed; null when no score is meaningful. */
  score: number | null;
  reason: string;
  metrics: Record<string, MetricValue>;
  /** True for engines whose thresholds are uncalibrated heuristics or research-grade. */
  experimental?: boolean;
}

export const evidence = (
  engine: string,
  state: State,
  reason: string,
  score: number | null = null,
  metrics: Record<string, MetricValue> = {},
  experimental = false
): Evidence => ({ engine, state, score, reason, metrics, experimental });

export const unavailable = (engine: string, reason: string): Evidence =>
  evidence(engine, 'UNAVAILABLE', reason);

export const unknown = (engine: string, reason: string, metrics: Record<string, MetricValue> = {}): Evidence =>
  evidence(engine, 'UNKNOWN', reason, null, metrics);

export interface Box { x: number; y: number; w: number; h: number }

/** Per-frame features, filled by the landmark engine (main thread) and the analysis worker. */
export interface FrameSample {
  /** performance.now() style milliseconds when this frame was captured/processed. */
  t: number;
  /** Media time in seconds from the video element when known. */
  mediaTime: number | null;
  /** Age of the frame (ms) between capture and processing when the browser reports it. */
  ageMs: number | null;
  faces: number;
  /** 478 landmarks as x,y pairs normalised to 0..1 (unmirrored camera coordinates). */
  lm: Float32Array | null;
  blend: Record<string, number>;
  box: Box | null;
  features: FrameFeatures | null;
}

/** Features computed in the worker from pixels. */
export interface FrameFeatures {
  hash: number;
  meanLum: number;
  faceMotion: [number, number];
  bgMotion: [number, number];
  bgResidual: number;
  sharp: number;
  hfRatio: number;
  moirePeak: number;
  specular: number;
  ringRatio: number;
  lrAsym: number;
  /** Mean RGB (0..255) for [forehead, leftCheek, rightCheek, nose, eyes, mouth]. */
  regions: number[][];
  textureValid: boolean;
}

export type Profile = 'STANDARD' | 'HIGH' | 'MAXIMUM';

export type ChallengeAction =
  | 'turn_left' | 'turn_right' | 'look_up' | 'tilt_head' | 'close_eyes' | 'smile' | 'raise_brows';
