import { ACTION_TEXT, ChallengeSession } from '../active-liveness/challenge';
import { ActiveLivenessEngine, poseOf } from '../active-liveness/engine';
import { CameraManager, FpsController } from '../camera/camera';
import { FULL_H, FULL_W, CROP } from '../core/features';
import type { Evidence, FrameSample, Profile } from '../core/types';
import { unavailable, unknown } from '../core/types';
import { DeepfakeLiteEngine } from '../deepfake/engine';
import { PerfStats } from '../diagnostics/perf';
import { FaceEngine } from '../face/engine';
import { LandmarkEngine } from '../face/landmarker';
import { REGION_NAMES, regionBoxes } from '../face/landmarks';
import { IdentityEngine } from '../identity/engine';
import { PADLiteEngine } from '../pad/engine';
import { PassiveLivenessEngine } from '../passive-liveness/engine';
import { decide, type Decision, type RiskInput } from '../risk/engine';
import { RPPGEngine } from '../rppg/engine';
import { SceneLockEngine, SceneLockPlan } from '../scenelock/engine';
import type { EnrollmentRecord, SecureStorageEngine } from '../storage/secure';
import { TemporalEngine, captureIntegrity } from '../temporal/engine';
import { AnalysisWorkerHost } from '../workers/host';

export type Mode = 'auth' | 'liveness' | 'spoof' | 'enroll';

export interface SessionConfig {
  mode: Mode; profile: Profile; tryGpu: boolean; rppg: boolean; tag?: string;
}

export interface SessionResult {
  mode: Mode; profile: Profile; tag?: string; at: number; decision: Decision | null; evidence: RiskInput; note?: string;
  durationMs: number; enrolled?: boolean;
}

export interface Hooks {
  phase(title: string, detail: string): void;
  progress(p: number): void;
  challenge(text: string | null, seq: number, total: number): void;
  frame(f: FrameSample, info: { fps: number; lighting: string; facePos: string; vw: number; vh: number }): void;
  evidence(e: RiskInput): void;
  screenColor(c: [number, number, number] | null): void;
  done(r: SessionResult): void;
  error(msg: string): void;
}

const CHALLENGES: Record<Profile, number> = { STANDARD: 2, HIGH: 3, MAXIMUM: 4 };
const MAX_FRAMES = 450;
const ENROLL_PROMPTS = ['Look straight at the camera', 'Turn slightly to your left', 'Turn slightly to your right', 'Tilt your chin up a little', 'Look straight again'];

type Phase = 'init' | 'align' | 'calibrate' | 'challenge' | 'motion' | 'scenelock' | 'rppg' | 'enroll' | 'finish';

/** One camera session. Owns the camera, worker and model for its lifetime and releases all of them in `stop()`. */
export class Session {
  private cam = new CameraManager();
  private lmk: LandmarkEngine;
  private worker: AnalysisWorkerHost;
  private fps = new FpsController();
  private frames: FrameSample[] = [];
  private phase: Phase = 'init';
  
  private stopped = false;
  private active: ActiveLivenessEngine | null = null;
  private plan: SceneLockPlan | null = null;
  private slStart = 0; private rppgStart = 0; private motionStart = 0; private sceneStartIdx = 0; private coreEndIdx = 0;
  private lastProc = 0; private lastEvidenceAt = 0; private startedAt = 0; private faceOkSince: number | null = null;
  private enrollStep = 0; private enrollSamples: EnrollmentRecord['samples'] = []; private enrollNextAt = 0;
  private full = document.createElement('canvas'); private crop = document.createElement('canvas');
  private fctx: CanvasRenderingContext2D; private cctx: CanvasRenderingContext2D;
  video: HTMLVideoElement;
  engines = { face: new FaceEngine(), passive: new PassiveLivenessEngine(), pad: new PADLiteEngine(), deepfake: new DeepfakeLiteEngine(), temporal: new TemporalEngine(), rppg: new RPPGEngine(), sl: new SceneLockEngine() };

  constructor(
    private cfg: SessionConfig, private hooks: Hooks, video: HTMLVideoElement, private perf: PerfStats, private identity: IdentityEngine,
    private storage: SecureStorageEngine, shared: { lmk: LandmarkEngine; worker: AnalysisWorkerHost }
  ) {
    this.video = video; this.lmk = shared.lmk; this.worker = shared.worker;
    this.full.width = FULL_W; this.full.height = FULL_H; this.crop.width = CROP; this.crop.height = CROP;
    this.fctx = this.full.getContext('2d', { willReadFrequently: true })!;
    this.cctx = this.crop.getContext('2d', { willReadFrequently: true })!;
  }

  private setPhase(p: Phase, title: string, detail: string, t: number): void {
    this.phase = p; void t; this.hooks.phase(title, detail);
  }

  async start(): Promise<void> {
    this.startedAt = performance.now();
    document.addEventListener('visibilitychange', this.onVis);
    try {
      this.hooks.phase('Starting camera', 'Allow camera access when asked. Video never leaves this device.');
      const stream = await this.cam.start(480, 360);
      this.video.srcObject = stream; this.video.muted = true; this.video.playsInline = true;
      await this.video.play();
      if (!this.lmk.ready) {
        this.hooks.phase('Loading face model', 'First use downloads the landmark model (about 3.7 MB) from this site only.');
        await this.lmk.init(new URL(import.meta.env.BASE_URL, location.href).href, this.cfg.tryGpu);
        this.perf.modelInitMs = this.lmk.initMs; this.perf.delegate = this.lmk.delegate;
      }
      this.worker.start(); this.worker.reset(); this.perf.reset();
      this.setPhase('align', 'Position your face', 'Center your face in the outline, good light, only one person.', 0);
      this.loop();
    } catch (e) {
      this.stop();
      const msg = e instanceof DOMException && e.name === 'NotAllowedError' ? 'Camera permission was denied.' : e instanceof Error ? e.message : String(e);
      this.hooks.error(msg);
    }
  }

  private onVis = (): void => {
    if (document.visibilityState === 'hidden' && !this.stopped) this.finish('Paused: the tab was hidden, so the session was ended and the camera released.');
  };

  private loop(): void {
    if (this.stopped) return;
    const v = this.video as HTMLVideoElement & { requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number; captureTime?: number; presentationTime?: number }) => void) => number };
    const next = (now: number, meta?: { mediaTime: number; captureTime?: number; presentationTime?: number }) => {
      if (this.stopped) return;
      if (now - this.lastProc >= this.fps.intervalMs && !this.worker.busy && document.visibilityState === 'visible') {
        this.lastProc = now;
        void this.process(now, meta);
      }
      this.loop();
    };
    if (v.requestVideoFrameCallback) v.requestVideoFrameCallback((n, m) => next(n, m));
    else requestAnimationFrame((n) => next(n));
  }

  private async process(now: number, meta?: { mediaTime: number; captureTime?: number; presentationTime?: number }): Promise<void> {
    const p0 = performance.now();
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    if (!vw || !vh) return;
    let det;
    const i0 = performance.now();
    try { det = this.lmk.detect(this.video, Math.round(now)); } catch (e) { this.hooks.error(String(e)); this.stop(); return; }
    const inferMs = performance.now() - i0;

    this.fctx.drawImage(this.video, 0, 0, FULL_W, FULL_H);
    const full = this.fctx.getImageData(0, 0, FULL_W, FULL_H).data;
    let regions: number[][] | null = null;
    let cropRect = { x: 0.25, y: 0.25, w: 0.5, h: 0.5 };
    if (det.box) {
      const side = Math.max(det.box.w * vw, det.box.h * vh) * 1.35;
      cropRect = { x: det.box.x + det.box.w / 2 - side / vw / 2, y: det.box.y + det.box.h / 2 - side / vh / 2, w: side / vw, h: side / vh };
    }
    this.cctx.drawImage(this.video, cropRect.x * vw, cropRect.y * vh, cropRect.w * vw, cropRect.h * vh, 0, 0, CROP, CROP);
    const crop = this.cctx.getImageData(0, 0, CROP, CROP).data;
    if (det.lm) {
      const rb = regionBoxes(det.lm);
      regions = REGION_NAMES.map((n) => [(rb[n].x - cropRect.x) / cropRect.w, (rb[n].y - cropRect.y) / cropRect.h, rb[n].w / cropRect.w, rb[n].h / cropRect.h]);
    }
    const clock = performance.now();
    const res = await this.worker.analyze({ full: new Uint8ClampedArray(full), crop: new Uint8ClampedArray(crop), box: det.box, regions });
    if (this.stopped) return;
    const sample: FrameSample = {
      t: clock, mediaTime: meta?.mediaTime ?? null,
      ageMs: meta?.captureTime !== undefined ? Math.max(0, now - meta.captureTime) : null,
      faces: det.faces, lm: det.lm, blend: det.blend, box: det.box, features: res?.features ?? null
    };
    this.frames.push(sample);
    if (this.frames.length > MAX_FRAMES) { this.frames.shift(); this.sceneStartIdx = Math.max(0, this.sceneStartIdx - 1); this.coreEndIdx = Math.max(0, this.coreEndIdx - 1); }
    const procMs = performance.now() - p0;
    this.perf.record(clock, inferMs, res?.ms ?? null, procMs);
    this.fps.update(procMs);
    this.advance(sample);

    const L = sample.features?.meanLum;
    const b = sample.box;
    this.hooks.frame(sample, {
      fps: this.perf.fps, vw, vh,
      lighting: L === undefined ? '-' : L < 45 ? 'too dark' : L > 215 ? 'too bright' : 'good',
      facePos: !b ? 'no face' : Math.abs(b.x + b.w / 2 - 0.5) > 0.2 || Math.abs(b.y + b.h / 2 - 0.5) > 0.2 ? 'off-center' : b.w < 0.18 ? 'move closer' : b.w > 0.8 ? 'move back' : 'centered'
    });
    if (clock - this.lastEvidenceAt > 600) { this.lastEvidenceAt = clock; this.hooks.evidence(this.collect(true)); }
  }

  private advance(f: FrameSample): void {
    const t = f.t;
    const cfg = this.cfg;
    if (this.stopped) return;
    if (t - this.startedAt > 120000) { this.finish('Session timed out.'); return; }
    switch (this.phase) {
      case 'align': {
        const ev = this.engines.face.evaluate(this.frames);
        if (ev.state === 'PASS') { this.faceOkSince ??= t; } else { this.faceOkSince = null; this.hooks.phase('Position your face', ev.reason); }
        this.hooks.progress(this.faceOkSince ? Math.min(1, (t - this.faceOkSince) / 1000) : 0);
        if (this.faceOkSince !== null && t - this.faceOkSince > 1000) {
          this.coreStartIdx = this.frames.length;
          if (cfg.mode === 'enroll') { this.setPhase('enroll', 'Enrollment', ENROLL_PROMPTS[0], t); this.enrollNextAt = t + 1200; }
          else this.setPhase('calibrate', 'Hold still', 'Learning your neutral pose.', t);
        }
        break;
      }
      case 'calibrate': {
        if (!this.active) this.active = new ActiveLivenessEngine(new ChallengeSession(t, cfg.mode === 'spoof' ? 1 : CHALLENGES[cfg.profile]));
        if (this.active.calibrate(f)) {
          if (cfg.mode === 'spoof') {
            this.motionStart = t; this.setPhase('motion', 'Move your head', 'Slowly turn your head left and right, then up and down, for 5 seconds.', t);
          } else this.beginChallenges(t);
        }
        break;
      }
      case 'challenge': {
        const a = this.active!;
        a.push(f);
        const s = a.session, cur = s.current();
        this.hooks.progress(s.items.length ? a.results.filter((r) => r.ok).length / s.items.length : 0);
        if (cur && cur.issuedAt !== null) {
          const left = Math.max(0, Math.ceil(((cur.expiresAt ?? t) - t) / 1000));
          this.hooks.challenge(`${ACTION_TEXT[cur.action]}`, cur.seq + 1, s.items.length);
          this.hooks.phase(`Challenge ${cur.seq + 1} of ${s.items.length}`, `Do it now. Expires in ${left}s. Start from a neutral face.`);
        }
        if (a.failed || s.done) {
          this.hooks.challenge(null, 0, 0);
          this.coreEndIdx = this.frames.length;
          this.afterCore(t);
        }
        break;
      }
      case 'motion': {
        const prog = (t - this.motionStart) / 5000;
        this.hooks.progress(Math.min(1, prog));
        if (prog >= 1) { this.coreEndIdx = this.frames.length; this.afterCore(t); }
        break;
      }
      case 'scenelock': {
        const el = t - this.slStart;
        this.hooks.screenColor(this.plan!.colorAt(el));
        this.hooks.progress(Math.min(1, el / this.plan!.durationMs));
        if (el > this.plan!.durationMs + 300) { this.hooks.screenColor(null); this.afterScene(t); }
        break;
      }
      case 'rppg': {
        const el = t - this.rppgStart;
        this.hooks.progress(Math.min(1, el / 10500));
        if (el > 10500) this.finish();
        break;
      }
      case 'enroll': this.enrollTick(f); break;
      default: break;
    }
  }
  private coreStartIdx = 0;

  private beginChallenges(t: number): void {
    this.setPhase('challenge', 'Challenge', 'Follow the instruction on screen.', t);
  }

  private afterCore(t: number): void {
    const needScene = this.cfg.mode === 'spoof' || (this.cfg.mode !== 'liveness' && this.cfg.profile === 'MAXIMUM');
    if (needScene && !(this.active?.failed)) {
      this.plan = new SceneLockPlan(6);
      this.sceneStartIdx = this.frames.length; this.slStart = t;
      this.setPhase('scenelock', 'SceneLock (experimental)', 'Look at the screen and keep still while it shows soft colors.', t);
      this.worker.reset();
    } else this.afterScene(t);
  }

  private afterScene(t: number): void {
    if (this.cfg.rppg && !(this.active?.failed)) {
      this.rppgStart = t;
      this.setPhase('rppg', 'Pulse check (experimental)', 'Hold still and look at the camera for 10 seconds.', t);
    } else this.finish();
  }

  private enrollTick(f: FrameSample): void {
    const q = this.engines.face.evaluate(this.frames);
    const pose = poseOf(f);
    if (!pose || q.state !== 'PASS') { this.hooks.phase('Enrollment', 'Keep your face centered and well lit.'); return; }
    if (f.t < this.enrollNextAt) return;
    const sharp = f.features?.sharp ?? 0;
    this.enrollSamples.push({ quality: Math.min(1, sharp / 80), yaw: pose.yaw, pitch: pose.pitch });
    this.enrollStep++;
    this.hooks.progress(this.enrollStep / ENROLL_PROMPTS.length);
    this.enrollNextAt = f.t + 1500;
    if (this.enrollStep >= ENROLL_PROMPTS.length) { void this.finishEnroll(); return; }
    this.hooks.phase('Enrollment', ENROLL_PROMPTS[this.enrollStep]);
  }

  private async finishEnroll(): Promise<void> {
    const rec: EnrollmentRecord = { v: 1, createdAt: Date.now(), recognizer: this.identity.modelInfo, embeddings: [], samples: this.enrollSamples };
    await this.storage.saveEnrollment(rec);
    const ev = this.collect(false);
    this.finish(undefined, true, ev);
  }

  /** Evaluate every engine over the right window of frames. `live` just refreshes the diagnostics view. */
  private collect(live: boolean): RiskInput {
    const core = this.frames.slice(this.coreStartIdx, this.coreEndIdx > this.coreStartIdx ? this.coreEndIdx : undefined);
    const whole = this.frames;
    const scene = this.plan ? this.frames.slice(this.sceneStartIdx) : [];
    const face = this.engines.face.evaluate(this.frames);
    const active = this.active ? this.active.evidence() : unknown('ActiveLivenessEngine', 'not run in this mode');
    const mode = this.cfg.mode;
    const passive = mode === 'enroll' ? unknown('PassiveLivenessEngine', 'not run while enrolling') : this.engines.passive.evaluate(core);
    const pad = mode === 'enroll' ? unknown('PADLiteEngine', 'not run while enrolling') : this.engines.pad.evaluate(core);
    const deepfake = mode === 'enroll' ? unknown('DeepfakeLiteEngine', 'not run while enrolling') : this.engines.deepfake.evaluate(core);
    const temporal = this.engines.temporal.evaluate(whole);
    const capture = captureIntegrity(this.cam.info());
    const rppgFrames = this.cfg.rppg && this.rppgStart ? this.frames.filter((x) => x.t >= this.rppgStart) : [];
    const rppg = this.cfg.rppg ? this.engines.rppg.evaluate(rppgFrames) : unavailable('RPPGEngine', 'optional module disabled');
    let scenelock: Evidence;
    if (this.plan && !live) scenelock = this.engines.sl.evaluate(this.plan, this.slStart, scene, this.engines.sl.motionCorrelation(core)).evidence;
    else if (this.plan) scenelock = unknown('SceneLockEngine', 'sequence in progress');
    else scenelock = unknown('SceneLockEngine', 'not run in this mode');
    const identity = mode === 'enroll' || !this.identity.available
      ? unavailable('IdentityEngine', 'no recognition model installed (identity cannot be verified)')
      : unknown('IdentityEngine', 'matching requires an enrolled template and probe embedding');
    return { face, passive, active, pad, deepfake, rppg, scenelock, temporal, capture, identity };
  }

  private finish(note?: string, enrolled = false, pre?: RiskInput): void {
    if (this.stopped) return;
    const ev = pre ?? this.collect(false);
    const decision = this.cfg.mode === 'enroll' ? null : decide(ev, this.cfg.mode === 'liveness' ? 'STANDARD' : this.cfg.profile);
    const res: SessionResult = { mode: this.cfg.mode, profile: this.cfg.profile, tag: this.cfg.tag, at: Date.now(), decision, evidence: ev, note, durationMs: performance.now() - this.startedAt, enrolled };
    this.stop();
    this.hooks.evidence(ev);
    this.hooks.done(res);
  }

  /** Release camera, screen overlay, worker (terminated) and model. Idempotent. */
  stop(): void {
    if (this.stopped) return;
    this.stopped = true;
    document.removeEventListener('visibilitychange', this.onVis);
    this.cam.stop();
    this.video.srcObject = null;
    this.hooks.screenColor(null);
    this.worker.stop();
    this.lmk.dispose();
  }

  get cameraActive(): boolean { return this.cam.active; }
}
