import type { CaptureInfo } from '../temporal/engine';

/** Owns the camera stream. `stop()` releases every track immediately. */
export class CameraManager {
  stream: MediaStream | null = null;
  constructor(private md: Pick<MediaDevices, 'getUserMedia'> = navigator.mediaDevices) {}

  get active(): boolean { return !!this.stream && this.stream.getTracks().some((t) => t.readyState === 'live'); }

  async start(width = 480, height = 360): Promise<MediaStream> {
    if (this.stream) this.stop();
    this.stream = await this.md.getUserMedia({
      audio: false,
      video: { facingMode: 'user', width: { ideal: width }, height: { ideal: height }, frameRate: { ideal: 30, max: 30 } }
    });
    return this.stream;
  }

  info(): CaptureInfo {
    const t = this.stream?.getVideoTracks()[0];
    if (!t) return { label: null, readyState: null, muted: null, width: null, height: null };
    const s = t.getSettings();
    return { label: t.label || null, readyState: t.readyState, muted: t.muted, width: s.width ?? null, height: s.height ?? null };
  }

  stop(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
  }
}

/** Adaptive processing rate between 5 and 15 FPS from measured per-frame cost. */
export class FpsController {
  target = 12;
  private avg = 0;
  constructor(readonly min = 5, readonly max = 15) {}
  update(procMs: number): number {
    this.avg = this.avg ? this.avg * 0.8 + procMs * 0.2 : procMs;
    const budget = 1000 / this.target;
    if (this.avg > budget * 0.7) this.target = Math.max(this.min, this.target - 1);
    else if (this.avg < budget * 0.35) this.target = Math.min(this.max, this.target + 1);
    return this.target;
  }
  get intervalMs(): number { return 1000 / this.target; }
}
