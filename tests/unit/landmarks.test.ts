import { describe, expect, it } from 'vitest';
import { affineResidual, blinkLevel, eyeAspectRatio, faceBox, pitchIndex, rollDeg, yawIndex } from '../../src/face/landmarks';
import { landmarks } from '../helpers';

describe('landmark extraction and head pose', () => {
  it('yaw index is ~0 frontal, positive when turning to subject-left, negative to the right', () => {
    expect(Math.abs(yawIndex(landmarks()))).toBeLessThan(0.01);
    expect(yawIndex(landmarks({ yaw: 25 }))).toBeGreaterThan(0.1);
    expect(yawIndex(landmarks({ yaw: -25 }))).toBeLessThan(-0.1);
  });
  it('pitch index falls when looking up and rises when looking down', () => {
    const f = pitchIndex(landmarks());
    expect(pitchIndex(landmarks({ pitch: 15 }))).toBeLessThan(f - 0.05);
    expect(pitchIndex(landmarks({ pitch: -15 }))).toBeGreaterThan(f + 0.05);
  });
  it('roll follows the eye line', () => {
    expect(Math.abs(rollDeg(landmarks()))).toBeLessThan(0.5);
    expect(Math.abs(rollDeg(landmarks({ roll: 20 })))).toBeGreaterThan(15);
  });
  it('eye aspect ratio drops when the eye closes and blinkLevel falls back to it without blendshapes', () => {
    expect(eyeAspectRatio(landmarks({ blink: 1 }))).toBeLessThan(eyeAspectRatio(landmarks()) - 0.05);
    expect(blinkLevel({}, landmarks({ blink: 2 }))).toBeGreaterThan(blinkLevel({}, landmarks()));
  });
  it('face box covers the landmarks', () => {
    const b = faceBox(landmarks());
    expect(b.w).toBeGreaterThan(0.3); expect(b.h).toBeGreaterThan(0.3);
  });
  it('affine residual is ~0 for a flat image transform and larger for a 3D rotation', () => {
    const flat = affineResidual(landmarks({ planar: true }), landmarks({ planar: true, yaw: 25 }));
    const solid = affineResidual(landmarks(), landmarks({ yaw: 25 }));
    expect(flat).toBeLessThan(0.002);
    expect(solid).toBeGreaterThan(flat * 5);
  });
});
