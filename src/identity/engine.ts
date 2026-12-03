import type { Evidence } from '../core/types';
import { evidence, unavailable } from '../core/types';

/**
 * Recognition adapter. MicroFace ships NO face-recognition model: landmark geometry is not an identity
 * signal and fabricated embeddings would be dishonest. Install a model by implementing this interface.
 */
export interface IdentityModel {
  id: string;
  version: string;
  dim: number;
  /** 112x112 (or model-specific) RGBA face crop in, L2-normalised embedding out. */
  embed(face: ImageData): Promise<Float32Array>;
}

export interface IdentityTemplate {
  v: 1;
  modelId: string;
  modelVersion: string;
  embeddings: number[][];
  createdAt: number;
}

export const cosine = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return na && nb ? d / Math.sqrt(na * nb) : 0;
};

export class IdentityEngine {
  private model: IdentityModel | null = null;
  constructor(public threshold = 0.45) {}

  setModel(m: IdentityModel | null): void { this.model = m; }
  get available(): boolean { return this.model !== null; }
  get modelInfo(): string | null { return this.model ? `${this.model.id}@${this.model.version}` : null; }

  /** Quality-aware matching: low-quality probes are UNKNOWN, never a forced match or mismatch. */
  match(template: IdentityTemplate | null, probe: Float32Array | null, quality: number): Evidence {
    const E = 'IdentityEngine';
    if (!this.model) return unavailable(E, 'no recognition model installed (identity cannot be verified)');
    if (!template) return evidence(E, 'UNKNOWN', 'no enrollment found', null, {});
    if (template.modelId !== this.model.id || template.modelVersion !== this.model.version) {
      return evidence(E, 'UNKNOWN', 'template was created with a different model version: re-enroll', null, { template: template.modelVersion });
    }
    if (!probe || quality < 0.5) return evidence(E, 'UNKNOWN', 'probe quality too low to match', null, { quality });
    const best = Math.max(...template.embeddings.map((e) => cosine(e, probe)));
    const m = { similarity: Math.round(best * 1000) / 1000, threshold: this.threshold, samples: template.embeddings.length };
    return best >= this.threshold
      ? evidence(E, 'PASS', 'similarity above threshold', best, m)
      : evidence(E, 'FAIL', 'similarity below threshold', best, m);
  }
}
