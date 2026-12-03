import { cosine } from './engine';
import type { SecureStorageEngine } from '../storage/secure';
import type { KV } from '../storage/kv';

/** 31 symbols: A-Z and 2-9 without I, L, O (no look-alikes). 31^6 = 887,503,681 possible IDs. */
export const ID_ALPHABET = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789';

export const THRESH = {
  /** Identify: best person's cosine similarity must reach this. SFace's published operating point is ~0.363. */
  match: 0.40,
  /** Best must beat the runner-up by this much, otherwise the result is AMBIGUOUS, never a guess. */
  margin: 0.05,
  /** Enrollment is refused if the new face matches an existing person at or above this (stricter than match). */
  duplicate: 0.363,
  /** Each enrollment sample must reach this cosine against the mean of the other samples (same face). */
  selfConsistency: 0.4
};

export interface PersonRecord {
  v: 1;
  id: string;            // 6 chars, random, not derived from the face
  label: string;
  createdAt: number;
  modelId: string;
  embeddings: number[][]; // L2-normalised
  tpl: string;           // SHA-256 (hex) of the int8-quantised embeddings
  sig: string;           // base64url ECDSA P-256 signature over the canonical payload
  keyFp: string;         // short fingerprint of the signing public key
}

export type EnrollResult =
  | { ok: true; person: PersonRecord }
  | { ok: false; reason: 'duplicate'; existing: { id: string; label: string; score: number } }
  | { ok: false; reason: 'inconsistent' | 'too-few-samples' | 'no-model'; detail: string };

export type IdentifyResult =
  | { state: 'MATCH'; id: string; label: string; score: number; second: number }
  | { state: 'AMBIGUOUS'; id: string; label: string; score: number; second: number }
  | { state: 'NO_MATCH'; score: number }
  | { state: 'EMPTY' };

const b64u = (b: ArrayBuffer) => btoa(String.fromCharCode(...new Uint8Array(b))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
const unb64u = (s: string) => Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));
const hex = (b: ArrayBuffer) => [...new Uint8Array(b)].map((x) => x.toString(16).padStart(2, '0')).join('');

export const quantise = (embs: number[][]): number[] => embs.flatMap((e) => e.map((x) => Math.max(-127, Math.min(127, Math.round(x * 127)))));

export function meanEmbedding(embs: ArrayLike<number>[]): Float32Array {
  const d = embs[0].length, m = new Float32Array(d);
  for (const e of embs) for (let i = 0; i < d; i++) m[i] += e[i];
  let n = 0; for (const x of m) n += x * x;
  const k = n > 0 ? 1 / Math.sqrt(n) : 0;
  return m.map((x) => x * k) as Float32Array;
}

/** Rejection sampling so every symbol is exactly equally likely. */
export function newId(rng: Crypto = globalThis.crypto): string {
  let out = '';
  const buf = new Uint8Array(1);
  const limit = 256 - (256 % ID_ALPHABET.length);
  while (out.length < 6) { rng.getRandomValues(buf); if (buf[0] < limit) out += ID_ALPHABET[buf[0] % ID_ALPHABET.length]; }
  return out;
}

const REG = 'registry-v1', SIGKEY = 'sign-key';

interface SignKey { priv: CryptoKey; pub: CryptoKey }

/**
 * Local multi-person registry. Each person gets one random 6-character ID and an ECDSA P-256 signature
 * (non-extractable private key held in IndexedDB) over {id, model, template hash, created}. Records are encrypted at rest.
 * Everything stays in this browser: there is no server and no cross-device sync.
 */
export class IdentityRegistry {
  private cache: PersonRecord[] | null = null;
  constructor(private store: SecureStorageEngine, private kv: KV, private crypto: Crypto = globalThis.crypto) {}

  private async keys(): Promise<SignKey> {
    const k = await this.kv.get<SignKey>(SIGKEY);
    if (k) return k;
    const kp = await this.crypto.subtle.generateKey({ name: 'ECDSA', namedCurve: 'P-256' }, false, ['sign', 'verify']);
    const nk = { priv: kp.privateKey, pub: kp.publicKey };
    await this.kv.set(SIGKEY, nk);
    return nk;
  }

  async keyFingerprint(): Promise<string> {
    const raw = await this.crypto.subtle.exportKey('raw', (await this.keys()).pub);
    return hex(await this.crypto.subtle.digest('SHA-256', raw)).slice(0, 16);
  }

  async publicKeyJwk(): Promise<JsonWebKey> { return this.crypto.subtle.exportKey('jwk', (await this.keys()).pub); }

  private payload(p: Pick<PersonRecord, 'id' | 'modelId' | 'tpl' | 'createdAt'>): Uint8Array {
    return new TextEncoder().encode(JSON.stringify({ v: 1, id: p.id, model: p.modelId, tpl: p.tpl, created: p.createdAt }));
  }

  private async templateHash(embs: number[][]): Promise<string> {
    return hex(await this.crypto.subtle.digest('SHA-256', new Int8Array(quantise(embs))));
  }

  async verify(p: PersonRecord): Promise<boolean> {
    try {
      if ((await this.templateHash(p.embeddings)) !== p.tpl) return false;
      return await this.crypto.subtle.verify({ name: 'ECDSA', hash: 'SHA-256' }, (await this.keys()).pub, unb64u(p.sig) as BufferSource, this.payload(p) as BufferSource);
    } catch { return false; }
  }

  async list(): Promise<PersonRecord[]> {
    if (!this.cache) this.cache = (await this.store.openJson<PersonRecord[]>(REG)) ?? [];
    return this.cache;
  }

  /** People whose stored record fails signature or template-hash verification (tampered or foreign key). */
  async invalid(): Promise<string[]> {
    const bad: string[] = [];
    for (const p of await this.list()) if (!(await this.verify(p))) bad.push(p.id);
    return bad;
  }

  private async save(list: PersonRecord[]): Promise<void> { this.cache = list; await this.store.sealJson(REG, list); }

  /** Best cosine score of a probe against one person's stored samples. */
  static score(p: PersonRecord, probe: ArrayLike<number>): number {
    let best = -1; for (const e of p.embeddings) best = Math.max(best, cosine(e, probe)); return best;
  }

  /** 1:N identification with a threshold and a margin. Only verified (untampered) records take part. */
  async identify(probe: ArrayLike<number>): Promise<IdentifyResult> {
    const people: PersonRecord[] = [];
    for (const p of await this.list()) if (await this.verify(p)) people.push(p);
    if (!people.length) return { state: 'EMPTY' };
    const ranked = people.map((p) => ({ p, s: IdentityRegistry.score(p, probe) })).sort((a, b) => b.s - a.s);
    const top = ranked[0], second = ranked[1]?.s ?? -1;
    if (top.s < THRESH.match) return { state: 'NO_MATCH', score: top.s };
    const r = { id: top.p.id, label: top.p.label, score: top.s, second };
    return top.s - second >= THRESH.margin ? { state: 'MATCH', ...r } : { state: 'AMBIGUOUS', ...r };
  }

  /**
   * Create a new identity. Refused when the face already matches an existing person (one face, one identity)
   * or when the samples do not agree with each other (probably more than one person or a bad capture).
   */
  async enroll(embeddings: ArrayLike<number>[], label: string, modelId: string): Promise<EnrollResult> {
    if (embeddings.length < 3) return { ok: false, reason: 'too-few-samples', detail: `need at least 3 good samples, got ${embeddings.length}` };
    const mean = meanEmbedding(embeddings);
    // each sample must agree with the average of all the OTHER samples
    const worst = Math.min(...embeddings.map((e, i) => cosine(e, meanEmbedding(embeddings.filter((_, j) => j !== i)))));
    if (worst < THRESH.selfConsistency) return { ok: false, reason: 'inconsistent', detail: `samples disagree (lowest agreement ${worst.toFixed(2)}); retry with one person in good light` };
    let dup: { id: string; label: string; score: number } | null = null;
    for (const p of await this.list()) {
      const s = Math.max(IdentityRegistry.score(p, mean), ...embeddings.map((e) => IdentityRegistry.score(p, e)));
      if (s >= THRESH.duplicate && (!dup || s > dup.score)) dup = { id: p.id, label: p.label, score: s };
    }
    if (dup) return { ok: false, reason: 'duplicate', existing: dup };
    const list = [...(await this.list())];
    let id = newId(this.crypto);
    while (list.some((p) => p.id === id)) id = newId(this.crypto);
    const embs = [mean, ...embeddings].slice(0, 6).map((e) => Array.from(e, (x) => Math.round(x * 1e5) / 1e5));
    const base = { id, modelId, createdAt: Date.now(), tpl: await this.templateHash(embs) };
    const sig = b64u(await this.crypto.subtle.sign({ name: 'ECDSA', hash: 'SHA-256' }, (await this.keys()).priv, this.payload(base) as BufferSource));
    const person: PersonRecord = { v: 1, label: label.trim().slice(0, 40) || 'Unnamed', embeddings: embs, sig, keyFp: await this.keyFingerprint(), ...base };
    await this.save([...list, person]);
    return { ok: true, person };
  }

  async rename(id: string, label: string): Promise<boolean> {
    const list = [...(await this.list())]; const i = list.findIndex((p) => p.id === id);
    if (i < 0) return false;
    list[i] = { ...list[i], label: label.trim().slice(0, 40) || 'Unnamed' }; // label is not part of the signed payload
    await this.save(list); return true;
  }

  async remove(id: string): Promise<boolean> {
    const list = await this.list(); const n = list.filter((p) => p.id !== id);
    if (n.length === list.length) return false;
    await this.save(n); return true;
  }

  reset(): void { this.cache = null; }

  async clear(): Promise<void> { this.cache = []; await this.store.sealJson(REG, []); }

  /** Public, shareable proof: ID, model, template hash, signature and the public key. No embeddings. */
  async exportProof(id: string): Promise<object | null> {
    const p = (await this.list()).find((x) => x.id === id);
    if (!p) return null;
    return { id: p.id, modelId: p.modelId, createdAt: p.createdAt, templateSha256: p.tpl, signature: p.sig, alg: 'ECDSA-P256-SHA256', publicKey: await this.publicKeyJwk(), keyFingerprint: p.keyFp };
  }
}
