import type { KV } from './kv';

export interface EnrollmentRecord {
  v: 1;
  createdAt: number;
  /** Which recogniser produced the embeddings, or null when none is installed (quality-only enrollment). */
  recognizer: string | null;
  embeddings: number[][];
  samples: { quality: number; yaw: number; pitch: number }[];
}

interface Sealed { v: 1; iv: Uint8Array; ct: ArrayBuffer }
const KEY = 'aes-key', REC = 'enrollment';

/**
 * Encrypts the enrollment with AES-GCM using a non-extractable Web Crypto key kept in IndexedDB.
 * This stops casual reads of the stored data; it does NOT protect against a compromised browser/OS/page.
 */
export class SecureStorageEngine {
  constructor(private kv: KV, private crypto: Crypto = globalThis.crypto) {}

  private async key(): Promise<CryptoKey> {
    const k = await this.kv.get<CryptoKey>(KEY);
    if (k) return k;
    const nk = await this.crypto.subtle.generateKey({ name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
    await this.kv.set(KEY, nk);
    return nk;
  }

  async saveEnrollment(rec: EnrollmentRecord): Promise<void> {
    const iv = this.crypto.getRandomValues(new Uint8Array(12));
    const data = new TextEncoder().encode(JSON.stringify(rec));
    const ct = await this.crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await this.key(), data);
    const sealed: Sealed = { v: 1, iv, ct };
    await this.kv.set(REC, sealed);
  }

  async loadEnrollment(): Promise<EnrollmentRecord | null> {
    const s = await this.kv.get<Sealed>(REC);
    if (!s) return null;
    try {
      const pt = await this.crypto.subtle.decrypt({ name: 'AES-GCM', iv: s.iv as BufferSource }, await this.key(), s.ct);
      return JSON.parse(new TextDecoder().decode(pt)) as EnrollmentRecord;
    } catch {
      return null; // tampered or key lost: treat as no enrollment
    }
  }

  /** Generic encrypted JSON slot (used by the identity registry). */
  async sealJson(name: string, value: unknown): Promise<void> {
    const iv = this.crypto.getRandomValues(new Uint8Array(12));
    const ct = await this.crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await this.key(), new TextEncoder().encode(JSON.stringify(value)));
    await this.kv.set(name, { v: 1, iv, ct } as Sealed);
  }

  async openJson<T>(name: string): Promise<T | null> {
    const s = await this.kv.get<Sealed>(name);
    if (!s) return null;
    try {
      return JSON.parse(new TextDecoder().decode(await this.crypto.subtle.decrypt({ name: 'AES-GCM', iv: s.iv as BufferSource }, await this.key(), s.ct))) as T;
    } catch { return null; }
  }

  async hasEnrollment(): Promise<boolean> { return (await this.kv.get(REC)) !== undefined; }
  async deleteEnrollment(): Promise<void> { await this.kv.delete(REC); }
  /** Deletes the enrollment and the encryption key. */
  async clearAll(): Promise<void> { await this.kv.clear(); }
}
