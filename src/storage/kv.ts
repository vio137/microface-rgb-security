export interface KV {
  get<T = unknown>(key: string): Promise<T | undefined>;
  set(key: string, value: unknown): Promise<void>;
  delete(key: string): Promise<void>;
  keys(): Promise<string[]>;
  clear(): Promise<void>;
}

export class MemoryKV implements KV {
  private m = new Map<string, unknown>();
  async get<T>(k: string) { return this.m.get(k) as T | undefined; }
  async set(k: string, v: unknown) { this.m.set(k, v); }
  async delete(k: string) { this.m.delete(k); }
  async keys() { return [...this.m.keys()]; }
  async clear() { this.m.clear(); }
}

/** Minimal IndexedDB key-value store (structured clone keeps non-extractable CryptoKeys intact). */
export class IdbKV implements KV {
  private dbp: Promise<IDBDatabase> | null = null;
  constructor(private name = 'microface', private store = 'kv') {}
  private db(): Promise<IDBDatabase> {
    return (this.dbp ??= new Promise((res, rej) => {
      const r = indexedDB.open(this.name, 1);
      r.onupgradeneeded = () => r.result.createObjectStore(this.store);
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    }));
  }
  private async tx<T>(mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
    const db = await this.db();
    return new Promise((res, rej) => {
      const r = fn(db.transaction(this.store, mode).objectStore(this.store));
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
  }
  get<T>(k: string) { return this.tx<T | undefined>('readonly', (s) => s.get(k) as IDBRequest<T | undefined>); }
  async set(k: string, v: unknown) { await this.tx('readwrite', (s) => s.put(v, k)); }
  async delete(k: string) { await this.tx('readwrite', (s) => s.delete(k)); }
  async keys() { return this.tx<IDBValidKey[]>('readonly', (s) => s.getAllKeys()).then((a) => a.map(String)); }
  async clear() { await this.tx('readwrite', (s) => s.clear()); }
}
