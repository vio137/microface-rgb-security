import { SFaceModel } from '../identity/sface';
import { StudentModel } from '../identity/student';

/**
 * Hosts the recognition model off the main thread: init + embed by message.
 * The main thread never blocks on the ~100-200ms embedding inference.
 */
type AnyModel = SFaceModel | StudentModel;
let model: AnyModel | null = null;

interface InitMsg { type: 'init'; id: number; base: string; kind: 'sface' | 'student' }
interface EmbedMsg { type: 'embed'; id: number; data: ArrayBuffer; width: number; height: number }
interface DisposeMsg { type: 'dispose'; id: number }
type Msg = InitMsg | EmbedMsg | DisposeMsg;

const ctx = self as unknown as { onmessage: ((e: MessageEvent<Msg>) => void) | null; postMessage(msg: unknown, transfer?: Transferable[]): void };

ctx.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      model = m.kind === 'student' ? new StudentModel() : new SFaceModel();
      await model.init(m.base);
      ctx.postMessage({ type: 'init', id: m.id, ok: true, modelId: model.id, version: model.version, dim: model.dim, initMs: model.initMs });
    } else if (m.type === 'embed') {
      if (!model) throw new Error('not initialized');
      const face = new ImageData(new Uint8ClampedArray(m.data), m.width, m.height);
      const emb = await model.embed(face);
      ctx.postMessage({ type: 'embed', id: m.id, ok: true, emb: emb.buffer }, [emb.buffer]);
    } else if (m.type === 'dispose') {
      model?.dispose(); model = null;
      ctx.postMessage({ type: 'dispose', id: m.id, ok: true });
    }
  } catch (err) {
    ctx.postMessage({ type: m.type, id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
