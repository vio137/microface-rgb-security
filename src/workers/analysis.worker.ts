/// <reference lib="webworker" />
import { FrameAnalyzer, type AnalysisInput } from '../core/features';

const analyzer = new FrameAnalyzer();

export type WorkerRequest =
  | { type: 'analyze'; id: number; input: AnalysisInput }
  | { type: 'reset' }
  | { type: 'close' };

self.onmessage = (e: MessageEvent<WorkerRequest>) => {
  const m = e.data;
  if (m.type === 'analyze') {
    const t0 = performance.now();
    const features = analyzer.analyze(m.input);
    (self as unknown as Worker).postMessage({ type: 'result', id: m.id, features, ms: performance.now() - t0 });
  } else if (m.type === 'reset') {
    analyzer.reset();
  } else if (m.type === 'close') {
    self.close();
  }
};
