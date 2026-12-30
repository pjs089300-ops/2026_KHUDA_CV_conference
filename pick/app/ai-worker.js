// v3 를 돌리는 워커. 가중치는 int8로 줄여 저장했고 여기서 실수로 푼다. WebGPU가 없거나 답이 이상하면 CPU로 돈다.
import * as ort from './ai/ort.webgpu.min.mjs';

const SIZE = 224, P = SIZE * SIZE;
const get = async name => { const r = await fetch('ai/' + name); if (!r.ok) throw new Error(`${name}: ${r.status}`); return r; };

async function weights() {
  const man = await (await get('v3_weights.json')).json(), raw = new Uint8Array(man.bytes);
  let off = 0;
  for (const part of await Promise.all(man.parts.map(async p => new Uint8Array(await (await get(p)).arrayBuffer())))) { raw.set(part, off); off += part.length; }
  const out = new Float32Array(man.float_bytes / 4);
  for (const t of man.tensors) {
    const dst = out.subarray(t.foff / 4, t.foff / 4 + t.size);
    if (t.type === 'f32') { dst.set(new Float32Array(raw.buffer, t.off, t.size)); continue; }
    const n = t.size / 64, scale = new Float32Array(raw.buffer, t.off, n), w = new Int8Array(raw.buffer, t.off + n * 4, t.size); // 64개 묶음마다 배율 하나
    for (let b = 0, i = 0; b < n; b++) for (let k = 0; k < 64; k++, i++) dst[i] = w[i] * scale[b];
  }
  return new Uint8Array(out.buffer);
}

// 사진과 좌우로 뒤집은 사진의 점수 평균. at(x, y, c) = 0~255
async function run(session, at) {
  const x = new Float32Array(6 * P);
  for (let c = 0; c < 3; c++) for (let i = 0; i < P; i++) {
    const row = Math.floor(i / SIZE), col = i % SIZE;
    x[c * P + i] = at(col, row, c) / 255;
    x[(3 + c) * P + i] = at(SIZE - 1 - col, row, c) / 255;
  }
  return (await session.run({ x: new ort.Tensor('float32', x, [2, 3, SIZE, SIZE]) })).e.data;
}

async function open() {
  ort.env.wasm.wasmPaths = new URL('ai/', self.location.href).href;
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = 'error';
  const [graph, data, { check }] = await Promise.all([get('v3_graph.onnx').then(r => r.arrayBuffer()), weights(), get('v3.json').then(r => r.json())]);
  for (const ep of navigator.gpu ? ['webgpu', 'wasm'] : ['wasm']) {
    try {
      const session = await ort.InferenceSession.create(new Uint8Array(graph), { executionProviders: [ep], externalData: [{ path: 'weights.f32', data }] });
      const [got] = await run(session, (x, y, c) => [x, y, (x * y) >> 8][c]); // export_web.py 의 시험 그림
      if (Math.abs(got - check) < 0.02) return session;
      console.warn(`v3 ${ep}: 점수가 다름 ${got} / ${check}`);
      await session.release();
    } catch (e) { console.warn(`v3 ${ep}`, e); }
  }
  throw new Error('v3를 이 브라우저에서 돌리지 못했어요');
}

let session, last = Promise.resolve(); // 한 번에 한 장씩
self.onmessage = ({ data: { id, pixels } }) => {
  last = last.then(async () => {
    try {
      const [a, b] = await run(await (session ??= open()), (x, y, c) => pixels[4 * (y * SIZE + x) + c]);
      postMessage({ id, score: (a + b) / 2 });
    } catch (e) { postMessage({ id, error: String(e) }); }
  });
};
