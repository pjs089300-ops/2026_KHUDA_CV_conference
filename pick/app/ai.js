// 가린 비교에 쓰는 팀원 모델 v3 (DINOv2 + 사람 평점). 추천에는 쓰지 않는다.
// 모델 파일(ai/)은 scripts/export_web_v3.py 로 만든다. 폴더가 없거나 주소에 ?ai=0 이 있으면 앱은 비교 없이 돈다.
import { FaceDetector, FilesetResolver } from './vendor/vision_bundle.mjs';

const SIZE = 224, MARGIN = 1.35;
let detector, worker, nextId = 0;
const waiting = new Map();

export const available = async () => new URLSearchParams(location.search).get('ai') !== '0' && fetch('ai/v3.json').then(r => r.ok, () => false);

async function load() {
  const files = await FilesetResolver.forVisionTasks(new URL('vendor', document.baseURI).href);
  detector = await FaceDetector.createFromOptions(files, { baseOptions: { modelAssetPath: 'ai/blaze_face_short_range.tflite', delegate: 'CPU' }, runningMode: 'IMAGE' });
  worker = new Worker('ai-worker.js', { type: 'module' });
  worker.onmessage = ({ data }) => { const w = waiting.get(data.id); waiting.delete(data.id); data.error ? w.fail(new Error(data.error)) : w.done(data.score); };
  worker.onerror = e => { for (const w of waiting.values()) w.fail(new Error(e.message)); waiting.clear(); };
}

// 원본(shared/features/face_crop.py)과 같이 얼굴 상자의 1.35배 정사각형을 224로 줄인다. 밖은 검정.
// 브라우저의 축소는 원본과 달라 v3의 순위가 바뀌므로, 넓이 평균(cv2.INTER_AREA)을 직접 계산한다.
function crop(photo) {
  const boxes = detector.detect(photo).detections.map(d => d.boundingBox);
  if (!boxes.length) return null;
  const b = boxes.reduce((a, c) => (c.width * c.height > a.width * a.height ? c : a)), [x, y, w, h] = [b.originX, b.originY, b.width, b.height].map(Math.trunc);
  const side = Math.round(Math.max(w, h) * MARGIN), ctx = new OffscreenCanvas(side, side).getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, side, side);
  ctx.drawImage(photo, -Math.round(x + w / 2 - side / 2), -Math.round(y + h / 2 - side / 2));
  const src = ctx.getImageData(0, 0, side, side).data, taps = Array.from({ length: SIZE }, (_, i) => tap(i, side)), out = new Uint8ClampedArray(4 * SIZE * SIZE);
  for (let r = 0; r < SIZE; r++) for (let c = 0; c < SIZE; c++) for (let q = 0; q < 3; q++) {
    let sum = 0;
    for (const [sy, wy] of taps[r]) for (const [sx, wx] of taps[c]) sum += src[4 * (sy * side + sx) + q] * wy * wx;
    out[4 * (r * SIZE + c) + q] = sum;
  }
  return out;
}
// 224칸 가운데 i번째 칸에 들어가는 원본 칸과 몫. 원본이 더 작으면 두 칸 사이를 잇는다(cv2.INTER_LINEAR).
function tap(i, side) {
  const k = side / SIZE;
  if (k <= 1) { const p = Math.max(0, Math.min(side - 1, (i + 0.5) * k - 0.5)), a = Math.floor(p); return [[a, 1 - p + a], [Math.min(a + 1, side - 1), p - a]]; }
  const from = i * k, to = from + k, list = [];
  for (let s = Math.floor(from); s < Math.min(side, to); s++) list.push([s, (Math.min(s + 1, to) - Math.max(s, from)) / k]);
  return list;
}

// 사진(canvas)마다 점수. 얼굴을 못 찾은 사진은 null
export async function score(photos) {
  await (load.once ??= load());
  return Promise.all(photos.map(photo => {
    const pixels = crop(photo);
    return pixels && new Promise((done, fail) => { waiting.set(++nextId, { done, fail }); worker.postMessage({ id: nextId, pixels }); });
  }));
}
