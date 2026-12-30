import { FaceLandmarker, FilesetResolver } from './vendor/vision_bundle.mjs';
import { CHOICES, ROUNDS, FACTORS, makeTaste, explain, recommend, shuffle, average, makeCode } from './logic.js';
import * as ai from './ai.js';

const $ = id => document.getElementById(id);
const show = id => { for (const s of document.querySelectorAll('section')) s.hidden = s.id !== id; document.body.dataset.at = id; scrollTo(0, 0); };
const SIZE = 480, video = $('video'), rand = Math.random;
let landmarker, startedAt;
const hasAI = ai.available();
hasAI.then(on => { $('aiSize').hidden = !on; });

// ---------- 시작 ----------
$('open').onclick = async () => {
  if (!await camera($('open'), $('openMsg'))) return;
  startedAt = performance.now();
  run().catch(e => { console.error(e); stopCamera(); $('failed').textContent = e.friendly || '문제가 생겨 멈췄어요. 다시 해 주세요.'; show('fail'); });
};

async function camera(button, message) {
  button.disabled = true;
  message.textContent = landmarker ? '카메라를 켜는 중이에요.' : '카메라를 켜는 중이에요. 처음에는 18MB를 받느라 조금 걸려요.';
  try {
    if (!navigator.mediaDevices) throw Object.assign(new Error(), { name: 'Insecure' });
    const stream = await openCamera();
    video.srcObject = stream;
    stream.getVideoTracks()[0].onended = () => { say('카메라가 꺼졌어요', '새로고침해서 다시 시작해 주세요.'); };
    await video.play();
    landmarker ||= await loadModel();
    message.textContent = '';
    return true;
  } catch (e) {
    console.error(e);
    stopCamera();
    message.textContent = {
      NotAllowedError: '카메라가 막혀 있어요. 주소창 옆 설정에서 카메라를 허용한 뒤 다시 눌러 주세요.',
      NotFoundError: '카메라를 찾지 못했어요. 카메라를 연결한 뒤 다시 눌러 주세요.',
      NotReadableError: '다른 프로그램이 카메라를 쓰고 있어요. 그 프로그램을 닫고 다시 눌러 주세요.',
      Insecure: '이 주소에서는 카메라를 쓸 수 없어요. https 주소나 localhost로 열어 주세요.',
    }[e.name] || '준비하지 못했어요. 다시 눌러 주세요.';
    return false;
  } finally { button.disabled = false; }
}

// 노트북에서는 연결된 휴대폰 같은 가상 카메라가 먼저 잡힐 수 있어 진짜 카메라로 바꾼다. 이름은 카메라를 허용한 뒤에만 보인다.
async function openCamera() {
  const virtual = /virtual|가상/i, size = { width: { ideal: 1280 }, height: { ideal: 720 } };
  const open = which => navigator.mediaDevices.getUserMedia({ video: { ...which, ...size }, audio: false });
  let stream, error;
  try {
    stream = await open({ facingMode: 'user' });
    if (!virtual.test(stream.getVideoTracks()[0].label)) return stream;
  } catch (e) { error = e; }
  const real = (await navigator.mediaDevices.enumerateDevices()).find(d => d.kind === 'videoinput' && d.label && !virtual.test(d.label));
  if (!real) { if (error) throw error; return stream; }
  stream?.getTracks().forEach(t => t.stop());
  return open({ deviceId: { exact: real.deviceId } });
}

async function loadModel() {
  const files = await FilesetResolver.forVisionTasks(new URL('vendor', document.baseURI).href);
  const make = delegate => FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: 'vendor/face_landmarker.task', delegate },
    runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  return make('GPU').catch(() => make('CPU'));
}

function stopCamera() {
  video.srcObject?.getTracks().forEach(t => t.stop());
  video.srcObject = null;
}

// ---------- 얼굴 재기 ----------
function measure(now) {
  const r = landmarker.detectForVideo(video, now), lm = r.faceLandmarks[0], m = r.facialTransformationMatrixes?.[0]?.data;
  if (!lm || !m) return null;
  const deg = 180 / Math.PI, W = video.videoWidth, H = video.videoHeight;
  const shape = Object.fromEntries((r.faceBlendshapes[0]?.categories ?? []).map(c => [c.categoryName, c.score]));
  const xs = lm.map(p => p.x * W), ys = lm.map(p => p.y * H);
  const box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  return {
    now, lm,
    // 행렬의 셋째 축 = 얼굴이 보는 방향. 화면(뒤집지 않은 영상)의 왼쪽을 보면 왼쪽 뺨이 보이므로 양수.
    yaw: -Math.atan2(m[8], m[10]) * deg, pitch: Math.asin(Math.max(-1, Math.min(1, m[9]))) * deg, roll: Math.atan2(m[1], m[0]) * deg,
    blink: Math.min(shape.eyeBlinkLeft, shape.eyeBlinkRight),
    height: Math.hypot((lm[10].x - lm[152].x) * W, (lm[10].y - lm[152].y) * H, (lm[10].z - lm[152].z) * W),
    cx: (box[0] + box[2]) / 2, cy: (box[1] + box[3]) / 2, box, W, H,
  };
}

const small = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
small.canvas.width = small.canvas.height = 96;
function gray(x, y, w, h) { // 영상 일부의 밝기 96×96
  small.drawImage(video, x, y, w, h, 0, 0, 96, 96);
  const d = small.getImageData(0, 0, 96, 96).data, g = new Float32Array(96 * 96);
  for (let i = 0; i < g.length; i++) g[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
  return g;
}
function sharpness(g) { // 라플라시안 분산의 로그
  const l = [];
  for (let y = 1; y < 95; y++) for (let x = 1; x < 95; x++) { const i = y * 96 + x; l.push(4 * g[i] - g[i - 1] - g[i + 1] - g[i - 96] - g[i + 96]); }
  const m = average(l);
  return Math.log(1 + l.reduce((s, v) => s + (v - m) ** 2, 0) / l.length);
}
// 양쪽 뺨 밝기 비율(로그2). 50 = 오른쪽 뺨, 280 = 왼쪽 뺨.
function lightGap(f) {
  const r = f.height * 0.08, cheek = i => average(gray(f.lm[i].x * f.W - r, f.lm[i].y * f.H - r, 2 * r, 2 * r));
  return Math.log2((cheek(280) + 1) / (cheek(50) + 1));
}

function crop(f) { // 얼굴 크기를 맞춘 정사각형 사진
  const side = f.height * 1.75, ctx = document.createElement('canvas').getContext('2d');
  ctx.canvas.width = ctx.canvas.height = SIZE;
  ctx.fillStyle = '#999';
  ctx.fillRect(0, 0, SIZE, SIZE);
  const k = SIZE / side;
  ctx.drawImage(video, (side / 2 - f.cx) * k, (side * 0.54 - f.cy) * k, f.W * k, f.H * k);
  return ctx.canvas;
}

// ---------- 전체 순서 ----------
const LIGHT_LIMIT = 0.5; // 양쪽 뺨 밝기가 이만큼(로그2) 다르면 빛이 한쪽에서 오는 것
async function run() {
  show('capture');
  const usual = await selfie(), photos = [];
  let oneSided;
  for (const [i, spots] of ROUNDS.entries()) {
    const base = await ready(`${i + 1}/${ROUNDS.length}바퀴 · ${['편한 표정', '웃는 얼굴'][i]}`, ['편한 표정으로 정면을 봐 주세요', '이번엔 내가 좋아하는 웃음으로'][i],
      ['시작을 누르고 고개로 점을 채우면 저절로 찍혀요.', '앱은 웃음을 판정하지 않아요. 웃는 얼굴이 되면 시작을 누르고 그대로 돌려 주세요.'][i]);
    oneSided ??= Math.abs(base.light) > LIGHT_LIMIT;
    photos.push(...await around(spots, base));
  }
  stopCamera();
  if (photos.length < 8) throw Object.assign(new Error(), { friendly: '찍힌 사진이 부족해요. 밝은 곳에서 다시 해 주세요.' });

  const luma = [...photos].sort((a, b) => a.luma - b.luma)[photos.length >> 1].luma, watched = hasAI.then(on => (on ? ai.score(photos.map(p => p.frame)) : null)).catch(e => { console.warn(e); return null; });
  const { model, picks } = await choose(photos, luma);
  const { best, other, value } = recommend(model, photos, rand), liked = [...photos].sort((a, b) => value(b) - value(a));
  $('peek').replaceChildren(...liked.slice(0, 4).map(p => picture(p, luma)));
  show('again2');
  await new Promise(done => { $('reopen').onclick = async () => { if (await camera($('reopen'), $('reopenMsg'))) done(); }; });
  show('capture');
  const base = await ready('새 포즈 2장', '편한 표정으로 정면을 봐 주세요', '시작을 누르면 새 포즈를 하나씩 알려드려요.'), fresh = [];
  for (const [i, kind] of shuffle(['best', 'other'], rand).entries()) {
    const target = kind === 'best' ? best : other, photo = await pose(target, base, `새 포즈 ${i + 1}/2`);
    if (photo) fresh.push({ ...target, ...photo, kind });
  }
  stopCamera();

  // 가린 비교: 이미 찍은 14장에서 AI가 고른 사진과 내 취향이 고른 사진도 함께 점수를 매긴다. 준비가 안 됐으면 1분 뒤 비교 없이 넘어간다.
  controls('거의 다 됐어요', '', '');
  say('AI가 사진을 고르는 중이에요');
  const seen = await Promise.race([watched, wait(60000)]), shots = { ...Object.fromEntries(fresh.map(p => [p.kind, p])), usual };
  let agree;
  if (seen) {
    const top = seen.indexOf(Math.max(...seen.map(v => v ?? -Infinity)));
    Object.assign(shots, { taste: liked[0], ai: photos[top] });
    agree = picks.filter(([won, lost]) => seen[won] > seen[lost]).length;
  }
  await rate([...new Set(Object.values(shots))], luma);
  finish({ best, factors: explain(model, photos), shots, liked, luma, oneSided, agree });
}

// ---------- 촬영 ----------
const say = (a, b = '') => { if ($('guide').textContent !== a) $('guide').textContent = a; if ($('sub').textContent !== b) $('sub').textContent = b; };

// 새 영상 장면마다 얼굴을 재서 onFace를 부른다. onFace가 true를 돌려주면 끝난다.
function watch(onFace, onLost = () => {}) {
  return new Promise((done, fail) => {
    let prev = null, lastVideoTime = -1, seenAt = performance.now();
    const step = now => {
      if (!video.srcObject) return;
      try {
        if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
          lastVideoTime = video.currentTime;
          const f = measure(now);
          if (f) {
            seenAt = now;
            const shown = Math.min(f.W, f.H * $('view').clientWidth / $('view').clientHeight) / 2; // 화면에 보이는 폭의 절반
            f.speed = prev ? Math.abs(f.yaw - prev.yaw) / Math.max(0.001, (now - prev.now) / 1000) : 99;
            f.place = f.height < f.H * 0.22 ? '조금 더 가까이 와 주세요'
              : f.box[1] < 0 || f.box[3] > f.H || f.box[2] - f.box[0] > 2 * shown ? '조금 뒤로 가 주세요'
              : f.box[0] < f.W / 2 - shown || f.box[2] > f.W / 2 + shown ? '얼굴을 화면 가운데로 옮겨 주세요' : '';
            prev = f;
            if (onFace(f)) return done();
          } else {
            onLost();
            if (now - seenAt > 700) say('얼굴이 보이지 않아요', '카메라를 눈높이에 두고 얼굴을 가운데에 맞춰 주세요.');
          }
        }
      } catch (e) { return fail(e); }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}

// 같은 포즈의 장면들 가운데 가장 선명한 것만 shot에 남긴다
function keepSharper(shot, f) {
  const s = f.height * 0.6, g = gray(f.cx - s / 2, f.cy - s / 2, s, s), sharp = sharpness(g);
  shot.n = (shot.n ?? 0) + 1;
  if (sharp > (shot.sharp ?? -1)) Object.assign(shot, { sharp, luma: average(g), yaw: f.yaw, canvas: crop(f), frame: whole(f) });
}
function whole(f) { // AI는 자르지 않은 화면에서 얼굴을 직접 찾아야 원본과 같은 점수를 낸다
  const c = new OffscreenCanvas(f.W, f.H);
  c.getContext('2d').drawImage(video, 0, 0);
  return c;
}
function flash() { $('view').classList.remove('shot'); void $('view').offsetWidth; $('view').classList.add('shot'); }
function controls(step, button, skip) {
  $('step').textContent = step;
  $('start').hidden = !button; $('start').textContent = button; $('skip').hidden = !skip; $('skip').textContent = skip;
  $('beads').replaceChildren(); $('film').replaceChildren(); $('dot').hidden = true;
}

// 평소 셀카: 누르고 3초 뒤에 찍는다
async function selfie() {
  const shot = {};
  let at = 0;
  controls('먼저, 평소 셀카 1장', '3초 뒤에 찍기', '');
  $('start').onclick = () => { at = performance.now() + 3000; $('start').hidden = true; };
  await watch(f => {
    $('start').disabled = !!f.place;
    const left = Math.ceil((at - f.now) / 1000);
    say(f.place || '평소처럼 포즈를 잡아 주세요', '나중에 추천 포즈와 비교할 사진이에요.');
    $('count').textContent = at && left > 0 ? left : '';
    if (at && left <= 0 && f.blink < 0.5 && !f.place) keepSharper(shot, f);
    return shot.n >= 3;
  });
  flash();
  return { ...shot, kind: 'usual', side: Math.abs(shot.yaw) < 6 ? null : +(shot.yaw < 0) };
}

// 정면에서 시작을 누를 때의 턱 높이와 빛을 기준으로 삼는다
async function ready(step, text, note) {
  let base, go = false;
  controls(step, '시작', '');
  $('start').onclick = () => { go = true; };
  await watch(f => {
    const ok = !f.place && Math.abs(f.yaw) < 8 && Math.abs(f.roll) < 12;
    $('start').disabled = !ok;
    say(f.place || text, note);
    if (go && ok && f.blink < 0.5) base = { pitch: f.pitch, light: lightGap(f) };
    return !!base;
  }, () => { $('start').disabled = true; });
  return base;
}

const YAW = [[-6, 6], [12, 20], [24, 34]], CHIN = [[-18, -8], [-6, 6], [8, 18]]; // 도. 턱은 기준과의 차이
const middle = ([lo, hi]) => (lo + hi) / 2, between = (v, [lo, hi], slack) => v >= lo - slack && v <= hi + slack;
const matches = (f, t, base, slack = 0) => between(t.side === 1 ? -f.yaw : f.yaw, YAW[t.turn], slack) && between(f.pitch - base.pitch, CHIN[t.chin], slack) && f.blink < 0.5 && Math.abs(f.roll) < 15 && f.speed < 45;
// 거울처럼 보이는 화면에서 고개가 가리키는 자리
const put = (el, yaw, chin) => { el.style.left = `${50 + Math.max(-38, Math.min(38, yaw)) * 1.3}%`; el.style.top = `${50 - Math.max(-26, Math.min(26, chin)) * 1.7}%`; };
function bead(t, name = '') {
  const el = Object.assign(document.createElement('i'), { className: name });
  el.dataset.pose = `${t.side ?? '-'}${t.turn}${t.chin}`;
  put(el, middle(YAW[t.turn]) * (t.side === 1 ? -1 : 1), middle(CHIN[t.chin]));
  return el;
}
const point = (f, base) => { $('dot').hidden = false; put($('dot'), f.yaw, f.pitch - base.pitch); };

// 한 바퀴: 어느 순서로든 고개로 점을 채우면 그 포즈가 찍힌다. 그만하면 찍힌 것만 쓴다.
async function around(spots, base) {
  const shots = spots.map(() => ({})), beads = spots.map(t => bead(t)), slots = spots.map(() => document.createElement('i')), full = s => s.n >= 3;
  let stop = false, slowUntil = 0;
  controls($('step').textContent, '', '여기까지만 찍기');
  $('beads').append(...beads); $('film').append(...slots);
  $('skip').onclick = () => { stop = true; };
  await watch(f => {
    point(f, base);
    const left = spots.filter((_, i) => !full(shots[i])), sideways = left.some(t => t.turn);
    if (f.speed > 45) slowUntil = f.now + 700; // 안내가 깜빡이지 않게 잠시 유지한다
    say(f.place || (f.now < slowUntil ? '조금만 천천히' : sideways ? '고개를 천천히 좌우로' : '이제 턱을 위아래로'), `흰 점을 고개로 채워 주세요. ${spots.length - left.length}/${spots.length}`);
    if (!f.place) for (const [i, t] of spots.entries()) if (matches(f, t, base)) {
      const before = full(shots[i]);
      keepSharper(shots[i], f); // 다 찬 뒤에도 더 선명한 장면이 나오면 바꾼다
      if (!before && full(shots[i])) { beads[i].className = 'got'; slots[i].append(picture({ ...t, ...shots[i] })); flash(); }
    }
    return stop || shots.every(full);
  });
  return spots.map((t, i) => ({ ...t, ...shots[i] })).filter(full);
}

// 새 포즈 하나: 점에 맞추고 1.5초 있으면 찍힌다. 건너뛰면 null
const words = t => `${t.side === null ? '정면으로' : `고개를 ${turnTo(t.side)}으로 ${['', '조금', '많이'][t.turn]}`}, ${['턱은 살짝 내리고', '턱은 그대로', '턱은 살짝 올리고'][t.chin]}, ${t.smile ? '웃으면서' : '편한 표정으로'}`;
const turnTo = side => (side === 0 ? '오른쪽' : '왼쪽'); // 왼얼은 고개를 몸 기준 오른쪽으로 돌린다
async function pose(t, base, step) {
  let since = null, shot = {}, stop = false;
  controls(step, '', '이 포즈 건너뛰기');
  $('beads').append(bead(t, 'aim'));
  $('skip').onclick = () => { stop = true; };
  const reset = () => { since = null; shot = {}; $('count').textContent = ''; };
  await watch(f => {
    point(f, base);
    say(f.place || words(t), '점에 맞추고 있으면 셋을 센 뒤 찍어요.');
    if (f.place || !matches(f, t, base, since === null ? 1 : 5)) reset(); // 한번 맞추면 조금 흔들려도 이어서 센다
    else {
      since ??= f.now;
      const left = Math.ceil((since + 1500 - f.now) / 500);
      $('count').textContent = left > 0 ? left : '';
      if (left <= 0) keepSharper(shot, f);
    }
    return stop || shot.n >= 3;
  }, reset);
  $('count').textContent = '';
  if (stop) return null;
  flash();
  return shot;
}

// ---------- 사진 보여주기: 밝기와 바라보는 방향(facing)을 맞춘다 ----------
function draw(canvas, photo, facing, luma) {
  canvas.width = canvas.height = SIZE;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if ((photo.side ?? 0) !== facing) { ctx.translate(SIZE, 0); ctx.scale(-1, 1); }
  ctx.drawImage(photo.canvas, 0, 0);
  const img = ctx.getImageData(0, 0, SIZE, SIZE), k = Math.max(0.7, Math.min(1.4, luma / photo.luma));
  for (let i = 0; i < img.data.length; i++) if (i % 4 !== 3) img.data[i] *= k;
  ctx.putImageData(img, 0, 0);
}
// 결과나 필름에 넣을 사진. 거울에 비친 모습 그대로 보여준다.
function picture(photo, luma = photo.luma) {
  const c = document.createElement('canvas');
  draw(c, photo, +!(photo.side ?? 0), luma);
  return c;
}
// 버튼 가운데 하나가 눌리기를 기다린다. 250ms 안에 연달아 눌린 것은 버린다.
function pressed(buttons) {
  const shownAt = performance.now();
  return new Promise(done => buttons.forEach((b, i) => { b.onclick = () => { if (performance.now() - shownAt >= 250) { b.blur(); done(i); } }; }));
}

// ---------- 고르기 ----------
const wait = ms => new Promise(done => setTimeout(done, ms));
async function choose(photos, luma) {
  show('choose');
  const picks = [], taste = makeTaste(photos, rand), buttons = [$('left'), $('right')];
  for (const [n, facing] of shuffle(Array.from({ length: CHOICES }, (_, i) => i % 2), rand).entries()) {
    const pair = shuffle(taste.next(), rand);
    buttons.forEach((b, i) => { b.className = 'photo'; draw(b.firstElementChild, photos[pair[i]], facing, luma); });
    $('chooseCount').textContent = `${n + 1}/${CHOICES}`;
    const won = await pressed(buttons);
    taste.answer(pair[won], pair[1 - won]);
    picks.push([pair[won], pair[1 - won]]);
    buttons.forEach((b, i) => { b.onclick = null; b.classList.add(i === won ? 'won' : 'lost'); });
    $('chooseBar').style.width = `${100 * (n + 1) / CHOICES}%`;
    await wait(260);
  }
  for (const b of buttons) b.firstElementChild.width = 0;
  return { model: taste.model, picks };
}

// ---------- 추천을 모르는 채로 만족도 ----------
async function rate(photos, luma) {
  show('rate');
  for (const [i, p] of shuffle(photos, rand).entries()) {
    draw($('ratePhoto'), p, +(rand() < 0.5), luma);
    p.score = 1 + await pressed([...$('scores').children]);
    $('rateBar').style.width = `${100 * (i + 1) / photos.length}%`;
  }
  $('ratePhoto').width = 0;
}

// ---------- 결과 ----------
const make = (tag, props, ...inside) => { const el = Object.assign(document.createElement(tag), props); el.append(...inside); return el; };
function finish({ best, factors, shots, liked, luma, oneSided, agree }) {
  const scores = Object.fromEntries(Object.entries(shots).map(([k, p]) => [k, p.score])), d = new Date();
  $('headline').textContent = best.side === null ? '정면' : FACTORS[0].levels[best.side];
  $('pose').textContent = words(best).replace('정면으로, ', '');
  $('unsure').hidden = factors.some(f => f.clear);
  $('light').hidden = !oneSided;
  $('strip').replaceChildren(...liked.slice(0, 4).map(p => picture(p, luma)));
  $('stamp').textContent = `내 취향 베스트 4 · ${d.getFullYear()}. ${d.getMonth() + 1}. ${d.getDate()}.`;

  $('factors').replaceChildren(...factors.map(f => make('li', {}, make('b', { textContent: f.name + (f.best === null ? ' (비교 안 함)' : '') }),
    make('span', {}, ...f.levels.map((l, i) => make('i', { textContent: l, className: i !== f.best ? '' : f.clear ? 'clear' : 'lean' }))))));

  const graded = list => list.filter(([k]) => shots[k]).map(([k, name]) => make('div', {}, picture(shots[k], luma), make('b', { textContent: `${scores[k]}점` }), make('span', { textContent: name })));
  $('points').replaceChildren(...graded([['best', '추천 포즈'], ['other', '아무 포즈'], ['usual', '평소 셀카']]));
  $('versus').hidden = !shots.ai;
  if (shots.ai) {
    const same = shots.ai === shots.taste;
    $('duel').replaceChildren(...graded(same ? [['ai', '둘 다 고른 사진']] : [['taste', '내 취향이 고른 사진'], ['ai', 'AI가 고른 사진']]));
    $('duelNote').textContent = `${same ? 'AI와 내 취향이 같은 사진을 골랐어요. ' : ''}AI의 점수는 내 선택 ${CHOICES}번 중 ${agree}번과 같았어요. 아무거나 골라도 ${CHOICES / 2}번쯤은 같아요.`;
  }
  const rivals = [scores.other, scores.usual].filter(v => v !== undefined);
  $('scoresNote').textContent = scores.best === undefined ? '추천 포즈를 찍지 않아 비교하지 못했어요.'
    : rivals.every(v => scores.best > v) ? '추천 포즈에 가장 높은 점수를 줬어요.' : '이번에는 추천 포즈가 단독 1등이 아니었어요. 추천을 그대로 믿지는 마세요.';
  $('code').textContent = makeCode({ best, factors, scores, oneSided, seconds: (performance.now() - startedAt) / 1000, agree });
  show('result');
}
for (const b of document.querySelectorAll('.again')) b.onclick = () => location.reload();
