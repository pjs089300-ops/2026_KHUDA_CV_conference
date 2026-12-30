// 요소별 취향 계산. 화면이나 카메라를 모르는 순수 함수만 둔다. 앱, 자체 점검, 모의실험이 같이 쓴다.
// 포즈 = { side: 0 왼얼(왼쪽 뺨이 보임, yaw 양수) | 1 오얼 | null 정면, turn: 0 정면 | 1 조금 | 2 많이,
//          chin: 0 내림 | 1 그대로 | 2 올림, smile: 0 편한 표정 | 1 웃는 얼굴 }

export const CHOICES = 20;
export const FACTORS = [
  { key: 'side', name: '왼얼·오얼', levels: ['왼얼', '오얼'], at: [0, 0], sign: [1, -1] },
  { key: 'turn', name: '돌린 정도', levels: ['정면', '조금 돌리기', '많이 돌리기'], at: [1, 2, 3], sign: [1, 1, 1] },
  { key: 'chin', name: '턱 높이', levels: ['턱 내리기', '턱 그대로', '턱 올리기'], at: [4, 5, 6], sign: [1, 1, 1] },
  { key: 'smile', name: '표정', levels: ['편한 표정', '웃는 얼굴'], at: [7, 7], sign: [1, -1] },
];
const N = 8, SHRINK = 0.86; // SHRINK: 사진마다의 우연 때문에 선택이 덜 뚜렷해지는 정도
const PRIOR_VAR = Array.from({ length: N }, (_, i) => (i > 0 && i < 7 ? 0.64 : 0.32)); // 어느 요소든 두 단계의 차이는 표준편차 1.13

export function vec(pose) {
  const x = new Float64Array(N);
  for (const f of FACTORS) if (pose[f.key] !== null) x[f.at[pose[f.key]]] += f.sign[pose[f.key]];
  return x;
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < N; i++) s += a[i] * b[i]; return s; };
const minus = (a, b) => a.map((v, i) => v - b[i]);
const spread = (cov, x) => { let s = 0; for (let i = 0; i < N; i++) if (x[i]) for (let j = 0; j < N; j++) s += x[i] * cov[i][j] * x[j]; return s; };

export function rng(seed) { // mulberry32
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function shuffle(list, rand) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

function inverse(m) { // 가우스-조르단. 사전 분포 덕분에 항상 역행렬이 있다.
  const a = m.map((r, i) => [...r, ...r.map((_, j) => +(i === j))]);
  for (let c = 0; c < N; c++) {
    const p = a[c][c];
    for (let j = c; j < 2 * N; j++) a[c][j] /= p;
    for (let r = 0; r < N; r++) if (r !== c && a[r][c]) { const k = a[r][c]; for (let j = c; j < 2 * N; j++) a[r][j] -= k * a[c][j]; }
  }
  return a.map(r => r.slice(N));
}

// 베이지안 로지스틱 회귀(라플라스 근사). wins = 이긴 사진 − 진 사진
export function fit(wins, start = new Float64Array(N)) {
  let mean = Float64Array.from(start), cov;
  for (let step = 0; step < 6; step++) {
    const g = mean.map((m, i) => -m / PRIOR_VAR[i]), h = PRIOR_VAR.map((v, i) => PRIOR_VAR.map((_, j) => (i === j ? 1 / v : 0)));
    for (const x of wins) {
      const p = 1 / (1 + Math.exp(-SHRINK * dot(mean, x))), w = SHRINK * SHRINK * p * (1 - p);
      for (let i = 0; i < N; i++) if (x[i]) { g[i] += SHRINK * (1 - p) * x[i]; for (let j = 0; j < N; j++) h[i][j] += w * x[i] * x[j]; }
    }
    cov = inverse(h);
    mean = mean.map((m, i) => m + dot(cov[i], g));
  }
  return { mean, cov };
}

// 고르기: 덜 쓴 사진 가운데 지금 가장 모르는 것을 알려 주는 쌍. random이면 아무 쌍(모의실험 비교용).
const pairKey = (a, b) => `${Math.min(a, b)}/${Math.max(a, b)}`;
export function makeTaste(photos, rand, random = false) {
  const xs = photos.map(vec), used = photos.map(() => 0), asked = new Set(), wins = [];
  let model = fit(wins);
  return {
    next() {
      const least = [...used].sort((a, b) => a - b)[1]; // 두 장은 고를 수 있어야 한다
      let best;
      for (let cap = least; !best && cap <= CHOICES; cap++) { // 남은 쌍을 모두 물었으면 더 쓴 사진까지 넓힌다
        const pool = shuffle(photos.map((_, i) => i).filter(i => used[i] <= cap), rand);
        let top = -1;
        for (let i = 0; i < pool.length; i++) for (let j = 0; j < i; j++) {
          if (asked.has(pairKey(pool[i], pool[j]))) continue;
          const v = random ? rand() : spread(model.cov, minus(xs[pool[i]], xs[pool[j]]));
          if (v > top) { top = v; best = [pool[i], pool[j]]; }
        }
      }
      asked.add(pairKey(...best));
      for (const i of best) used[i]++;
      return best;
    },
    answer(winner, loser) { wins.push(minus(xs[winner], xs[loser])); model = fit(wins, model.mean); },
    get model() { return model; },
  };
}

export const THRESHOLD = { 2: 1.8, 3: 1.65 }; // 단계 수마다 "뚜렷하다"고 말하는 기준. 모의실험 연습용 난수로 정한다.
// 요소마다 가장 좋은 단계와 가장 나쁜 단계, 그 차이(size), 뚜렷한지(clear)
export function explain({ mean, cov }, photos) {
  return FACTORS.map(f => {
    const seen = f.levels.map((_, l) => l).filter(l => photos.some(p => p[f.key] === l));
    if (seen.length < 2) return { ...f, best: null, clear: false, size: 0, z: 0 };
    const unit = l => { const x = new Float64Array(N); x[f.at[l]] = f.sign[l]; return x; };
    const order = seen.sort((a, b) => dot(mean, unit(b)) - dot(mean, unit(a))), best = order[0], worst = order.at(-1);
    const x = minus(unit(best), unit(worst)), size = dot(mean, x), z = size / Math.sqrt(spread(cov, x));
    return { ...f, best, worst, size, z, clear: z >= THRESHOLD[f.levels.length] };
  });
}

// 추천: 찍어 본 단계들로 만들 수 있는 모든 조합 가운데 합이 가장 큰 포즈. 비교에 쓸 다른 포즈 하나는 무작위
export const poseKey = p => [p.side ?? '-', p.turn, p.chin, p.smile].join('');
export function recommend({ mean }, photos, rand) {
  const levels = key => [...new Set(photos.map(p => p[key]))], turned = new Map(photos.map(p => [`${p.side}${p.turn}`, { side: p.side, turn: p.turn }]));
  const poses = [...turned.values()].flatMap(t => levels('chin').flatMap(chin => levels('smile').map(smile => ({ ...t, chin, smile }))));
  const value = p => dot(mean, vec(p)), best = shuffle(poses, rand).reduce((a, b) => (value(b) > value(a) ? b : a));
  const others = poses.filter(p => poseKey(p) !== poseKey(best));
  return { best, other: others[Math.floor(rand() * others.length)], value };
}

// 한 바퀴 = 정면, 왼얼 2, 오얼 2, 턱 내림, 턱 올림. 편한 표정으로 한 바퀴, 웃는 얼굴로 한 바퀴.
export const ROUNDS = [0, 1].map(smile => [[null, 0, 1], [0, 1, 1], [0, 2, 1], [1, 1, 1], [1, 2, 1], [null, 0, 0], [null, 0, 2]]
  .map(([side, turn, chin]) => ({ side, turn, chin, smile })));

export const average = list => list.reduce((s, v) => s + v, 0) / list.length;
// 결과 코드. 사진도 개인정보도 없다. 칸 설명은 README.md
export function makeCode({ best, factors, scores, oneSided, seconds, agree }) {
  const cell = v => (v === null || v === undefined ? '-' : v);
  return ['T3', poseKey(best), factors.map(f => (f.clear ? f.best : f.best === null ? 'x' : '-')).join(''),
    cell(scores.best), cell(scores.other), cell(scores.usual), +oneSided, Math.round(seconds),
    cell(scores.taste), cell(scores.ai), cell(agree)].join('.');
}
