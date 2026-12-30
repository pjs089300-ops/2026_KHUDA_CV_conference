// 가상 사용자로 요소별 취향 학습을 시험한다. 가정과 기준은 DESIGN.md. 앱과 같은 logic.js를 쓴다.
import * as L from './app/logic.js';

const out = document.getElementById('o'), lines = [];
const say = s => { lines.push(s); out.textContent = lines.join('\n'); return new Promise(r => setTimeout(r)); };
const normal = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
const pct = v => (100 * v).toFixed(1) + '%', mean = L.average;
const PHOTOS = L.ROUNDS.flat(), PEOPLE = 2000, query = new URLSearchParams(location.search), CHOICES = +(query.get('n') ?? L.CHOICES);
// 추천할 수 있는 30가지 조합 전부. 이득은 이전 앱과 같은 자로 잰다.
const POSES = [[null, 0], [0, 1], [0, 2], [1, 1], [1, 2]].flatMap(([side, turn]) => [0, 1, 2].flatMap(chin => [0, 1].map(smile => ({ side, turn, chin, smile }))));

// 사람마다 요소별 단계의 진짜 매력
function person(kind, r) {
  const levels = n => {
    if (kind === 'none') return Array(n).fill(0);
    if (kind === 'strong') return L.shuffle([2, 0, 2 * r()].slice(0, n), r);
    return Array.from({ length: n }, () => normal(r) * 0.9 / Math.SQRT2); // 현실에 가까운 사람: 두 단계 차이의 표준편차 0.9
  };
  return Object.fromEntries(L.FACTORS.map(f => [f.key, levels(f.levels.length)]));
}

function run(seed, kind, { noise = 0.7, lapse = 0.05, flip = 0.5, mixed = 0, random = false } = {}) {
  const r = L.rng(seed), who = person(kind, r), flipTaste = normal(r) * flip, extra = new Map();
  const base = p => { // 진짜 매력. mixed = 요소끼리 얽힌 취향(더하기로 설명되지 않는 부분)
    const k = L.poseKey(p);
    if (!extra.has(k)) extra.set(k, normal(r) * mixed);
    return L.FACTORS.reduce((s, f) => s + (p[f.key] === null ? 0 : who[f.key][p[f.key]]), extra.get(k));
  };
  const photos = PHOTOS;
  const looks = photos.map(p => base(p) + normal(r) * noise);
  const taste = L.makeTaste(photos, r, random);
  const flipped = (p, facing) => (p.side === null ? facing : p.side !== facing) ? flipTaste : 0;
  const pick = (a, b) => { const facing = +(r() < 0.5), u = looks[a] + flipped(photos[a], facing) - looks[b] - flipped(photos[b], facing); return r() < (r() < lapse ? 0.5 : 1 / (1 + Math.exp(-u))); };
  for (let i = 0; i < CHOICES; i++) { const [a, b] = taste.next(); taste.answer(...(pick(a, b) ? [a, b] : [b, a])); }
  const { best, other } = L.recommend(taste.model, photos, r), all = POSES.map(base), avg = mean(all), top = Math.max(...all);
  // 앱 C처럼 쪽과 돌린 정도만 "완벽하게" 아는 추천: 턱과 표정은 아무거나
  const yaw = p => `${p.side}${p.turn}`, onlyYaw = Math.max(...[...new Set(POSES.map(yaw))].map(k => mean(POSES.map((p, i) => (yaw(p) === k ? all[i] : null)).filter(v => v !== null))));
  const rate = p => Math.max(1, Math.min(5, Math.round(3 + 0.5 * (base(p) - avg + normal(r) * noise) + 0.8 * normal(r))));
  return { who, factors: L.explain(taste.model, photos), gain: base(best) - avg, max: top - avg, onlyYaw: onlyYaw - avg, gap: rate(best) - rate(other) };
}
const many = (from, kind, opt) => Array.from({ length: PEOPLE }, (_, i) => run(from + i, kind, opt));
const share = (list, key = 'gain') => mean(list.map(p => p[key])) / mean(list.map(p => p.max));
const claims = (list, k, limit) => mean(list.map(p => +(p.factors[k].z >= limit[p.factors[k].levels.length])));

async function report(name, random, limit) {
  const o = { random }, worst = list => Math.max(...[0, 1, 2, 3].map(k => claims(list, k, limit)));
  const right = list => { const c = list.flatMap(p => p.factors.filter(f => f.best !== null && f.z >= limit[f.levels.length]).map(f => +(p.who[f.key][f.best] > p.who[f.key][f.worst]))); return [mean(c), c.length / list.length]; };
  await say(`\n== ${name} ==`);
  const strong = many(1e6, 'strong', o), real = many(2e6, 'real', o), none = many(3e6, 'none', o);
  await say(`1 뚜렷한 취향: 얻을 수 있는 이득 중 얻은 비율 ${pct(share(strong))} (75% 이상)`);
  await say(`2 취향 없음: 요소별 "뚜렷하다" 최대 ${pct(worst(none))} (10% 이하)`);
  await say(`3 현실: 뚜렷하다고 말한 요소의 방향이 맞음 ${pct(right(real)[0])} (90% 이상), 한 사람당 ${right(real)[1].toFixed(2)}개`);
  await say(`4 현실: 얻은 비율 ${pct(share(real))} (60% 이상), 추천이 평균 포즈보다 나은 사람 ${pct(mean(real.map(p => +(p.gain > 0))))} (80% 이상)`);
  await say(`5 현실: 쪽·돌린 정도만 완벽히 아는 추천이 얻는 비율 ${pct(share(real, 'onlyYaw'))} (4번보다 작아야 함)`);
  for (const [label, bad] of Object.entries({ '사진 우연 2배': { noise: 1.4 }, '아무거나 15%': { lapse: 0.15 }, '뒤집힘 선호 2배': { flip: 1 }, '요소끼리 얽힘': { mixed: 0.6 } }))
    await say(`6 ${label}: 취향 없음 ${pct(worst(many(4e6, 'none', { ...o, ...bad, mixed: 0 })))} (15% 이하), 현실 얻은 비율 ${pct(share(many(5e6, 'real', { ...o, ...bad })))} (45% 이상)`);
  const gaps = real.map(p => p.gap), m = mean(gaps), sd = Math.sqrt(mean(gaps.map(g => (g - m) ** 2)));
  await say(`보고: 만족도 차이(추천 − 무작위 포즈) 평균 ${m.toFixed(2)}점, 사람 간 표준편차 ${sd.toFixed(2)}, 확인에 필요한 사람 ${Math.ceil((2.486 * sd / m) ** 2)}명`);
}

const began = performance.now(), random = query.has('random');
const practice = many(0, 'none', { random }), limit = {}; // 연습용 난수: 8% 이하인 기준 중 가장 느슨한 것
for (const n of [2, 3]) for (limit[n] = 1; Math.max(...[0, 1, 2, 3].filter(k => L.FACTORS[k].levels.length === n).map(k => claims(practice, k, limit))) > 0.08;) limit[n] = +(limit[n] + 0.05).toFixed(2);
await report(`${random ? 'R 무작위로 묻기' : 'G 모르는 것부터 묻기'} · ${PHOTOS.length}장, ${CHOICES}번 · 기준값 ${JSON.stringify(limit)}`, random, limit);
await say(`\n끝 (${Math.round((performance.now() - began) / 1000)}초)`);
