// Two cluster-aware tests for the five planned comparisons, and a check of the error rate
// of each test. The plan was fixed before this was run: see plan/amendment_A23.md.
//   Wald test (primary):       null hypothesis = both models have the same AUROC
//   swap test (sensitivity):   null hypothesis = both models are exchangeable within every
//                              cluster, a stronger statement than equal AUROC
//
//   node null_tests.mjs              both tests, a few seconds
//   node null_tests.mjs --size       also the error-rate check, five comparisons in parallel
//   node null_tests.mjs --size nb    error-rate check of one comparison only
//   node null_tests.mjs --size all 12 500      another random seed (default 11)
//   node null_tests.mjs --size all 11 10000    the numbers in the paper: 10,000 null data sets for
//                              the bootstrap as well, a few minutes (default 500, planned in A23)
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import fs from 'node:fs';
const raw = fs.readFileSync(new URL('./data/test_unpaired_scores.csv', import.meta.url), 'utf8').trim().split(/\r?\n/).map((l) => l.split(','));
const head = raw[0], rows = raw.slice(1), y = rows.map((r) => +r[1]);
const names = (label) => [...new Set(rows.filter((r) => +r[1] === label).map((r) => r[2]))].sort();
const CA = names(1), CB = names(0), A = CA.length, B = CB.length;
const where = new Map([...CA.map((c, i) => [c, i]), ...CB.map((c, i) => [c, i])]);
const cl = rows.map((r) => where.get(r[2]));
const attack = y.flatMap((v, i) => (v ? [i] : [])), harmless = y.flatMap((v, i) => (v ? [] : [i]));
const NA = attack.length, NB = harmless.length;
const nA = new Float64Array(A), nB = new Float64Array(B);
attack.forEach((i) => nA[cl[i]]++); harmless.forEach((i) => nB[cl[i]]++);

const midranks = (s) => {
  const order = s.map((_, i) => i).sort((a, b) => s[a] - s[b]), out = new Float64Array(s.length);
  for (let i = 0; i < order.length;) {
    let j = i; while (j + 1 < order.length && s[order[j + 1]] === s[order[i]]) j++;
    for (let k = i; k <= j; k++) out[order[k]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  return out;
};
const score = (name) => midranks(rows.map((r) => +r[head.indexOf(name)]));
const kernel = (p, q) => { // attack rows scored by p, harmless rows by q
  const K = new Float64Array(A * B);
  for (const i of attack) for (const j of harmless) K[cl[i] * B + cl[j]] += p[i] > q[j] ? 1 : p[i] === q[j] ? 0.5 : 0;
  return K;
};
const generator = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
// two-sided p and 97.5% point of Student's t, by integrating the density
const lgamma = (x) => { // Stirling series after shifting x above 10
  let shift = 0; while (x < 10) { shift += Math.log(x); x += 1; }
  return (x - 0.5) * Math.log(x) - x + 0.5 * Math.log(2 * Math.PI) + 1 / (12 * x) - 1 / (360 * x ** 3) + 1 / (1260 * x ** 5) - shift;
};
const tTwoSided = (t, df) => { // substitution x = tan(u) * sqrt(df): integral of cos(u)^(df-1)
  const c = Math.exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / Math.sqrt(Math.PI);
  const lo = Math.atan(Math.abs(t) / Math.sqrt(df)), hi = Math.PI / 2, n = 4000, h = (hi - lo) / n;
  let s = 0; for (let i = 0; i <= n; i++) s += (i === 0 || i === n ? 1 : i % 2 ? 4 : 2) * Math.cos(lo + i * h) ** (df - 1);
  return Math.min(1, 2 * c * (s * h) / 3);
};
const DF = Math.min(A, B) - 1;
let T975 = 2; for (let lo = 1, hi = 5, k = 0; k < 60; k++) { T975 = (lo + hi) / 2; if (tTwoSided(T975, DF) > 0.05) lo = T975; else hi = T975; }

const wald = (D) => {
  let total = 0; for (let k = 0; k < D.length; k++) total += D[k];
  const d = total / (NA * NB); let va = 0; const col = new Float64Array(B);
  for (let i = 0; i < A; i++) { let s = 0; for (let j = 0; j < B; j++) { s += D[i * B + j]; col[j] += D[i * B + j]; } va += (s / NB - nA[i] * d) ** 2; }
  let vb = 0; for (let j = 0; j < B; j++) vb += (col[j] / NA - nB[j] * d) ** 2;
  const se = Math.sqrt((A / (A - 1)) * va / NA ** 2 + (B / (B - 1)) * vb / NB ** 2);
  return { d, se, t: d / se };
};
const holm = (p) => { const o = p.map((_, i) => i).sort((a, b) => p[a] - p[b]), out = []; let m = 0; o.forEach((k, r) => { m = Math.max(m, Math.min(1, (p.length - r) * p[k])); out[k] = m; }); return out; };

const comparators = ['nb', 'lr_all', 'protectai', 'judge_qwen', 'deberta_v3_base_seed13'];
const f = score('fusion');
const make = (name) => {
  const g = score(name), ff = kernel(f, f), gg = kernel(g, g), fg = kernel(f, g), gf = kernel(g, f);
  return { name, P: ff.map((v, i) => v - gg[i]), Q: fg.map((v, i) => v - gf[i]) };
};
const runTests = () => {
  const REPS = 100000;
  const results = comparators.map(make).map(({ name, P, Q }) => {
    const w = wald(P), pW = tTwoSided(w.t, DF);
    // swapping whole clusters makes the difference linear in the signs: sum(s_i a_i) + sum(t_j b_j)
    const a = new Float64Array(A), b = new Float64Array(B);
    for (let i = 0; i < A; i++) for (let j = 0; j < B; j++) { const p = P[i * B + j], q = Q[i * B + j]; a[i] += (p + q) / 2; b[j] += (p - q) / 2; }
    const observed = Math.abs(P.reduce((x, v) => x + v, 0)), random = generator(7); let k = 0;
    for (let r = 0; r < REPS; r++) {
      let s = 0; for (let i = 0; i < A; i++) s += random() < 0.5 ? a[i] : -a[i]; for (let j = 0; j < B; j++) s += random() < 0.5 ? b[j] : -b[j];
      if (Math.abs(s) >= observed - 1e-9) k++;
    }
    return { name, ...w, pW, k, pS: (1 + k) / (REPS + 1) };
  });
  const hW = holm(results.map((r) => r.pW)), hS = holm(results.map((r) => r.pS)), g3 = (x) => x.toPrecision(3);
  console.log(`${rows.length} rows, ${A} attack and ${B} harmless clusters, t with ${DF} df (97.5% point ${T975.toFixed(4)})\n`);
  console.log('FusionNN minus comparator: difference [95% Wald interval], SE, t | Wald p, Holm | swaps as large, swap p, Holm');
  results.forEach((r, i) => console.log(`  ${r.name.padEnd(24)}${r.d.toFixed(4)} [${(r.d - T975 * r.se).toFixed(4)}, ${(r.d + T975 * r.se).toFixed(4)}] ${r.se.toFixed(4)} ${r.t.toFixed(2).padStart(6)} | ${g3(r.pW)} ${g3(hW[i])} | ${r.k} ${g3(r.pS)} ${g3(hS[i])}`));
};

// Null data sets are made by swapping the two models at random for whole clusters.
const errorRate = (name, seed, sets) => {
  const { P, Q } = make(name), random = generator(seed), D = new Float64Array(A * B); let rw = 0, rb = 0;
  const s = new Float64Array(A), t = new Float64Array(B), wa = new Float64Array(A), wb = new Float64Array(B);
  for (let n = 0; n < 10000; n++) {
    for (let i = 0; i < A; i++) s[i] = random() < 0.5 ? 1 : -1;
    for (let j = 0; j < B; j++) t[j] = random() < 0.5 ? 1 : -1;
    for (let i = 0; i < A; i++) for (let j = 0; j < B; j++) D[i * B + j] = s[i] === t[j] ? s[i] * P[i * B + j] : s[i] * Q[i * B + j];
    if (Math.abs(wald(D).t) > T975) rw++;
    if (n >= sets) continue;
    let le = 0, ge = 0;
    for (let r = 0; r < 1000; r++) {
      wa.fill(0); wb.fill(0);
      for (let i = 0; i < A; i++) wa[(random() * A) | 0]++;
      for (let j = 0; j < B; j++) wb[(random() * B) | 0]++;
      let v = 0;
      for (let i = 0; i < A; i++) { if (!wa[i]) continue; let line = 0; for (let j = 0; j < B; j++) line += wb[j] * D[i * B + j]; v += wa[i] * line; }
      if (v <= 0) le++; if (v >= 0) ge++;
    }
    if (Math.min(1, 2 * (1 + Math.min(le, ge)) / 1001) < 0.05) rb++;
  }
  return `  ${name.padEnd(24)}${(rw / 100).toFixed(2)}% | ${(100 * rb / sets).toFixed(1)}%`;
};

const at = process.argv.indexOf('--size'), only = at > 0 ? process.argv[at + 1] : undefined, seed = Number(process.argv[at + 2]) || 11, sets = Number(process.argv[at + 3]) || 500;
if (!isMainThread) parentPort.postMessage(errorRate(workerData.name, workerData.seed, workerData.sets));
else {
  if (only && only !== 'all' && !comparators.includes(only)) throw new Error('choose one of: all ' + comparators.join(' '));
  if (!only || only === 'all') runTests();
  if (at > 0) {
    console.log(`\nShare of null data sets rejected at 0.05, seed ${seed}: Wald (10,000 sets) | percentile bootstrap (${sets.toLocaleString('en-US')} sets, 1,000 resamples)`);
    for (const name of only && only !== 'all' ? [only] : comparators)
      new Worker(new URL(import.meta.url), { workerData: { name, seed, sets } }).on('message', (line) => console.log(line));
  }
}
