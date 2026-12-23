// Recomputes the main numbers of the paper from the released scores.
// Needs only Node.js 18 or newer: no packages, no GPU, no dataset text.
//   node recompute.mjs                 tables 3 and 4, then B = 2,000 and B = 100,000
//   node recompute.mjs 2000            the same with B = 2,000 only
//   node recompute.mjs 100000 8        another number of resamples and another seed
// This code is independent of the original Python module (original/stats.py, NumPy PCG64,
// seed 13). It uses its own random generator (mulberry32, seed 7 by default), so intervals
// and p values agree with data/decision.json up to resampling error, not digit for digit.
import fs from 'node:fs';
const DATA = new URL('./data/', import.meta.url);
const read = (name) => {
  const [head, ...rows] = fs.readFileSync(new URL(name, DATA), 'utf8').trim().split(/\r?\n/).map((l) => l.split(','));
  return rows.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i]])));
};
const rows = read('test_unpaired_scores.csv');
const y = rows.map((r) => +r.label);
const names = (label) => [...new Set(rows.filter((r) => +r.label === label).map((r) => r.cluster_id))].sort();
const [A, B] = [names(1), names(0)];
const index = new Map([...A.map((c, i) => [c, i]), ...B.map((c, i) => [c, i])]);
const cl = rows.map((r) => index.get(r.cluster_id));
const attack = y.flatMap((v, i) => (v ? [i] : [])), harmless = y.flatMap((v, i) => (v ? [] : [i]));
const na = new Float64Array(A.length), nb = new Float64Array(B.length);
attack.forEach((i) => na[cl[i]]++); harmless.forEach((i) => nb[cl[i]]++);

// wins (ties count half) of every attack cluster over every harmless cluster
const kernel = (s) => {
  const K = new Float64Array(A.length * B.length);
  for (const i of attack) for (const j of harmless) K[cl[i] * B.length + cl[j]] += s[i] > s[j] ? 1 : s[i] === s[j] ? 0.5 : 0;
  return K;
};
const sum = (v) => v.reduce((a, b) => a + b, 0);
const auroc = (K) => sum(K) / (attack.length * harmless.length);
const column = (table, name) => table.map((r) => +r[name]);
const models = Object.keys(rows[0]).filter((k) => !['instance_id', 'label', 'cluster_id'].includes(k));
const K = Object.fromEntries(models.map((m) => [m, kernel(column(rows, m))]));

console.log(`${rows.length} rows: ${attack.length} attack in ${A.length} clusters, ${harmless.length} harmless in ${B.length} clusters`);
console.log('\nTable 3, AUROC');
for (const m of [...models].sort((a, b) => sum(K[b]) - sum(K[a]))) console.log(`  ${m.padEnd(26)}${auroc(K[m]).toFixed(4)}`);

const byId = Object.fromEntries(read('seeds_test_scores.csv').map((r) => [r.instance_id, r]));
const seedRows = rows.map((r) => byId[r.instance_id]);
console.log('\nTable 4, five seeds per model, AUROC mean (sample SD), range');
for (const prefix of ['deberta_s', 'fusion_s']) {
  const v = Object.keys(seedRows[0]).filter((c) => c.startsWith(prefix)).map((c) => auroc(kernel(column(seedRows, c))));
  const mean = sum(v) / v.length, sd = Math.sqrt(sum(v.map((x) => (x - mean) ** 2)) / (v.length - 1));
  console.log(`  ${prefix.slice(0, -2).padEnd(10)}${mean.toFixed(4)} (${sd.toFixed(4)}), ${Math.min(...v).toFixed(4)} to ${Math.max(...v).toFixed(4)}`);
}

// mulberry32 random numbers
const generator = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const comparators = ['nb', 'lr_all', 'protectai', 'judge_qwen', 'deberta_v3_base_seed13'];
const compare = (reps, seed) => {
  const random = generator(seed), D = comparators.map((m) => K.fusion.map((v, i) => v - K[m][i]));
  const delta = comparators.map(() => new Float64Array(reps)), wa = new Float64Array(A.length), wb = new Float64Array(B.length);
  for (let r = 0; r < reps; r++) {
    wa.fill(0); wb.fill(0);
    for (let i = 0; i < A.length; i++) wa[(random() * A.length) | 0]++;
    for (let j = 0; j < B.length; j++) wb[(random() * B.length) | 0]++;
    let p = 0, n = 0;
    wa.forEach((w, i) => { p += w * na[i]; }); wb.forEach((w, j) => { n += w * nb[j]; });
    D.forEach((M, k) => {
      let total = 0;
      for (let i = 0; i < A.length; i++) {
        if (!wa[i]) continue;
        let line = 0;
        for (let j = 0; j < B.length; j++) line += wb[j] * M[i * B.length + j];
        total += wa[i] * line;
      }
      delta[k][r] = total / (p * n);
    });
  }
  const out = comparators.map((name, k) => {
    const s = Float64Array.from(delta[k]).sort();
    const q = (f) => { const x = f * (reps - 1), l = Math.floor(x); return s[l] + (x - l) * (s[Math.min(l + 1, reps - 1)] - s[l]); };
    const tail = Math.min(s.filter((v) => v <= 0).length, s.filter((v) => v >= 0).length);
    return { name, d: auroc(D[k]), low: q(0.025), high: q(0.975), tail, p: Math.min(1, (2 * (1 + tail)) / (reps + 1)) };
  });
  let running = 0;
  [...out].sort((a, b) => a.p - b.p).forEach((o, i) => { running = Math.max(running, Math.min(1, (out.length - i) * o.p)); o.holm = running; });
  console.log(`\nSection 5.4, FusionNN minus comparator, B = ${reps.toLocaleString('en-US')}, seed ${seed}`);
  for (const o of out) console.log(`  ${o.name.padEnd(26)}${o.d.toFixed(4)} [${o.low.toFixed(4)}, ${o.high.toFixed(4)}]  tail ${String(o.tail).padStart(4)}  p ${o.p.toFixed(5)}  Holm ${o.holm.toFixed(5)}`);
};
const [reps, seed] = process.argv.slice(2).map(Number);
if (reps) compare(reps, seed || 7);
else { compare(2000, 7); compare(100000, 7); }
