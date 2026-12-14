{
/* ============ pure functions (tested in node by test.mjs) ============ */
const GIB = 2 ** 30;
const rng32 = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
const pick = (r, arr) => arr[Math.floor(r() * arr.length)];
const shuffle = (r, arr) => { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); const t = a[i]; a[i] = a[j]; a[j] = t; } return a; };
const softmax = (z, T) => { const s = z.map((v) => v / T); const m = Math.max(...s); const e = s.map((v) => Math.exp(v - m)); const t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
const genCounts = (P, n) => ({ cache: P + n - 1, nocache: n * P + n * (n - 1) / 2 });
const kvPerToken = (L, d, b = 2) => 2 * L * d * b;
const kvTotal = (L, d, b, T, B) => kvPerToken(L, d, b) * T * B;
const kvGQAPerToken = (L, d, H, G, b = 2) => 2 * L * G * (d / H) * b;
const ridgeOf = (peakTF, bwTB) => peakTF / bwTB;
const boundOf = (B, ridge) => (B < ridge ? 'memory' : (B > ridge ? 'compute' : 'ridge'));
const attain = (I, peakTF, bwTB) => Math.min(peakTF, bwTB * I);
const linLayer = (B, d, peakTF, bwTB) => {
  const flops = 2 * B * d * d, wbytes = 2 * d * d;
  const tC = flops / (peakTF * 1e12), tM = wbytes / (bwTB * 1e12), t = Math.max(tC, tM);
  return { flops, wbytes, I: flops / wbytes, tC, tM, t, tps: B / t, bound: boundOf(B, ridgeOf(peakTF, bwTB)) };
};
const specRound = (g, rej) => { const acc = (rej >= 1 && rej <= g) ? rej - 1 : g; return { accepted: acc, produced: acc + 1, bonus: acc === g }; };
const expTokens = (a, g) => (a >= 1 ? g + 1 : (1 - Math.pow(a, g + 1)) / (1 - a));
const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
const fmtG = (x) => (x >= 100 ? (Number.isInteger(x) ? fmtInt(x) : x.toFixed(1)) : String(parseFloat(x.toPrecision(4))));
const si = (x) => { const a = Math.abs(x); if (a >= 1e12) return parseFloat((x / 1e12).toPrecision(3)) + 'T'; if (a >= 1e9) return parseFloat((x / 1e9).toPrecision(3)) + 'G'; if (a >= 1e6) return parseFloat((x / 1e6).toPrecision(3)) + 'M'; if (a >= 1e3) return parseFloat((x / 1e3).toPrecision(3)) + 'k'; return String(parseFloat(x.toPrecision(3))); };
const siT = (s) => { const a = Math.abs(s); if (a >= 1) return parseFloat(s.toPrecision(3)) + ' s'; if (a >= 1e-3) return parseFloat((s * 1e3).toPrecision(3)) + ' ms'; return parseFloat((s * 1e6).toPrecision(3)) + ' µs'; };
const bytesH = (b) => { if (b >= GIB) return fmtG(b / GIB) + ' GiB'; if (b >= 2 ** 20) return fmtG(b / 2 ** 20) + ' MiB'; if (b >= 1024) return fmtG(b / 1024) + ' KiB'; return fmtInt(b) + ' B'; };

/* ---- drill (a): KV cache size ---- */
const genKV = (r) => {
  let p;
  do { p = { L: pick(r, [6, 8, 10, 12, 16, 20, 32, 40]), d: pick(r, [512, 1024, 2048, 4096]), T: pick(r, [256, 512, 1024, 2048, 4096]), B: pick(r, [1, 2, 4, 8, 16]) }; }
  while (p.L === 24 && p.d === 2048 && p.B === 4 && p.T === 2048);
  return p;
};
const solveKV = (p) => {
  const bpt = kvPerToken(p.L, p.d, 2), slots = p.T * p.B, total = bpt * slots, gib = total / GIB;
  return { bpt, slots, total, gib, steps: [
    `Bytes per token = 2 (K and V) × ${p.L} layers × ${fmtInt(p.d)} d_model × 2 bytes (fp16) = ${fmtInt(bpt)} bytes.`,
    `Token slots in the cache = ${fmtInt(p.T)} tokens × ${p.B} ${p.B === 1 ? 'sequence' : 'sequences'} = ${fmtInt(slots)}.`,
    `Total bytes = ${fmtInt(bpt)} × ${fmtInt(slots)} = ${fmtInt(total)} bytes.`,
    `GiB = ${fmtInt(total)} ÷ 2³⁰ (1,073,741,824) = ${fmtG(gib)} GiB.` ] };
};

/* ---- drill (b): GPU spec -> ridge -> bound ---- */
const GRID_B = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
const genRoof = (r) => {
  let peak, bw, ridge;
  do { peak = pick(r, [100, 200, 400, 500, 800]); bw = pick(r, [0.5, 1, 2, 2.5, 4]); ridge = ridgeOf(peak, bw); } while (ridge === 500);
  const lo = GRID_B.filter((b) => b < ridge / 1.2), hi = GRID_B.filter((b) => b > ridge * 1.2);
  const b1 = pick(r, lo), b2 = pick(r, hi);
  const order = r() < 0.5 ? [b1, b2] : [b2, b1];
  return { peak, bw, ridge, Bs: order };
};
const solveRoof = (p) => {
  const ridge = ridgeOf(p.peak, p.bw);
  const bounds = p.Bs.map((b) => boundOf(b, ridge));
  return { ridge, bounds, steps: [
    `Ridge point = peak FLOP/s ÷ bytes/s = ${p.peak} TFLOP/s ÷ ${p.bw} TB/s = ${fmtG(ridge)} FLOPs per byte (the tera units cancel).`,
    `A linear layer on B tokens has arithmetic intensity ≈ B FLOPs/byte, so it is memory-bound when B < ${fmtG(ridge)} and compute-bound when B > ${fmtG(ridge)}.`,
    ...p.Bs.map((b, i) => `B = ${fmtInt(b)}: ${fmtInt(b)} ${b < ridge ? '<' : '>'} ${fmtG(ridge)}, so ${bounds[i]}-bound.`) ] };
};

/* ---- drill (c): speculative decoding round ---- */
const genSpec = (r) => {
  let g, rej;
  do { g = 2 + Math.floor(r() * 7); rej = r() < 0.75 ? 1 + Math.floor(r() * g) : 0; }
  while (g === 4 && rej === 3);
  return { g, rej };
};
const solveSpec = (p) => {
  const s = specRound(p.g, p.rej);
  const steps = [`The draft proposed ${p.g} tokens; the big model checks all of them in one forward pass.`];
  const agree = p.rej === 1 ? 'It disagrees with the very first draft token' : `It agrees with ${p.rej === 2 ? 'draft token 1' : `draft tokens 1 to ${p.rej - 1}`} and first disagrees at token ${p.rej}`;
  if (p.rej >= 1) steps.push(`${agree}. Kept draft tokens: ${p.rej} − 1 = ${s.accepted}.`, `Draft tokens ${p.rej} to ${p.g} are thrown away. At the disagreement the big model's own token is used: +1.`);
  else steps.push(`It agrees with all ${p.g}, so kept draft tokens = ${p.g}. The same pass also gives the big model's token for the position after them (the bonus token): +1.`);
  steps.push(`Tokens produced this round = ${s.accepted} + 1 = ${s.produced}.`);
  return { accepted: s.accepted, produced: s.produced, steps };
};

/* ---- drill (d): what is newly computed at a decode step ---- */
const genStep = (r) => {
  const flavor = Math.floor(r() * 4);
  let q, right, wrongs, why, extra = '';
  if (flavor === 0) {
    q = 'A decoder runs with a KV cache and has already stored t − 1 tokens. In one layer at the next decode step, the three projections x·W_Q, x·W_K and x·W_V are applied to which rows of the hidden states?';
    right = { text: 'One row, the newest token\'s. The stored keys and values of the t − 1 earlier tokens are read as they are.', why: 'Correct. A causal mask means earlier tokens never see the newest one, so their keys and values cannot change. Their queries were used up in their own steps.' };
    wrongs = [
      { text: 'All t rows, because adding a token changes what every earlier token should hold.', why: 'Under a causal mask earlier tokens do not see later ones, so their hidden states, keys and values are unchanged.' },
      { text: 'The t − 1 earlier rows only. The newest token waits for the following step.', why: 'The newest token has no stored k or v yet, so it is exactly the row that must be computed.' },
      { text: 'One row for W_K and W_V, but all t rows for W_Q.', why: 'Only the newest token needs a query: it attends over the stored keys. Old queries are never used again.' },
      { text: 'No rows: all t keys and values were already stored at the previous step.', why: 'The newest token\'s key and value did not exist at the previous step.' },
      { text: 'Two rows: the newest token and the one just before it.', why: 'The previous token was handled at its own step and its k, v are stored.' } ];
  } else if (flavor === 1) {
    q = 'Which of these is read from the cache, not recomputed, at a decode step?';
    right = { text: 'Keys and values of all earlier tokens.', why: 'Correct: under a causal mask they depend only on earlier tokens, so they never change.' };
    wrongs = [
      { text: 'The query of the newest token.', why: 'The newest token\'s query is new, so it must be computed.' },
      { text: 'The key and value of the newest token.', why: 'These are new this step. They are computed once and then appended to the cache.' },
      { text: 'The queries of all earlier tokens.', why: 'Queries are never cached because they are never needed again.' },
      { text: 'The probabilities over the vocabulary for the next token.', why: 'Those depend on the newest token and are computed fresh every step.' } ];
  } else if (flavor === 2) {
    const P = 3 + Math.floor(r() * 8), t = 2 + Math.floor(r() * 7), N = P + t;
    q = `A prompt has ${P} tokens and ${t} reply tokens have been produced, so ${N} tokens exist and the newest is about to be fed in. With a KV cache, how many new key vectors does ONE layer compute at this step?`;
    right = { text: '1', why: `Correct. Only the newest token gets a new key (and value). The other ${N - 1} keys are already in the cache.` };
    wrongs = [
      { text: String(N), why: `${N} is what the no-cache loop computes: a key for every token in the sequence.` },
      { text: String(N - 1), why: `${N - 1} is the number of keys already in the cache, not the number to compute.` },
      { text: String(P), why: `${P} is the prompt length. Prefill computed those keys once, earlier.` } ];
    extra = `Without a cache the same step would compute ${N} keys.`;
  } else {
    q = 'Keys and values are cached, but queries are not. Why is that safe?';
    right = { text: 'An old token\'s query was only used to compute that token\'s own output, which is already done. Later steps need old keys and values, not old queries.', why: 'Correct: each step needs one new query (from the newest token) attending over all keys and values.' };
    wrongs = [
      { text: 'Queries are always identical for every token, so one copy is enough.', why: 'Queries differ by token. They are just not needed after their own step.' },
      { text: 'Queries take more memory than keys and values, so they are dropped.', why: 'A query is the same size as a key. The reason is that old queries are never read again.' },
      { text: 'Queries of old tokens would change when new tokens arrive, so caching them would be wrong.', why: 'Under a causal mask nothing about an old token changes when new tokens arrive. That is also why K and V can be cached.' } ];
  }
  const chosen = shuffle(r, wrongs).slice(0, 3);
  const options = shuffle(r, [Object.assign({ correct: true }, right), ...chosen.map((w) => Object.assign({ correct: false }, w))]);
  return { q, options, answer: options.findIndex((o) => o.correct), extra };
};

/* ---- hero + generation demo data (teaching numbers) ---- */
const HERO_P = ['Is', 'bus', '12', 'running', 'late', '?'];
const HERO_R = ['Bus', '12', 'is', '8', 'min', 'late', '.'];
const GEN_STEPS = [
  { c: ['Bus', 'Route', 'Line'], z: [2.2, 1.2, 0.4] }, { c: ['12', 'M12', '#12'], z: [3.0, 1.0, 0.6] },
  { c: ['is', 'runs', 'seems'], z: [2.4, 1.4, 0.9] }, { c: ['8', '7', '10'], z: [2.0, 1.6, 0.8] },
  { c: ['min', 'minutes', 'mins'], z: [2.3, 1.9, 0.2] }, { c: ['late', 'behind', 'delayed'], z: [2.5, 1.1, 1.0] },
  { c: ['.', '!', '…'], z: [3.2, 0.8, 0.1] } ];

const api = { rng32, softmax, genCounts, kvPerToken, kvTotal, kvGQAPerToken, ridgeOf, boundOf, attain, linLayer, specRound, expTokens, genKV, solveKV, genRoof, solveRoof, genSpec, solveSpec, genStep, fmtG, fmtInt };
if (typeof module !== 'undefined' && module.exports) module.exports = api;

if (typeof document !== 'undefined') {
  /* ============ DOM helpers ============ */
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, parent, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e; };
  const chip = (txt, cls) => `<span class="chip${cls ? ' ' + cls : ''}">${txt}</span>`;
  const log10 = Math.log10;
  const redraws = [];
  const roCharts = new ResizeObserver(() => { requestAnimationFrame(() => redraws.forEach((f) => f())); });
  const reg = (svg, fn) => { redraws.push(fn); roCharts.observe(svg); fn(); };

  /* generic chart: lin or log axes, lines, vertical rules, dots */
  const plot = (svg, o) => {
    const W = Math.max(280, svg.clientWidth || 600), H = o.h, l = 56, r = 12, t = 14, b = 40;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('height', H); svg.textContent = '';
    const fx = (x) => (o.xlog ? (log10(x) - log10(o.x0)) / (log10(o.x1) - log10(o.x0)) : (x - o.x0) / (o.x1 - o.x0));
    const fy = (y) => (o.ylog ? (log10(y) - log10(o.y0)) / (log10(o.y1) - log10(o.y0)) : (y - o.y0) / (o.y1 - o.y0));
    const X = (x) => l + fx(x) * (W - l - r), Y = (y) => H - b - fy(y) * (H - b - t);
    o.yt.forEach((v) => { el('line', { x1: l, x2: W - r, y1: Y(v), y2: Y(v), style: 'stroke:var(--rule)' }, svg); el('text', { x: l - 6, y: Y(v) + 4, 'text-anchor': 'end' }, svg, (o.yf || si)(v)); });
    o.xt.forEach((v) => { el('line', { x1: X(v), x2: X(v), y1: t, y2: H - b, style: 'stroke:var(--rule)' }, svg); el('text', { x: X(v), y: H - b + 16, 'text-anchor': 'middle' }, svg, (o.xf || si)(v)); });
    el('line', { x1: l, x2: l, y1: t, y2: H - b, style: 'stroke:var(--mute)' }, svg); el('line', { x1: l, x2: W - r, y1: H - b, y2: H - b, style: 'stroke:var(--mute)' }, svg);
    el('text', { x: (l + W - r) / 2, y: H - 6, 'text-anchor': 'middle' }, svg, o.xlabel);
    const yl = el('text', { x: 0, y: 0, 'text-anchor': 'middle', transform: `translate(12 ${(t + H - b) / 2}) rotate(-90)` }, svg, o.ylabel); yl.setAttribute('class', 'ylab');
    (o.vlines || []).forEach((v) => { el('line', { x1: X(v.x), x2: X(v.x), y1: t, y2: H - b, style: `stroke:var(${v.color});stroke-dasharray:5 4;stroke-width:1.5` }, svg); if (v.label) el('text', { x: X(v.x) + 4, y: t + 12, style: `fill:var(${v.color})` }, svg, v.label); });
    (o.series || []).forEach((s) => { el('polyline', { points: s.pts.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(' '), fill: 'none', style: `stroke:var(${s.color});stroke-width:${s.w || 3};${s.dash ? 'stroke-dasharray:6 4;' : ''}stroke-linejoin:round` }, svg); });
    (o.dots || []).forEach((d) => { el('circle', { cx: X(d.x), cy: Y(d.y), r: 7, style: `fill:var(${d.color});stroke:var(--bg);stroke-width:2` }, svg); });
  };
  const logSamples = (a, b, n) => { const out = []; for (let i = 0; i <= n; i++) out.push(Math.pow(10, log10(a) + (log10(b) - log10(a)) * i / n)); return out; };

  /* ============ HERO ============ */
  let hn = 0;
  const heroDraw = () => {
    const P = HERO_P.length;
    $('hPrompt').innerHTML = HERO_P.map((w) => chip(w, 'pr')).join('');
    $('hReply').innerHTML = hn ? HERO_R.slice(0, hn).map((w, i) => chip(w, i === hn - 1 ? 'new' : '')).join('') : '<span class="note">nothing yet</span>';
    const cols = hn ? HERO_P.concat(HERO_R.slice(0, hn - 1)) : [];
    $('hCache').innerHTML = cols.length ? cols.map((w, i) => chip(w, hn === 1 ? 'new' : (i === cols.length - 1 ? 'new' : ''))).join('') : '<span class="note">empty</span>';
    const c = hn ? genCounts(P, hn) : { cache: 0, nocache: 0 }, mx = genCounts(P, HERO_R.length).nocache;
    $('hbW').style.width = (c.cache / mx * 100) + '%'; $('hbWo').textContent = c.cache;
    $('hbN').style.width = (c.nocache / mx * 100) + '%'; $('hbNo').textContent = c.nocache;
    $('hCount').textContent = hn ? `${HERO_P.length + Math.max(0, hn - 1)} tokens in the cache` : '0 tokens in the cache';
    let msg;
    if (hn === 0) msg = 'Press Step. The first step reads the whole prompt at once.';
    else if (hn === 1) msg = `Prefill: all ${P} prompt tokens go through the model in one pass. Their K and V are stored. The model predicts "${HERO_R[0]}".`;
    else if (hn < HERO_R.length) msg = `Decode: only "${HERO_R[hn - 2]}" goes in. Its k and v are appended (one new cache entry). The model predicts "${HERO_R[hn - 1]}".`;
    else msg = `Decode: only "${HERO_R[hn - 2]}" goes in, and the model predicts "." (end of reply). Done.`;
    $('hStatus').textContent = msg;
    document.querySelectorAll('#hLoop li').forEach((li, i) => li.classList.toggle('act', hn > 0 && (hn === 1 ? i === 0 : i === 1)));
    $('hStep').disabled = hn >= HERO_R.length;
  };
  let heroTimer = null;
  const heroStop = () => { if (heroTimer) { clearInterval(heroTimer); heroTimer = null; } $('hRun').textContent = 'Run'; };
  $('hStep').addEventListener('click', () => { heroStop(); if (hn < HERO_R.length) hn++; heroDraw(); });
  $('hReset').addEventListener('click', () => { heroStop(); hn = 0; heroDraw(); });
  $('hRun').addEventListener('click', () => {
    if (heroTimer) { heroStop(); return; }
    if (hn >= HERO_R.length) hn = 0;
    $('hRun').textContent = 'Pause';
    heroTimer = setInterval(() => { if (hn < HERO_R.length) { hn++; heroDraw(); } else heroStop(); }, 900);
    if (hn === 0) { hn = 1; heroDraw(); }
  });
  heroDraw();

  /* ============ GEN: sampling demo ============ */
  let gi = 0, gmode = 'greedy', gout = [], gpick = -1;
  const genDraw = () => {
    const T = +$('gT').value; $('gTO').textContent = T.toFixed(1);
    const stp = GEN_STEPS[Math.min(gi, GEN_STEPS.length - 1)], pr = softmax(stp.z, T);
    const done = gi >= GEN_STEPS.length;
    $('gBars').innerHTML = done ? '<p class="note">Reply finished. Restart to write it again.</p>' : stp.c.map((w, i) => `<div class="bar"><span>${w}</span><i class="${i === gpick ? 'c' : ''}" style="width:${pr[i] * 100}%"></i><em>${(pr[i] * 100).toFixed(0)}%</em></div>`).join('');
    $('gOut').innerHTML = gout.length ? gout.map((w) => chip(w, '')).join('') : '<span class="note">empty</span>';
    $('gNext').disabled = done;
    $('gGreedy').classList.toggle('on', gmode === 'greedy'); $('gSample').classList.toggle('on', gmode === 'sample');
  };
  const genNext = () => {
    if (gi >= GEN_STEPS.length) return;
    const stp = GEN_STEPS[gi], pr = softmax(stp.z, +$('gT').value);
    let k = 0;
    if (gmode === 'greedy') k = pr.indexOf(Math.max(...pr));
    else { let u = Math.random(), s = 0; k = pr.length - 1; for (let i = 0; i < pr.length; i++) { s += pr[i]; if (u < s) { k = i; break; } } }
    gpick = k; gout.push(stp.c[k]); gi++; genDraw(); gpick = -1;
  };
  $('gNext').addEventListener('click', genNext);
  $('gRestart').addEventListener('click', () => { gi = 0; gout = []; gpick = -1; genDraw(); });
  $('gGreedy').addEventListener('click', () => { gmode = 'greedy'; genDraw(); });
  $('gSample').addEventListener('click', () => { gmode = 'sample'; genDraw(); });
  $('gT').addEventListener('input', genDraw);
  genDraw();

  /* ============ PHASES sliders ============ */
  const phDraw = () => {
    const P = +$('phP').value, n = +$('phN').value;
    $('phPO').textContent = P; $('phNO').textContent = n;
    $('phA').style.width = '100%'; $('phAo').textContent = P + ' tokens';
    $('phB').style.width = (100 / P) + '%'; $('phBo').textContent = '1 token';
    $('phPasses').textContent = n; $('phAvg').textContent = ((P + n - 1) / n).toFixed(2);
    $('phEq').textContent = `passes = 1 (prefill) + (${n} − 1) decode = ${n};  tokens handled = ${P} + ${n - 1} = ${P + n - 1};  average per pass = ${P + n - 1} ÷ ${n} = ${((P + n - 1) / n).toFixed(2)}`;
  };
  $('phP').addEventListener('input', phDraw); $('phN').addEventListener('input', phDraw); phDraw();

  /* ============ CACHE stepper ============ */
  const CP = 4, CTOK = ['Is', 'bus', '12', 'late', 'It', 'is', '8', 'min', 'late', '.', '…', '…'], CSC = [0.9, 0.2, 1.6, 0.4, 0.8, 1.2, 0.3, 1.5, 0.6, 1.0, 0.5, 0.7];
  const cacheDraw = () => {
    const t = +$('cT').value; $('cTO').textContent = t;
    const svg = $('cSvg'), W = Math.max(280, svg.clientWidth || 600), H = 250, N = CP + t, l = 40;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('height', H); svg.textContent = '';
    const cw = Math.min(56, (W - l - 8) / N), pr = softmax(CSC.slice(0, N), 1);
    el('text', { x: l, y: 14, class: 'lab' }, svg, 'attention weights of the new query');
    for (let i = 0; i < N; i++) {
      const x = l + i * cw, hh = pr[i] * 90, isNew = i === N - 1;
      el('rect', { x: x + 4, y: 100 - hh, width: Math.max(2, cw - 8), height: hh, rx: 3, style: `fill:var(${isNew ? '--coral' : '--teal'});opacity:.75` }, svg);
      el('text', { x: x + cw / 2, y: 114, 'text-anchor': 'middle' }, svg, (pr[i] * 100).toFixed(0) + '%');
      el('rect', { x: x + 2, y: 124, width: cw - 4, height: 32, rx: 5, style: isNew ? 'fill:var(--coralbg);stroke:var(--coral);stroke-width:2' : 'fill:var(--tealbg);stroke:var(--teal)' }, svg);
      el('rect', { x: x + 2, y: 160, width: cw - 4, height: 32, rx: 5, style: isNew ? 'fill:var(--coralbg);stroke:var(--coral);stroke-width:2' : 'fill:var(--tealbg);stroke:var(--teal)' }, svg);
      el('text', { x: x + cw / 2, y: 145, 'text-anchor': 'middle', class: 'lab' }, svg, 'k' + (i + 1));
      el('text', { x: x + cw / 2, y: 181, 'text-anchor': 'middle', class: 'lab' }, svg, 'v' + (i + 1));
      el('text', { x: x + cw / 2, y: 210, 'text-anchor': 'middle' }, svg, CTOK[i]);
    }
    el('text', { x: 6, y: 145, class: 'lab' }, svg, 'K'); el('text', { x: 6, y: 181, class: 'lab' }, svg, 'V');
    el('text', { x: l, y: 232 }, svg, `teal = read from the cache (${N - 1} entries)   coral = computed now (1 entry)`);
    const c = genCounts(CP, t + 1), mx = genCounts(CP, 9).nocache;
    $('cbW').style.width = (c.cache / mx * 100) + '%'; $('cbWo').textContent = c.cache;
    $('cbN').style.width = (c.nocache / mx * 100) + '%'; $('cbNo').textContent = c.nocache;
    $('cNow').innerHTML = `Step ${t}: the newest token is number ${N} ("${CTOK[N - 1]}"). With a cache this layer computes <b>q, k, v for 1 token</b> and reads ${N - 1} stored k and v. Without a cache it would compute q, k, v for <b>${N} tokens</b>.`;
  };
  $('cT').addEventListener('input', cacheDraw); reg($('cSvg'), cacheDraw);
  const scaleDraw = () => {
    const P = Math.max(1, +$('sP').value || 1), n = Math.max(1, +$('sN').value || 1), c = genCounts(P, n);
    $('sOut').textContent = `with cache: ${P} + (${n} − 1) = ${fmtInt(c.cache)}    without: ${n}×${P} + ${n}×(${n} − 1)÷2 = ${fmtInt(c.nocache)}    ratio ≈ ${(c.nocache / c.cache).toFixed(1)}×`;
  };
  $('sP').addEventListener('input', scaleDraw); $('sN').addEventListener('input', scaleDraw); scaleDraw();

  /* ============ SIZE calculator ============ */
  let szBytes = 2;
  const sz = { L: 32, d: 4096, T: 4096, B: 2 };
  const readSz = () => { sz.L = Math.max(1, +$('kL').value || 1); sz.d = Math.max(1, +$('kD').value || 1); sz.T = Math.max(1, +$('kT').value || 1); sz.B = Math.max(1, +$('kB').value || 1); };
  const sizeDraw = () => {
    readSz();
    const bpt = kvPerToken(sz.L, sz.d, szBytes), seq = bpt * sz.T, tot = seq * sz.B, wParams = 12 * sz.L * sz.d * sz.d, wBytes = wParams * szBytes;
    $('kCalc').textContent = `bytes per token = 2 × ${sz.L} × ${fmtInt(sz.d)} × ${szBytes} = ${fmtInt(bpt)}\nper sequence    = ${fmtInt(bpt)} × ${fmtInt(sz.T)} = ${fmtInt(seq)} bytes\ntotal           = ${fmtInt(seq)} × ${sz.B} = ${fmtInt(tot)} bytes\nGiB             = ${fmtInt(tot)} ÷ 2^30 = ${fmtG(tot / GIB)} GiB`;
    $('kBpt').textContent = fmtInt(bpt); $('kTot').textContent = fmtG(tot / GIB) + ' GiB'; $('kW').textContent = fmtG(wBytes / GIB) + ' GiB';
    $('kCross').textContent = fmtInt(6 * sz.d / sz.B) + ' tokens per sequence (6 × ' + fmtInt(sz.d) + ' ÷ ' + sz.B + ')';
    document.querySelectorAll('[data-bytes]').forEach((b) => b.classList.toggle('on', +b.dataset.bytes === szBytes));
    shareDraw(); sizeChart();
  };
  const sizeChart = () => {
    const svg = $('kSvg'); const bpt = kvPerToken(sz.L, sz.d, szBytes), wG = 12 * sz.L * sz.d * sz.d * szBytes / GIB;
    const cross = wG * GIB / (bpt * sz.B); let xmax = Math.max(sz.T * 1.3, cross * 1.6, 1024);
    const mag = Math.pow(10, Math.floor(log10(xmax))); xmax = Math.ceil(xmax / mag) * mag;
    const ymax0 = Math.max(wG * 1.5, bpt * xmax * sz.B / GIB * 0.6, 1); let ymax = Math.ceil(ymax0 / Math.pow(10, Math.floor(log10(ymax0)))) * Math.pow(10, Math.floor(log10(ymax0)));
    const nt = 4, xt = [], yt = []; for (let i = 0; i <= nt; i++) { xt.push(xmax * i / nt); yt.push(ymax * i / nt); }
    const xEnd = Math.min(xmax, ymax * 1.05 * GIB / (bpt * sz.B));
    plot(svg, { h: 250, x0: 0, x1: xmax, y0: 0, y1: ymax, xt, yt, xf: (v) => si(v), yf: (v) => fmtG(v), xlabel: `tokens per sequence (batch ${sz.B})`, ylabel: 'GiB',
      series: [{ pts: [[0, wG], [xmax, wG]], color: '--teal' }, { pts: [[0, 0], [xEnd, bpt * xEnd * sz.B / GIB]], color: '--coral' }],
      vlines: [{ x: Math.min(sz.T, xmax), color: '--mute', label: 'your T' }], dots: [] });
  };
  ['kL', 'kD', 'kT', 'kB'].forEach((id) => $(id).addEventListener('input', sizeDraw));
  document.querySelectorAll('[data-bytes]').forEach((b) => b.addEventListener('click', () => { szBytes = +b.dataset.bytes; sizeDraw(); }));

  /* ============ SHARE (MHA / GQA / MQA) ============ */
  let shG = 8; const SH_H = 8;
  const shareDraw = () => {
    const svg = $('shSvg'), W = Math.max(280, svg.clientWidth || 600), H = 230; svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('height', H); svg.textContent = '';
    const m = 10, sp = (W - 2 * m) / SH_H, hx = (i) => m + sp * (i + 0.5), per = SH_H / shG;
    el('text', { x: m, y: 14, class: 'lab' }, svg, `${SH_H} query heads`);
    for (let g = 0; g < shG; g++) {
      const cx = m + sp * per * (g + 0.5), col = g % 2 ? '--coral' : '--teal', bw = Math.min(sp * per - 6, 90);
      for (let j = 0; j < per; j++) { const i = g * per + j; el('line', { x1: hx(i), y1: 52, x2: cx, y2: 150, style: `stroke:var(${col});stroke-width:1.8;opacity:.8` }, svg); }
      el('rect', { x: cx - bw / 2, y: 150, width: bw, height: 38, rx: 6, style: `fill:var(${col === '--teal' ? '--tealbg' : '--coralbg'});stroke:var(${col});stroke-width:2` }, svg);
      el('text', { x: cx, y: 174, 'text-anchor': 'middle', class: 'lab' }, svg, bw > 40 ? 'K, V' : 'KV');
    }
    for (let i = 0; i < SH_H; i++) { const g = Math.floor(i / per), col = g % 2 ? '--coral' : '--teal'; el('circle', { cx: hx(i), cy: 40, r: Math.min(14, sp / 2 - 2), style: `fill:var(--bg);stroke:var(${col});stroke-width:2.5` }, svg); el('text', { x: hx(i), y: 45, 'text-anchor': 'middle', class: 'lab' }, svg, 'q' + (i + 1)); }
    el('text', { x: m, y: 212 }, svg, `${shG} K,V pair${shG > 1 ? 's' : ''} are stored: this is what the cache holds`);
    const bpt = kvPerToken(sz.L, sz.d, szBytes) * shG / SH_H;
    $('shName').textContent = shG === SH_H ? 'Multi-head (MHA)' : (shG === 1 ? 'Multi-query (MQA)' : 'Grouped-query (GQA)');
    $('shRatio').textContent = shG + '/' + SH_H + ' = ' + parseFloat((shG / SH_H).toFixed(3)) + '×';
    $('shBpt').textContent = bytesH(bpt);
    document.querySelectorAll('[data-g]').forEach((b) => b.classList.toggle('on', +b.dataset.g === shG));
  };
  document.querySelectorAll('[data-g]').forEach((b) => b.addEventListener('click', () => { shG = +b.dataset.g; shareDraw(); }));

  /* ============ GPU: shared spec, roofline, batching ============ */
  const gpu = { peak: 300, bw: 1.5 };
  const PRESETS = { A: [300, 1.5], B: [600, 2.5], C: [90, 0.3] };
  let rI = 50;
  const roofDraw = () => {
    const svg = $('rSvg'), I = rI, ridge = ridgeOf(gpu.peak, gpu.bw), att = attain(I, gpu.peak, gpu.bw);
    const ytop = Math.pow(10, Math.ceil(log10(gpu.peak * 1.2))), ybot = Math.pow(10, Math.floor(log10(Math.min(gpu.bw, gpu.peak) * 0.9)));
    const yt = []; for (let v = ybot; v <= ytop * 1.01; v *= 10) yt.push(v);
    const atR = Math.abs(I - ridge) / ridge < 0.005, mem = I < ridge && !atR;
    plot(svg, { h: 300, xlog: true, ylog: true, x0: 1, x1: 10000, y0: ybot, y1: ytop, xt: [1, 10, 100, 1000, 10000], yt, xlabel: 'arithmetic intensity (FLOPs per byte)', ylabel: 'TFLOP/s you get',
      series: [...(ridge > 1 ? [{ pts: ridge > 10000 ? [[1, gpu.bw], [10000, gpu.bw * 10000]] : [[1, gpu.bw], [ridge, gpu.peak]], color: '--coral' }] : []), ...(ridge < 10000 ? [{ pts: [[Math.max(1, ridge), gpu.peak], [10000, gpu.peak]], color: '--teal' }] : [])],
      vlines: ridge >= 1 && ridge <= 10000 ? [{ x: ridge, color: '--mute', label: 'ridge ' + fmtG(ridge) }] : [], dots: [{ x: I, y: att, color: mem ? '--coral' : '--teal' }] });
    $('rI').textContent = fmtG(I); $('rIO').textContent = fmtG(I);
    $('rAtt').textContent = fmtG(att) + ' TFLOP/s'; $('rUtil').textContent = (att / gpu.peak * 100).toFixed(0) + '%';
    $('rRidge').textContent = fmtG(ridge);
    const lim = $('rLim'); lim.textContent = atR ? 'both roofs' : (mem ? 'memory-bound' : 'compute-bound'); lim.className = mem ? 'c' : 't';
    $('rEq').textContent = atR ? `At the ridge: ${fmtG(gpu.bw)} TB/s × ${fmtG(ridge)} FLOPs/byte = ${fmtG(gpu.peak)} TFLOP/s, exactly the ${fmtG(gpu.peak)} TFLOP/s peak. Both limits are reached together.` : mem ? `${fmtG(gpu.bw)} TB/s × ${fmtG(I)} FLOPs/byte = ${fmtG(gpu.bw * I)} TFLOP/s  (below the ${gpu.peak} TFLOP/s peak, so bandwidth sets the speed)` : `${fmtG(gpu.bw)} TB/s × ${fmtG(I)} = ${fmtG(gpu.bw * I)} TFLOP/s would exceed the ${gpu.peak} TFLOP/s peak, so the peak sets the speed`;
  };
  let bB = 1, bD = 4096;
  const batchDraw = () => {
    const ridge = ridgeOf(gpu.peak, gpu.bw), L = linLayer(bB, bD, gpu.peak, gpu.bw);
    $('bBO').textContent = fmtInt(bB);
    $('bEq').textContent = `FLOPs = 2 × ${fmtInt(bB)} × ${fmtInt(bD)}² = ${si(L.flops)}\nweight bytes = 2 × ${fmtInt(bD)}² = ${si(L.wbytes)}  (${bytesH(L.wbytes)}, read once)\nintensity = ${si(L.flops)} ÷ ${si(L.wbytes)} = ${fmtG(L.I)} FLOPs/byte\nridge = ${gpu.peak} ÷ ${gpu.bw} = ${fmtG(ridge)}   → ${L.bound === 'ridge' ? 'exactly at the ridge' : L.bound + '-bound'}\ncounting activations too: intensity ≈ B ÷ (1 + 2B/d) = ${fmtG(bB / (1 + 2 * bB / bD))}`;
    $('bTm').textContent = siT(L.tM); $('bTc').textContent = siT(L.tC); $('bT').textContent = siT(L.t); $('bTps').textContent = si(L.tps);
    const bd = $('bBound'); bd.textContent = L.bound === 'ridge' ? 'at ridge' : L.bound + '-bound'; bd.className = L.bound === 'memory' ? 'c' : 't';
    const xs = logSamples(1, 4096, 60), common = { xlog: true, x0: 1, x1: 4096, xt: [1, 10, 100, 1000], xlabel: 'tokens per weight read (B)', vlines: [{ x: ridge, color: '--mute', label: 'ridge' }] };
    const maxTps = linLayer(4096, bD, gpu.peak, gpu.bw).tps, maxT = linLayer(4096, bD, gpu.peak, gpu.bw).t;
    plot($('bSvg1'), Object.assign({ h: 190, y0: 0, y1: maxTps * 1.1, yt: [0, maxTps / 2, maxTps], ylabel: 'tokens/s (all users)', series: [{ pts: xs.map((x) => [x, linLayer(x, bD, gpu.peak, gpu.bw).tps]), color: '--teal' }], dots: [{ x: bB, y: L.tps, color: '--teal' }] }, common));
    plot($('bSvg2'), Object.assign({ h: 190, y0: 0, y1: maxT * 1.1, yt: [0, maxT / 2, maxT], yf: siT, ylabel: 'time per step', series: [{ pts: xs.map((x) => [x, linLayer(x, bD, gpu.peak, gpu.bw).t]), color: '--coral' }], dots: [{ x: bB, y: L.t, color: '--coral' }] }, common));
  };
  const syncGpu = () => {
    $('gPeak').value = gpu.peak; $('gBw').value = gpu.bw; $('bPeak').value = gpu.peak; $('bBw').value = gpu.bw;
    document.querySelectorAll('[data-gpu]').forEach((b) => { const p = PRESETS[b.dataset.gpu]; b.classList.toggle('on', p[0] === gpu.peak && p[1] === gpu.bw); });
    roofDraw(); batchDraw();
  };
  document.querySelectorAll('[data-gpu]').forEach((b) => b.addEventListener('click', () => { const p = PRESETS[b.dataset.gpu]; gpu.peak = p[0]; gpu.bw = p[1]; syncGpu(); }));
  [['gPeak', 'gBw'], ['bPeak', 'bBw']].forEach((ids) => ids.forEach((id) => $(id).addEventListener('input', () => {
    const pk = +$(ids[0]).value, bw = +$(ids[1]).value;
    if (pk > 0 && bw > 0) { gpu.peak = pk; gpu.bw = bw; if (ids[0] === 'gPeak') { $('bPeak').value = pk; $('bBw').value = bw; } else { $('gPeak').value = pk; $('gBw').value = bw; }
      document.querySelectorAll('[data-gpu]').forEach((b) => { const p = PRESETS[b.dataset.gpu]; b.classList.toggle('on', p[0] === pk && p[1] === bw); }); roofDraw(); batchDraw(); }
  })));
  $('rIn').addEventListener('input', () => { rI = Math.pow(10, +$('rIn').value); roofDraw(); });
  $('bIn').addEventListener('input', () => { bB = Math.max(1, Math.round(Math.pow(10, +$('bIn').value))); batchDraw(); });
  $('bD').addEventListener('input', () => { bD = Math.max(16, +$('bD').value || 16); batchDraw(); });
  document.querySelectorAll('[data-b]').forEach((b) => b.addEventListener('click', () => { bB = +b.dataset.b; $('bIn').value = log10(bB); batchDraw(); }));
  document.querySelectorAll('[data-i]').forEach((b) => b.addEventListener('click', () => { rI = +b.dataset.i; $('rIn').value = log10(rI); roofDraw(); }));
  reg($('rSvg'), roofDraw); reg($('bSvg1'), batchDraw); reg($('kSvg'), sizeChart); reg($('shSvg'), shareDraw);
  syncGpu(); sizeDraw();

  /* ============ SPECULATIVE decoding ============ */
  const DRAFT_W = ['Bus', '12', 'is', '6', 'min', 'late', '.', 'Next'];
  let spNone = false;
  const spDraw = () => {
    const g = +$('spG').value; $('spGO').textContent = g;
    const rs = $('spR'); rs.max = g + 1; if (spNone || +rs.value > g + 1) rs.value = g + 1;
    const rej = +rs.value > g ? 0 : +rs.value; $('spRO').textContent = rej ? 'token ' + rej : 'none';
    const s = specRound(g, rej); let h = '';
    for (let i = 1; i <= g; i++) { let cls = 'k'; if (rej && i === rej) cls = 'rej'; else if (rej && i > rej) cls = 'skip'; h += chip(`d${i} ${DRAFT_W[i - 1]}`, cls); }
    h += chip(s.bonus ? 'big: bonus' : `big: replaces d${rej}`, 'new');
    $('spChips').innerHTML = h;
    const kept = []; for (let i = 1; i <= s.accepted; i++) kept.push('d' + i); kept.push(s.bonus ? 'bonus' : 'big');
    $('spKept').textContent = kept.join(', ');
    $('spAcc').textContent = s.accepted; $('spProd').textContent = s.produced; $('spPass').textContent = '1 big + ' + g + ' draft';
    $('spEq').textContent = rej ? `first disagreement at token ${rej} → accepted = ${rej} − 1 = ${s.accepted};  produced = ${s.accepted} + 1 = ${s.produced}` : `no disagreement → accepted = ${g};  produced = ${g} + 1 = ${s.produced} (the +1 is the bonus token)`;
    const a = +$('spA').value, c = +$('spC').value; $('spAO').textContent = a.toFixed(2); $('spCO').textContent = c.toFixed(2);
    const E = expTokens(a, g); $('spE').textContent = E.toFixed(2); $('spSpeed').textContent = (E / (g * c + 1)).toFixed(2) + '×';
    $('spEq2').textContent = `E = (1 − ${a.toFixed(2)}^${g + 1}) ÷ (1 − ${a.toFixed(2)}) = ${E.toFixed(2)} tokens per big pass;  time per round = ${g}×${c.toFixed(2)} + 1 = ${(g * c + 1).toFixed(2)} big-steps`;
  };
  $('spR').addEventListener('input', () => { spNone = +$('spR').value > +$('spG').value; });
  ['spG', 'spR', 'spA', 'spC'].forEach((id) => $(id).addEventListener('input', spDraw)); spDraw();

  /* ============ code copy ============ */
  document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
    const t = $(b.dataset.copy).textContent;
    try { await navigator.clipboard.writeText(t); b.textContent = 'Copied'; } catch (e) { b.textContent = 'Select and copy'; }
    setTimeout(() => { b.textContent = 'Copy'; }, 1500);
  }));

  /* ============ DRILLS ============ */
  const num = (s) => parseFloat(String(s).replace(/[, ]/g, '').replace(/gib|bytes?|b$/i, ''));
  const near = (a, b, tol = 0.02) => isFinite(a) && Math.abs(a - b) <= Math.max(1e-9, Math.abs(b) * tol);
  const inp = (id, label, ph) => `<label class="dl">${label}<input type="text" inputmode="decimal" id="${id}" placeholder="${ph || ''}" autocomplete="off"></label>`;
  const shell = (root, mk, qHtml, grade) => {
    const id = root.id; let p = mk(rng32((Date.now() ^ Math.floor(Math.random() * 1e9)) >>> 0));
    const draw = () => { root.innerHTML = `<div class="q">${qHtml(p, id)}</div><div class="row"><button id="${id}New">New problem</button><button id="${id}Chk">Check</button></div><div class="fb" id="${id}Fb" aria-live="polite"></div>`;
      $(id + 'New').addEventListener('click', () => { p = mk(rng32((Date.now() ^ Math.floor(Math.random() * 1e9)) >>> 0)); draw(); });
      $(id + 'Chk').addEventListener('click', () => { const res = grade(p, id); $(id + 'Fb').innerHTML = `<p class="${res.ok ? 'good' : 'bad'}">${res.head}</p><ol class="sol">${res.steps.map((s) => `<li>${s}</li>`).join('')}</ol>${res.extra || ''}`; }); };
    draw();
  };
  shell($('dA'), genKV,
    (p, id) => `<p>A model has <b>${p.L}</b> layers and d_model = <b>${fmtInt(p.d)}</b>. It caches K and V in fp16 with no sharing between heads. The batch holds <b>${p.B}</b> sequence${p.B > 1 ? 's' : ''} of <b>${fmtInt(p.T)}</b> tokens each.</p><div class="row">${inp(id + 'a', 'KV bytes per token', 'bytes')}${inp(id + 'b', 'Total cache, GiB', 'GiB')}</div>`,
    (p, id) => { const s = solveKV(p), a = num($(id + 'a').value), b = num($(id + 'b').value), ok1 = a === s.bpt, ok2 = near(b, s.gib, 0.01);
      return { ok: ok1 && ok2, head: `${ok1 ? 'Bytes per token correct' : 'Bytes per token: not yet'}; ${ok2 ? 'GiB correct' : 'GiB: not yet'}. Answers: ${fmtInt(s.bpt)} bytes and ${fmtG(s.gib)} GiB.`, steps: s.steps }; });
  shell($('dB'), genRoof,
    (p, id) => `<p>A GPU delivers <b>${p.peak} TFLOP/s</b> and <b>${p.bw} TB/s</b>. A d × d fp16 linear layer runs on B tokens. Type <code>memory</code> or <code>compute</code> for each B.</p><div class="row">${inp(id + 'r', 'Ridge point (FLOPs/byte)', 'number')}${inp(id + 'x', 'B = ' + fmtInt(p.Bs[0]), 'memory / compute')}${inp(id + 'y', 'B = ' + fmtInt(p.Bs[1]), 'memory / compute')}</div>`,
    (p, id) => { const s = solveRoof(p), r = num($(id + 'r').value), w = (v) => (/^m/i.test(v.trim()) ? 'memory' : (/^c/i.test(v.trim()) ? 'compute' : '')), a = w($(id + 'x').value), b = w($(id + 'y').value);
      const ok = near(r, s.ridge, 0.01) && a === s.bounds[0] && b === s.bounds[1];
      return { ok, head: `${ok ? 'All correct.' : 'Not quite.'} Ridge ${fmtG(s.ridge)}; B = ${fmtInt(p.Bs[0])} is ${s.bounds[0]}-bound; B = ${fmtInt(p.Bs[1])} is ${s.bounds[1]}-bound.`, steps: s.steps }; });
  shell($('dC'), genSpec,
    (p, id) => `<p>The draft model proposes <b>${p.g}</b> tokens. ${p.rej ? (p.rej === 1 ? 'The big model disagrees with the <b>very first</b> draft token.' : `The big model agrees with ${p.rej === 2 ? 'draft token 1' : `draft tokens 1 to ${p.rej - 1}`} and first disagrees at token <b>${p.rej}</b>.`) : `The big model agrees with <b>all ${p.g}</b>.`} Standard speculative decoding.</p><div class="row">${inp(id + 'a', 'Draft tokens kept', 'number')}${inp(id + 'b', 'Tokens produced this round', 'number')}</div>`,
    (p, id) => { const s = solveSpec(p), a = num($(id + 'a').value), b = num($(id + 'b').value), ok = a === s.accepted && b === s.produced;
      return { ok, head: `${ok ? 'Correct.' : 'Not quite.'} Kept ${s.accepted}, produced ${s.produced}.`, steps: s.steps }; });
  shell($('dD'), genStep,
    (p, id) => `<p>${p.q}</p>${p.options.map((o, i) => `<label class="opt"><input type="radio" name="${id}o" value="${i}"><span>${o.text}</span></label>`).join('')}`,
    (p, id) => { const c = document.querySelector(`input[name="${id}o"]:checked`), k = c ? +c.value : -1;
      return { ok: k === p.answer, head: k < 0 ? 'Pick an option first. The answer is below.' : (k === p.answer ? 'Correct.' : 'Not quite.'), steps: p.options.map((o, i) => `<b>${o.correct ? 'Right' : 'Wrong'}:</b> ${o.text} ${o.why}`), extra: p.extra ? `<p class="note">${p.extra}</p>` : '' }; });
}
}
