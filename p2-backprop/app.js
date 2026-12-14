{
'use strict';
const HAS_DOM = typeof document !== 'undefined';
const MINUS = '−';
const SUB = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
const sb = (n) => String(n).split('').map((c) => SUB[+c]).join('');

/* =========================================================
   PURE FUNCTIONS (no DOM): maths, problem generators, solvers
   ========================================================= */
function fmt(v, d) {
  if (d === undefined) d = 4;
  if (typeof v !== 'number' || !isFinite(v)) return String(v);
  let s;
  if (v !== 0 && Math.abs(v) < 1e-4) s = v.toExponential(1);
  else {
    let r = Math.round(v * Math.pow(10, d)) / Math.pow(10, d);
    if (Object.is(r, -0)) r = 0;
    s = String(r);
  }
  return s.replace('-', MINUS);
}
function pn(v) { return v < 0 ? '(' + fmt(v) + ')' : fmt(v); }
function parseNum(s) {
  s = String(s).trim().replace(/−/g, '-').replace(/,/g, '');
  if (s === '') return NaN;
  const m = s.match(/^(-?\d*\.?\d+)\s*\/\s*(-?\d*\.?\d+)$/);
  if (m) return Number(m[1]) / Number(m[2]);
  return Number(s);
}
function nearRel(a, b, rel) { // purely relative: a tiny product must not accept 0
  if (rel === undefined) rel = 0.01;
  return isFinite(a) && b !== 0 && Math.abs(a - b) <= rel * Math.abs(b);
}
function near(a, b, tol) {
  if (tol === undefined) tol = 0.005;
  return isFinite(a) && Math.abs(a - b) <= tol + tol * Math.abs(b);
}
function rng32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function ri(r, a, b) { return a + Math.floor(r() * (b - a + 1)); }
function gauss(r) {
  let u = 0;
  while (u === 0) u = r();
  const v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/* ---- activations (course convention: ReLU'(0) = 0) ---- */
const sigm = (x) => 1 / (1 + Math.exp(-x));
const ACTS = {
  step:    { name: 'step',       f: (x) => (x > 0 ? 1 : 0), d: () => 0 },
  sigmoid: { name: 'sigmoid',    f: sigm, d: (x) => sigm(x) * (1 - sigm(x)) },
  tanh:    { name: 'tanh',       f: Math.tanh, d: (x) => 1 - Math.tanh(x) * Math.tanh(x) },
  relu:    { name: 'ReLU',       f: (x) => (x > 0 ? x : 0), d: (x) => (x > 0 ? 1 : 0) },
  leaky:   { name: 'Leaky ReLU', f: (x) => (x > 0 ? x : 0.1 * x), d: (x) => (x > 0 ? 1 : 0.1) }
};
function actF(kind, z) { return kind === 'relu' ? (z > 0 ? z : 0) : kind === 'id' ? z : kind === 'tanh' ? Math.tanh(z) : z; }
function actD(kind, z) { return kind === 'relu' ? (z > 0 ? 1 : 0) : kind === 'id' ? 1 : kind === 'tanh' ? 1 - Math.tanh(z) * Math.tanh(z) : 1; }

/* ---- tiny linear algebra (matrices are arrays of rows) ---- */
const matvec = (W, x) => W.map((r) => r.reduce((s, w, j) => s + w * x[j], 0));
const addv = (a, b) => a.map((v, i) => v + b[i]);
const tmatvec = (W, v) => W[0].map((_, j) => W.reduce((s, r, i) => s + r[j] * v[i], 0));
const outer = (a, b) => a.map((ai) => b.map((bj) => ai * bj));
const matmul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0)));

/* ---- generic MLP: net = {act:'relu'|'id', layers:[{W,b}]}, last layer linear, loss 1/2 |yhat - y|^2 ---- */
function mlpForward(net, x) {
  const zs = [], hs = [x];
  let h = x;
  for (let l = 0; l < net.layers.length; l++) {
    const z = addv(matvec(net.layers[l].W, h), net.layers[l].b);
    zs.push(z);
    h = l === net.layers.length - 1 ? z : z.map((v) => actF(net.act, v));
    hs.push(h);
  }
  return { zs, hs, out: h };
}
function mlpBackward(net, c, dOut) {
  const n = net.layers.length, grads = new Array(n);
  let dz = dOut;
  for (let l = n - 1; l >= 0; l--) {
    const dh = tmatvec(net.layers[l].W, dz);
    grads[l] = { dW: outer(dz, c.hs[l]), db: dz.slice(), dz, dh };
    if (l > 0) dz = dh.map((g, i) => g * actD(net.act, c.zs[l - 1][i]));
  }
  return { grads, dx: grads[0].dh };
}

/* ---- the course network: 2 -> 2 -> 1, z = W1 x + b1, h = ReLU(z), yhat = W2 h + b2, L = 1/2 (yhat - y)^2 ---- */
function netOf(st) { return { act: 'relu', layers: [{ W: st.W1, b: st.b1 }, { W: [st.W2], b: [st.b2] }] }; }
function bp2(st) {
  const net = netOf(st), c = mlpForward(net, st.x);
  const yhat = c.out[0], delta = yhat - st.y;
  const bw = mlpBackward(net, c, [delta]);
  const g1 = bw.grads[1], g0 = bw.grads[0];
  return { z: c.zs[0], h: c.hs[1], yhat, L: 0.5 * delta * delta, delta,
    dW2: g1.dW[0], db2: g1.db[0], dh: g1.dh, dz: g0.dz, dW1: g0.dW, db1: g0.db, dx: g0.dh };
}
function loss2(st) {
  const c = mlpForward(netOf(st), st.x), d = c.out[0] - st.y;
  return 0.5 * d * d;
}
const cloneSt = (st) => JSON.parse(JSON.stringify(st));
function paramList() {
  const out = [{ k: 'b2', name: 'b₂' }];
  for (let i = 0; i < 2; i++) out.push({ k: 'W2', i, name: 'W₂[' + (i + 1) + ']' });
  for (let i = 0; i < 2; i++) out.push({ k: 'b1', i, name: 'b₁[' + (i + 1) + ']' });
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) out.push({ k: 'W1', i, j, name: 'W₁[' + (i + 1) + ',' + (j + 1) + ']' });
  return out;
}
function getP(st, p) { return p.k === 'W1' ? st.W1[p.i][p.j] : p.k === 'b1' ? st.b1[p.i] : p.k === 'W2' ? st.W2[p.i] : st.b2; }
function setP(st, p, v) {
  if (p.k === 'W1') st.W1[p.i][p.j] = v; else if (p.k === 'b1') st.b1[p.i] = v; else if (p.k === 'W2') st.W2[p.i] = v; else st.b2 = v;
  return st;
}
function gradP(g, p) { return p.k === 'W1' ? g.dW1[p.i][p.j] : p.k === 'b1' ? g.db1[p.i] : p.k === 'W2' ? g.dW2[p.i] : g.db2; }
function fdGrad(st, p, eps) {
  const v = getP(st, p);
  const a = setP(cloneSt(st), p, v + eps), b = setP(cloneSt(st), p, v - eps);
  return (loss2(a) - loss2(b)) / (2 * eps);
}

/* ---- the full worked trace: 10 canonical steps (4 forward, 6 backward) ---- */
function vecs(a) { return '[' + a.map(fmt).join(', ') + ']'; }
function trace(st) {
  const g = bp2(st), T = [];
  const { x, W1, b1, W2, b2, y } = st;
  T.push({ name: 'z = W₁x + b₁', fwd: true, shape: '(2×2)(2×1) + (2×1) → 2×1',
    lines: [0, 1].map((i) => 'z' + sb(i + 1) + ' = ' + pn(W1[i][0]) + '·' + pn(x[0]) + ' + ' + pn(W1[i][1]) + '·' + pn(x[1]) + ' + ' + pn(b1[i]) + ' = ' + fmt(g.z[i])) });
  T.push({ name: 'h = ReLU(z)', fwd: true, shape: '2×1 → 2×1',
    lines: [0, 1].map((i) => 'h' + sb(i + 1) + ' = max(0, ' + fmt(g.z[i]) + ') = ' + fmt(g.h[i]) + (g.z[i] > 0 ? '  (unit on)' : g.z[i] === 0 ? '  (z is exactly 0, so ReLU′(0) = 0: unit off)' : '  (unit off)')) });
  T.push({ name: 'ŷ = W₂h + b₂', fwd: true, shape: '(1×2)(2×1) + (1×1) → 1×1',
    lines: ['ŷ = ' + pn(W2[0]) + '·' + pn(g.h[0]) + ' + ' + pn(W2[1]) + '·' + pn(g.h[1]) + ' + ' + pn(b2) + ' = ' + fmt(g.yhat)] });
  T.push({ name: 'L = ½(ŷ − y)²', fwd: true, shape: 'scalar',
    lines: ['L = ½(' + fmt(g.yhat) + ' − ' + pn(y) + ')² = ½(' + fmt(g.delta) + ')² = ' + fmt(g.L)] });
  T.push({ name: 'δ = ∂L/∂ŷ = ŷ − y', shape: '1×1',
    lines: ['δ = ' + fmt(g.yhat) + ' − ' + pn(y) + ' = ' + fmt(g.delta), g.delta < 0 ? 'δ < 0: the prediction is too small.' : g.delta > 0 ? 'δ > 0: the prediction is too large.' : 'δ = 0: the prediction is exact, so every gradient is 0.'] });
  T.push({ name: '∂L/∂W₂ = δhᵀ,  ∂L/∂b₂ = δ', shape: '(1×1)(1×2) → 1×2;  b₂: 1×1',
    lines: ['∂L/∂W₂ = ' + pn(g.delta) + '·[' + fmt(g.h[0]) + ', ' + fmt(g.h[1]) + '] = ' + vecs(g.dW2), '∂L/∂b₂ = δ = ' + fmt(g.db2)] });
  T.push({ name: '∂L/∂h = W₂ᵀδ', shape: '(2×1)(1×1) → 2×1',
    lines: [0, 1].map((i) => '∂L/∂h' + sb(i + 1) + ' = W₂[' + (i + 1) + ']·δ = ' + pn(W2[i]) + '·' + pn(g.delta) + ' = ' + fmt(g.dh[i])) });
  T.push({ name: '∂L/∂z = ∂L/∂h ⊙ 1[z>0]', shape: '2×1 ⊙ 2×1 → 2×1',
    lines: [0, 1].map((i) => '∂L/∂z' + sb(i + 1) + ' = ' + pn(g.dh[i]) + '·' + (g.z[i] > 0 ? 1 : 0) + ' = ' + fmt(g.dz[i]) + (g.z[i] > 0 ? '' : '  (gate closed: z' + sb(i + 1) + ' ≤ 0)'))  });
  T.push({ name: '∂L/∂W₁ = (∂L/∂z)xᵀ,  ∂L/∂b₁ = ∂L/∂z', shape: '(2×1)(1×2) → 2×2;  b₁: 2×1',
    lines: [0, 1].map((i) => 'row ' + (i + 1) + ' of ∂L/∂W₁ = ' + pn(g.dz[i]) + '·[' + fmt(x[0]) + ', ' + fmt(x[1]) + '] = ' + vecs(g.dW1[i])).concat(['∂L/∂b₁ = ' + vecs(g.db1)]) });
  T.push({ name: '∂L/∂x = W₁ᵀ(∂L/∂z)', shape: '(2×2)(2×1) → 2×1',
    lines: [0, 1].map((j) => '∂L/∂x' + sb(j + 1) + ' = W₁[1,' + (j + 1) + ']·∂z₁ + W₁[2,' + (j + 1) + ']·∂z₂ = ' + pn(W1[0][j]) + '·' + pn(g.dz[0]) + ' + ' + pn(W1[1][j]) + '·' + pn(g.dz[1]) + ' = ' + fmt(g.dx[j])) });
  return { g, T };
}

/* ---- drill A: full forward + backward on a random 2-2-1 net ---- */
function genNet(r, mode) {
  for (let tries = 0; tries < 500; tries++) {
    const st = { x: [ri(r, -2, 2), ri(r, -2, 2)], W1: [[ri(r, -2, 2), ri(r, -2, 2)], [ri(r, -2, 2), ri(r, -2, 2)]],
      b1: [ri(r, -1, 1), ri(r, -1, 1)], W2: [ri(r, -2, 2), ri(r, -2, 2)], b2: ri(r, -1, 1), y: ri(r, -3, 3) };
    if (st.x[0] === 0 && st.x[1] === 0) continue;
    const g = bp2(st);
    if (g.delta === 0) continue;
    const off = (g.z[0] <= 0 ? 1 : 0) + (g.z[1] <= 0 ? 1 : 0);
    if (mode === 'off' && off !== 1) continue;
    if (mode === 'on' && off !== 0) continue;
    if (g.h[0] === 0 && g.h[1] === 0) continue;
    return st;
  }
  return { x: [1, 1], W1: [[1, 1], [1, -2]], b1: [0, 0], W2: [1, 1], b2: 0, y: 1 };
}
function genA(r) { const mode = r() < 0.55 ? 'off' : 'on'; return { mode, st: genNet(r, mode) }; }
function solveA(prob) {
  const { g, T } = trace(prob.st);
  return { ans: g, steps: T };
}
const ANS_A = [
  ['z1', 'z₁', (g) => g.z[0]], ['z2', 'z₂', (g) => g.z[1]], ['h1', 'h₁', (g) => g.h[0]], ['h2', 'h₂', (g) => g.h[1]],
  ['yhat', 'ŷ', (g) => g.yhat], ['L', 'L', (g) => g.L],
  ['dW21', '∂L/∂W₂[1]', (g) => g.dW2[0]], ['dW22', '∂L/∂W₂[2]', (g) => g.dW2[1]], ['db2', '∂L/∂b₂', (g) => g.db2],
  ['dh1', '∂L/∂h₁', (g) => g.dh[0]], ['dh2', '∂L/∂h₂', (g) => g.dh[1]],
  ['dz1', '∂L/∂z₁', (g) => g.dz[0]], ['dz2', '∂L/∂z₂', (g) => g.dz[1]],
  ['dW111', '∂L/∂W₁[1,1]', (g) => g.dW1[0][0]], ['dW112', '∂L/∂W₁[1,2]', (g) => g.dW1[0][1]],
  ['dW121', '∂L/∂W₁[2,1]', (g) => g.dW1[1][0]], ['dW122', '∂L/∂W₁[2,2]', (g) => g.dW1[1][1]],
  ['db11', '∂L/∂b₁[1]', (g) => g.db1[0]], ['db12', '∂L/∂b₁[2]', (g) => g.db1[1]],
  ['dx1', '∂L/∂x₁', (g) => g.dx[0]], ['dx2', '∂L/∂x₂', (g) => g.dx[1]]
];

/* ---- drill B: which way does gradient descent move this parameter? ---- */
function genB(r) {
  const st = genNet(r, r() < 0.5 ? 'off' : 'on');
  const list = paramList();
  const p = list[ri(r, 0, list.length - 1)];
  const lr = [0.1, 0.5, 1][ri(r, 0, 2)];
  return { st, p, lr };
}
function solveB(prob) {
  const g = bp2(prob.st), grad = gradP(g, prob.p), v = getP(prob.st, prob.p);
  const dir = grad < 0 ? 'up' : grad > 0 ? 'down' : 'stay';
  const nv = v - prob.lr * grad;
  const p = prob.p, T = trace(prob.st).T;
  const why = [];
  why.push('Forward: z = ' + vecs(g.z) + ', h = ' + vecs(g.h) + ', ŷ = ' + fmt(g.yhat) + ', so δ = ŷ − y = ' + fmt(g.delta) + (g.delta < 0 ? ' (prediction too small).' : g.delta > 0 ? ' (prediction too large).' : '.'));
  if (p.k === 'b2') why.push('∂L/∂b₂ = δ = ' + fmt(grad));
  else if (p.k === 'W2') why.push('∂L/∂W₂[' + (p.i + 1) + '] = δ·h' + sb(p.i + 1) + ' = ' + pn(g.delta) + '·' + pn(g.h[p.i]) + ' = ' + fmt(grad) + (g.h[p.i] === 0 ? '  (h is 0, so this weight gets no gradient)' : ''));
  else if (p.k === 'b1') why.push('∂L/∂b₁[' + (p.i + 1) + '] = ∂L/∂z' + sb(p.i + 1) + ' = ' + pn(g.dh[p.i]) + '·' + (g.z[p.i] > 0 ? 1 : 0) + ' = ' + fmt(grad) + (g.z[p.i] > 0 ? '' : '  (gate closed)'));
  else why.push('∂L/∂W₁[' + (p.i + 1) + ',' + (p.j + 1) + '] = ∂L/∂z' + sb(p.i + 1) + '·x' + sb(p.j + 1) + ' = ' + pn(g.dz[p.i]) + '·' + pn(prob.st.x[p.j]) + ' = ' + fmt(grad) + (g.z[p.i] > 0 ? '' : '  (gate closed: z' + sb(p.i + 1) + ' ≤ 0)'));
  why.push('Update: new = old − lr·gradient = ' + pn(v) + ' − ' + fmt(prob.lr) + '·' + pn(grad) + ' = ' + fmt(nv) + (dir === 'stay' ? ' (gradient 0: no move)' : dir === 'up' ? ' (negative gradient: goes up)' : ' (positive gradient: goes down)'));
  return { grad, dir, newVal: nv, why, trace: T };
}

/* ---- drill C: gradient through k plain vs residual layers (scalar slopes) ---- */
const SLOPES = [0.1, 0.2, 0.5, 0.5, 0.3, 1, 2, -0.5, 0.25];
function genC(r) {
  const k = ri(r, 2, 4), a = [];
  for (let i = 0; i < k; i++) a.push(SLOPES[ri(r, 0, SLOPES.length - 1)]);
  return { a };
}
function solveC(prob) {
  const plain = prob.a.reduce((s, v) => s * v, 1), res = prob.a.reduce((s, v) => s * (1 + v), 1);
  const steps = [
    'Plain stack: each layer multiplies the gradient by its slope a. Product = ' + prob.a.map(pn).join(' × ') + ' = ' + fmt(plain),
    'Residual stack: output = input + correction has slope 1 + a. Factors = ' + prob.a.map((v) => fmt(1 + v)).join(', ') + '. Product = ' + prob.a.map((v) => pn(1 + v)).join(' × ') + ' = ' + fmt(res)
  ];
  return { plain, res, steps };
}

/* ---- section helpers: nonlinearity ---- */
function collapse(W1, b1, W2, b2) {
  return { w: matmul([W2], W1)[0], d: matvec([W2], b1)[0] + b2 };
}
// XOR points and labels
const XOR_PTS = [[0, 0], [1, 0], [0, 1], [1, 1]], XOR_Y = [0, 1, 1, 0];
function lineScore(angDeg, off) {
  const a = angDeg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  let best = 0;
  const side = XOR_PTS.map((p) => (c * p[0] + s * p[1] > off ? 1 : 0));
  const k = side.reduce((n, v, i) => n + (v === XOR_Y[i] ? 1 : 0), 0);
  best = k;
  return { side, correct: k };
}
function xorBrute() {
  let best = 0;
  for (let ang = 0; ang < 360; ang += 1) for (let o = -2; o <= 2; o += 0.02) {
    const k = lineScore(ang, o).correct;
    const kk = Math.max(k, 4 - k);
    if (kk > best) best = kk;
  }
  return best;
}
const XOR_NET = { W1: [[1, 1], [1, 1]], b1: [0, -1], W2: [1, -2], b2: 0 };
function xorTable(useRelu) {
  return XOR_PTS.map((p, n) => {
    const z = addv(matvec(XOR_NET.W1, p), XOR_NET.b1);
    const h = z.map((v) => (useRelu ? Math.max(0, v) : v));
    const yh = XOR_NET.W2[0] * h[0] + XOR_NET.W2[1] * h[1] + XOR_NET.b2;
    return { x: p, z, h, yhat: yh, label: XOR_Y[n] };
  });
}
function oneThreshold(rows) { // can one threshold on yhat separate the classes?
  const ones = rows.filter((r) => r.label === 1).map((r) => r.yhat), zs = rows.filter((r) => r.label === 0).map((r) => r.yhat);
  const lo1 = Math.min(...ones), hi1 = Math.max(...ones), lo0 = Math.min(...zs), hi0 = Math.max(...zs);
  return hi0 < lo1 || hi1 < lo0;
}
function randStack(r, depth, width) {
  const dims = [2]; for (let i = 0; i < depth - 1; i++) dims.push(width); dims.push(1);
  const layers = [];
  for (let l = 0; l < dims.length - 1; l++) {
    const W = [];
    for (let i = 0; i < dims[l + 1]; i++) { const row = []; for (let j = 0; j < dims[l]; j++) row.push(gauss(r) * Math.sqrt(2 / dims[l])); W.push(row); }
    layers.push({ W, b: new Array(dims[l + 1]).fill(0).map(() => gauss(r) * 0.5) });
  }
  return layers;
}
function bestAcc(outs) { // best accuracy over any threshold and either orientation
  let best = 0;
  const cand = outs.slice().sort((a, b) => a - b);
  const ths = [cand[0] - 1];
  for (let i = 0; i < 3; i++) ths.push((cand[i] + cand[i + 1]) / 2);
  ths.push(cand[3] + 1);
  ths.forEach((t) => {
    const k = outs.reduce((n, o, i) => n + ((o > t ? 1 : 0) === XOR_Y[i] ? 1 : 0), 0);
    best = Math.max(best, k, 4 - k);
  });
  return best;
}
function linStackTrials(seed, depth, width, trials, act) {
  const r = rng32(seed), hist = [0, 0, 0, 0, 0];
  for (let t = 0; t < trials; t++) {
    const net = { act: act || 'id', layers: randStack(r, depth, width) };
    const outs = XOR_PTS.map((p) => mlpForward(net, p).out[0]);
    hist[bestAcc(outs)]++;
  }
  return hist;
}
function trainXor(act, seed, epochs, lr, width, depth, clip) {
  const r = rng32(seed);
  const net = { act, layers: randStack(r, depth || 3, width || 8) };
  const curve = [];
  for (let e = 0; e <= epochs; e++) {
    let loss = 0;
    const acc = net.layers.map((L) => ({ dW: L.W.map((row) => row.map(() => 0)), db: L.b.map(() => 0) }));
    XOR_PTS.forEach((p, n) => {
      const c = mlpForward(net, p), d = c.out[0] - XOR_Y[n];
      loss += 0.5 * d * d / 4;
      const bw = mlpBackward(net, c, [d]);
      bw.grads.forEach((g, l) => { g.dW.forEach((row, i) => row.forEach((v, j) => { acc[l].dW[i][j] += v / 4; })); g.db.forEach((v, i) => { acc[l].db[i] += v / 4; }); });
    });
    curve.push(loss);
    if (!Number.isFinite(loss)) { for (let k = e + 1; k <= epochs; k++) curve.push(NaN); break; }
    if (clip) { // gradient clipping: rescale the whole gradient when its norm passes the limit
      let sq = 0; acc.forEach((g) => { g.dW.forEach((row) => row.forEach((v) => { sq += v * v; })); g.db.forEach((v) => { sq += v * v; }); });
      const nrm = Math.sqrt(sq);
      if (nrm > clip) { const f = clip / nrm; acc.forEach((g) => { g.dW.forEach((row) => row.forEach((v, j) => { row[j] = v * f; })); g.db.forEach((v, i) => { g.db[i] = v * f; }); }); }
    }
    net.layers.forEach((L, l) => { L.W.forEach((row, i) => row.forEach((_, j) => { row[j] -= lr * acc[l].dW[i][j]; })); L.b.forEach((_, i) => { L.b[i] -= lr * acc[l].db[i]; }); });
  }
  return curve;
}
// several restarts, keep the run with the lowest final loss (some seeds get stuck on dead units)
function trainXorBest(act, seed, epochs, lr, width, depth, restarts) {
  let best = null;
  for (let k = 0; k < (restarts || 6); k++) {
    const c = trainXor(act, seed + k, epochs, lr, width, depth, 1);
    const f = c[c.length - 1];
    if (Number.isFinite(f) && (best === null || f < best[best.length - 1])) best = c;
  }
  return best;
}

/* ---- section helpers: initialization ---- */
const INIT_DATA = { X: [[1, 0], [0, 1], [1, 1], [2, 1]], Y: [1, 1, 0, 1] };
function initState(mode, seed) {
  if (mode === 'zeros') return { W1: [[0, 0], [0, 0]], b1: [0, 0], W2: [0, 0], b2: 0 };
  if (mode === 'equal') return { W1: [[0.5, 0.5], [0.5, 0.5]], b1: [0, 0], W2: [0.5, 0.5], b2: 0 };
  const r = rng32(seed === undefined ? 3 : seed), g = () => Math.round(gauss(r) * 0.8 * 100) / 100;
  return { W1: [[g(), g()], [g(), g()]], b1: [0, 0], W2: [g(), g()], b2: 0 };
}
function initStep(p, lr) {
  let loss = 0;
  const acc = { W1: [[0, 0], [0, 0]], b1: [0, 0], W2: [0, 0], b2: 0 };
  INIT_DATA.X.forEach((x, n) => {
    const st = { x, W1: p.W1, b1: p.b1, W2: p.W2, b2: p.b2, y: INIT_DATA.Y[n] };
    const g = bp2(st);
    loss += g.L / 4;
    for (let i = 0; i < 2; i++) { for (let j = 0; j < 2; j++) acc.W1[i][j] += g.dW1[i][j] / 4; acc.b1[i] += g.db1[i] / 4; acc.W2[i] += g.dW2[i] / 4; }
    acc.b2 += g.db2 / 4;
  });
  for (let i = 0; i < 2; i++) { for (let j = 0; j < 2; j++) p.W1[i][j] -= lr * acc.W1[i][j]; p.b1[i] -= lr * acc.b1[i]; p.W2[i] -= lr * acc.W2[i]; }
  p.b2 -= lr * acc.b2;
  return loss;
}
function scaleSim(c, depth, width, seed) {
  const r = rng32(seed === undefined ? 11 : seed);
  let h = []; for (let i = 0; i < width; i++) h.push(gauss(r));
  const rms = (v) => Math.sqrt(v.reduce((s, a) => s + a * a, 0) / v.length);
  const r0 = rms(h);
  for (let l = 0; l < depth; l++) {
    const nh = [];
    for (let i = 0; i < width; i++) { let s = 0; for (let j = 0; j < width; j++) s += gauss(r) * Math.sqrt(2 / width) * c * h[j]; nh.push(Math.max(0, s)); }
    h = nh;
  }
  return rms(h) / r0;
}

/* ---- section helpers: depth ---- */
const plainGrad = (a, k) => Math.pow(a, k);
const resGrad = (a, k) => Math.pow(1 + a, k);
function expansionTerms(a, k) { // (1+a)^k split by how many a's are picked
  const t = []; let comb = 1;
  for (let m = 0; m <= k; m++) { t.push({ m, count: comb, value: comb * Math.pow(a, m) }); comb = comb * (k - m) / (m + 1); }
  return t;
}
function paramCount(D, H, K) { return D * H + H + H * K + K; }

/* ---- lecture example: f = (a+b)(b+c); b reaches f along two paths ---- */
function branchGrads(a, b, c) {
  const p = a + b, q = b + c;
  return { p, q, f: p * q, dfa: q, dfb: q + p, dfc: p };
}

if (typeof globalThis !== 'undefined') {
  globalThis.P2 = { fmt, parseNum, near, rng32, bp2, loss2, fdGrad, paramList, getP, setP, gradP, cloneSt, trace, genNet, genA, solveA, genB, solveB, genC, solveC,
    collapse, xorBrute, xorTable, oneThreshold, linStackTrials, trainXor, trainXorBest, nearRel, initState, initStep, scaleSim, plainGrad, resGrad, expansionTerms, paramCount, branchGrads,
    mlpForward, mlpBackward, lineScore, matmul, matvec, ANS_A };
}

/* =========================================================
   DOM CODE
   ========================================================= */
if (HAS_DOM) {
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const sci = (v) => {
  if (typeof v !== 'number' || !isFinite(v)) return String(v);
  if (v !== 0 && (Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3)) return v.toExponential(2).replace('-', MINUS);
  return fmt(v, 4);
};
const T = (x, y, cls, s, anchor) => '<text class="' + cls + '" x="' + r1(x) + '" y="' + r1(y) + '"' + (anchor ? ' text-anchor="' + anchor + '"' : '') + '>' + esc(s) + '</text>';
function r1(v) { return Math.round(v * 10) / 10; }
const drawers = new Map();
const chartRO = (typeof ResizeObserver !== 'undefined') ? new ResizeObserver((entries) => { entries.forEach((e) => { const d = drawers.get(e.target); if (d) d(); }); }) : null;
function watch(hostId, draw) {
  const host = $(hostId);
  let lastW = -1;
  const guarded = () => { const w = host.clientWidth; if (w === lastW) return; lastW = w; draw(); };
  drawers.set(host, guarded);
  if (chartRO) chartRO.observe(host);
  draw();
  return draw;
}
const cwOf = (id) => Math.max(260, $(id).clientWidth || 320);
function bindSl(ids, cb) {
  const upd = () => { ids.forEach((id) => { const o = $(id + 'O'); if (o) o.textContent = fmt(+$(id).value); }); };
  ids.forEach((id) => $(id).addEventListener('input', () => { upd(); cb(); }));
  upd();
}
const onClick = (id, fn) => $(id).addEventListener('click', fn);
function plot(W, H, xr, yr, m) {
  m = m || { l: 40, r: 12, t: 10, b: 28 };
  return { W, H, m, xr, yr,
    sx: (x) => m.l + (x - xr[0]) / (xr[1] - xr[0]) * (W - m.l - m.r),
    sy: (y) => H - m.b - (y - yr[0]) / (yr[1] - yr[0]) * (H - m.t - m.b) };
}
function axesStr(p, xt, yt) {
  let s = '';
  xt.forEach((v) => { s += '<line class="ax" x1="' + r1(p.sx(v)) + '" y1="' + p.m.t + '" x2="' + r1(p.sx(v)) + '" y2="' + (p.H - p.m.b) + '"/>' + T(p.sx(v), p.H - p.m.b + 16, 'tm', fmt(v), 'middle'); });
  yt.forEach((v) => { s += '<line class="ax" x1="' + p.m.l + '" y1="' + r1(p.sy(v)) + '" x2="' + (p.W - p.m.r) + '" y2="' + r1(p.sy(v)) + '"/>' + T(p.m.l - 6, p.sy(v) + 4, 'tm', fmt(v), 'end'); });
  return s;
}
function pathStr(p, f, x0, x1, n) {
  let d = '';
  for (let i = 0; i <= n; i++) { const x = x0 + (x1 - x0) * i / n; d += (i ? 'L' : 'M') + r1(p.sx(x)) + ' ' + r1(p.sy(f(x))) + ' '; }
  return d;
}
function stepsHtml(steps) {
  return steps.map((t, i) => '<p><b>Step ' + (i + 1) + '. ' + esc(t.name) + '</b> <span class="note">shape: ' + esc(t.shape) + '</span></p><span class="eq">' + t.lines.map(esc).join('\n') + '</span>').join('');
}
function buildEditor(hostId, st, onChange) {
  const host = $(hostId);
  const fields = [['x₁', (s) => s.x, 0], ['x₂', (s) => s.x, 1], ['W₁[1,1]', (s) => s.W1[0], 0], ['W₁[1,2]', (s) => s.W1[0], 1], ['W₁[2,1]', (s) => s.W1[1], 0], ['W₁[2,2]', (s) => s.W1[1], 1],
    ['b₁[1]', (s) => s.b1, 0], ['b₁[2]', (s) => s.b1, 1], ['W₂[1]', (s) => s.W2, 0], ['W₂[2]', (s) => s.W2, 1], ['b₂', (s) => s, 'b2'], ['y', (s) => s, 'y']];
  host.innerHTML = '';
  fields.forEach((f, n) => {
    const lab = document.createElement('label');
    const inp = document.createElement('input');
    inp.type = 'number'; inp.step = 'any'; inp.value = String(f[1](st)[f[2]]); inp.id = host.id + 'F' + n;
    inp.addEventListener('input', () => { const v = parseFloat(inp.value); if (isFinite(v)) { f[1](st)[f[2]] = v; onChange(); } });
    lab.appendChild(document.createTextNode(f[0])); lab.appendChild(inp); host.appendChild(lab);
  });
}

/* ---------- the network picture shared by the hero and the step-through ---------- */
const NODE_LIT = [['h0', 'h1'], ['h0', 'h1'], ['o'], ['l'], ['o'], ['o'], ['h0', 'h1'], ['h0', 'h1'], ['h0', 'h1', 'i0', 'i1'], ['i0', 'i1']];
function netSVG(st, g, k) {
  const cur = k - 1, P = { i0: [60, 100], i1: [60, 200], h0: [260, 100], h1: [260, 200], o: [450, 150], l: [580, 150] };
  let s = '';
  const edge = (a, b, cls) => '<line class="e' + (cls ? ' ' + cls : '') + '" x1="' + P[a][0] + '" y1="' + P[a][1] + '" x2="' + P[b][0] + '" y2="' + P[b][1] + '"/>';
  const at = (a, b, t) => [P[a][0] + (P[b][0] - P[a][0]) * t, P[a][1] + (P[b][1] - P[a][1]) * t];
  const ecls = (fwN, bkN) => (k >= bkN ? 'bk' : k >= fwN ? 'fw' : '');
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) s += edge('i' + j, 'h' + i, ecls(1, 9));
  for (let i = 0; i < 2; i++) s += edge('h' + i, 'o', ecls(3, 6));
  s += edge('o', 'l', ecls(4, 5));
  // weight labels
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
    const same = i === j, pos = same ? at('i' + j, 'h' + i, 0.5) : at('i' + j, 'h' + i, 0.3);
    const y0 = same ? pos[1] - 8 : (i === 1 ? pos[1] - 6 : pos[1] + 14);
    s += T(pos[0], y0, 'wl tk mono', fmt(st.W1[i][j]), 'middle');
    if (k >= 9) s += T(pos[0], y0 + 14, 'wl tc mono', '∂' + fmt(g.dW1[i][j]), 'middle');
  }
  for (let i = 0; i < 2; i++) {
    const pos = at('h' + i, 'o', 0.5), y0 = i === 0 ? pos[1] - 8 : pos[1] + 16;
    s += T(pos[0], y0, 'wl tk mono', fmt(st.W2[i]), 'middle');
    if (k >= 6) s += T(pos[0], y0 + 14, 'wl tc mono', '∂' + fmt(g.dW2[i]), 'middle');
  }
  // nodes
  const lit = (id) => (cur >= 0 && cur <= 9 && NODE_LIT[cur].indexOf(id) >= 0 ? (cur < 4 ? ' fw' : ' bk') : '');
  const node = (id, r, label) => '<circle class="nd' + lit(id) + '" cx="' + P[id][0] + '" cy="' + P[id][1] + '" r="' + r + '"/>' + T(P[id][0], P[id][1] + 5, 'tk', label, 'middle');
  s += node('i0', 26, 'x₁') + node('i1', 26, 'x₂') + node('h0', 26, 'h₁') + node('h1', 26, 'h₂') + node('o', 26, 'ŷ') + node('l', 26, 'L');
  for (let j = 0; j < 2; j++) {
    s += T(P['i' + j][0], P['i' + j][1] - 34, 'tm mono', 'x' + sb(j + 1) + '=' + fmt(st.x[j]), 'middle');
    if (k >= 10) s += T(P['i' + j][0], P['i' + j][1] + 46, 'tc mono', '∂x=' + fmt(g.dx[j]), 'middle');
  }
  for (let i = 0; i < 2; i++) {
    const id = 'h' + i, cx = P[id][0], cy = P[id][1];
    s += T(cx - 2, cy - 52, 'tm mono', 'b₁[' + (i + 1) + ']=' + fmt(st.b1[i]), 'end');
    if (k >= 9) s += T(cx + 4, cy - 52, 'tc mono', '∂=' + fmt(g.db1[i]), 'start');
    if (k >= 1) s += T(cx - 2, cy - 34, 'tt mono', 'z=' + fmt(g.z[i]), 'end');
    if (k >= 2) s += T(cx + 4, cy - 34, 'tt mono', 'h=' + fmt(g.h[i]), 'start');
    if (k >= 7) s += T(cx, cy + 46, 'tc mono', '∂h=' + fmt(g.dh[i]), 'middle');
    if (k >= 8) s += T(cx, cy + 62, 'tc mono', '∂z=' + fmt(g.dz[i]), 'middle');
  }
  if (k >= 3) s += T(P.o[0], P.o[1] - 34, 'tt mono', 'ŷ=' + fmt(g.yhat), 'middle');
  if (k >= 5) s += T(P.o[0], P.o[1] + 46, 'tc mono', 'δ=' + fmt(g.delta), 'middle');
  s += T(P.o[0] - 2, P.o[1] + 66, 'tm mono', 'b₂=' + fmt(st.b2), 'end');
  if (k >= 6) s += T(P.o[0] + 4, P.o[1] + 66, 'tc mono', '∂=' + fmt(g.db2), 'start');
  if (k >= 4) s += T(P.l[0], P.l[1] - 34, 'tt mono', 'L=' + fmt(g.L), 'middle');
  s += T(P.l[0], P.l[1] + 46, 'tm mono', 'y=' + fmt(st.y), 'middle');
  s += T(10, 300, 'tm', 'W₁ on the left arrows, W₂ on the right arrows; gradients in coral appear as the backward pass reaches them.');
  return s;
}
function stepper(cfg) {
  let k = 0, timer = null;
  const render = () => {
    $(cfg.back).disabled = k <= 0; $(cfg.next).disabled = k >= 10;
    cfg.render(k);
  };
  const stop = () => { if (timer) { clearInterval(timer); timer = null; } $(cfg.play).textContent = 'Play'; $(cfg.play).setAttribute('aria-pressed', 'false'); };
  onClick(cfg.next, () => { if (k < 10) k++; if (k >= 10) stop(); render(); });
  onClick(cfg.back, () => { if (k > 0) k--; render(); });
  onClick(cfg.reset, () => { stop(); k = 0; render(); });
  onClick(cfg.play, () => {
    if (timer) { stop(); return; }
    if (k >= 10) k = 0;
    $(cfg.play).textContent = 'Pause'; $(cfg.play).setAttribute('aria-pressed', 'true');
    timer = setInterval(() => { if (k >= 10) { stop(); render(); return; } k++; if (k >= 10) stop(); render(); }, 1100);
    render();
  });
  render();
  return { render, getK: () => k };
}

/* ---------- hero ---------- */
const HS = { x: [3, 1], W1: [[1, -2], [-1, 1]], b1: [0, 1], W2: [2, -1], b2: 2, y: 1 };
{
  const heroSteps = $('heroSteps');
  const names = trace(HS).T;
  heroSteps.innerHTML = names.map((t, i) => '<li id="hs' + i + '"><b>' + (i < 4 ? 'Forward ' : 'Backward ') + (i < 4 ? i + 1 : i - 3) + '</b><span>' + esc(t.name) + '</span></li>').join('');
  const render = (k) => {
    const tr = trace(HS);
    $('heroSvg').innerHTML = netSVG(HS, tr.g, k);
    const cur = k - 1;
    for (let i = 0; i < 10; i++) $('hs' + i).className = i === cur ? 'act' : '';
    if (k === 0) $('heroLine').innerHTML = '<div>Press Next. Forward first: z, h, ŷ, L. Then the error flows back.</div>';
    else $('heroLine').innerHTML = '<div><b>' + esc(tr.T[cur].name) + '</b></div>' + tr.T[cur].lines.map((l) => '<div>' + esc(l) + '</div>').join('');
  };
  const hs = stepper({ back: 'hBack', next: 'hNext', play: 'hPlay', reset: 'hReset', render });
  bindSl(['hY'], () => { HS.y = +$('hY').value; hs.render(); });
}

/* ---------- neuron ---------- */
{
  let relu = true;
  const draw = () => {
    const x1 = +$('nrX1').value, x2 = +$('nrX2').value, w1 = +$('nrW1').value, w2 = +$('nrW2').value, b = +$('nrB').value;
    const z = w1 * x1 + w2 * x2 + b, h = relu ? Math.max(0, z) : z;
    let s = '<line class="e fw" x1="84" y1="70" x2="222" y2="108"/><line class="e fw" x1="84" y1="150" x2="222" y2="116"/><line class="e fw" x1="302" y1="112" x2="420" y2="112"/>';
    s += '<circle class="nd" cx="60" cy="70" r="24"/><circle class="nd" cx="60" cy="150" r="24"/><circle class="nd fw" cx="262" cy="112" r="40"/><circle class="nd" cx="448" cy="112" r="28"/>';
    s += T(60, 75, 'tk', 'x₁', 'middle') + T(60, 155, 'tk', 'x₂', 'middle') + T(262, 117, 'tk', relu ? 'Σ + b → ReLU' : 'Σ + b', 'middle') + T(448, 117, 'tk', 'h', 'middle');
    s += T(60, 36, 'tm mono', 'x₁=' + fmt(x1), 'middle') + T(60, 192, 'tm mono', 'x₂=' + fmt(x2), 'middle');
    s += T(138, 78, 'wl tt mono', 'w₁=' + fmt(w1), 'middle') + T(138, 148, 'wl tt mono', 'w₂=' + fmt(w2), 'middle');
    s += T(262, 62, 'tm mono', 'b=' + fmt(b), 'middle') + T(262, 176, 'tt mono', 'z=' + fmt(z), 'middle');
    s += T(448, 160, 'tt mono', 'h=' + fmt(h), 'middle') + T(448, 80, 'tm', relu ? 'ReLU' : 'identity', 'middle');
    $('nrSvg').innerHTML = s;
    $('nrRead').innerHTML = '<div><b class="t">' + fmt(z) + '</b>z = ' + fmt(w1) + '·' + fmt(x1) + ' + ' + pn(w2) + '·' + fmt(x2) + ' + ' + pn(b) + '</div><div><b class="' + (relu && z <= 0 ? 'c' : 't') + '">' + fmt(h) + '</b>h = ' + (relu ? 'max(0, z)' : 'z') + (relu && z <= 0 ? ' (unit off)' : '') + '</div>';
  };
  bindSl(['nrX1', 'nrX2', 'nrW1', 'nrW2', 'nrB'], draw);
  onClick('nrRelu', () => { relu = !relu; $('nrRelu').setAttribute('aria-pressed', String(relu)); $('nrRelu').className = relu ? 'on' : ''; $('nrRelu').textContent = relu ? 'ReLU on' : 'ReLU off'; draw(); });
  draw();
}
{
  const draw = () => {
    const D = +$('stD').value, H = +$('stH').value, K = +$('stK').value;
    const rows = [['W₁', H + '×' + D, H * D], ['b₁', H + '×1', H], ['W₂', K + '×' + H, K * H], ['b₂', K + '×1', K]];
    $('stTbl').innerHTML = rows.map((r) => '<tr><td data-l="Tensor">' + r[0] + '</td><td data-l="Shape">' + r[1] + '</td><td data-l="Count" class="n">' + r[2] + '</td></tr>').join('') +
      '<tr><td data-l="Tensor"><b>Total</b></td><td data-l="Shape"></td><td data-l="Count" class="n"><b>' + paramCount(D, H, K) + '</b></td></tr>';
  };
  bindSl(['stD', 'stH', 'stK'], draw); draw();
}

/* ---------- why a bend: collapse demo ---------- */
{
  let relu = false;
  const ids = ['cw11', 'cw12', 'cw21', 'cw22', 'cb1', 'cb2', 'cv1', 'cv2', 'cb3'];
  const draw = () => {
    const v = ids.map((id) => +$(id).value);
    const W1 = [[v[0], v[1]], [v[2], v[3]]], b1 = [v[4], v[5]], W2 = [v[6], v[7]], b2 = v[8];
    const side = Math.min(cwOf('colHost'), 420), N = 28, cell = side / N;
    let s = '';
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      const x1 = -3 + (i + 0.5) * 6 / N, x2 = 3 - (j + 0.5) * 6 / N;
      let z = [W1[0][0] * x1 + W1[0][1] * x2 + b1[0], W1[1][0] * x1 + W1[1][1] * x2 + b1[1]];
      if (relu) z = z.map((q) => Math.max(0, q));
      const y = W2[0] * z[0] + W2[1] * z[1] + b2;
      s += '<rect class="' + (y > 0 ? 'fi' : 'fc') + '" opacity=".38" x="' + r1(i * cell) + '" y="' + r1(j * cell) + '" width="' + r1(cell + 0.6) + '" height="' + r1(cell + 0.6) + '"/>';
    }
    s += '<line class="sm" x1="' + side / 2 + '" y1="0" x2="' + side / 2 + '" y2="' + side + '"/><line class="sm" x1="0" y1="' + side / 2 + '" x2="' + side + '" y2="' + side / 2 + '"/>';
    const c = collapse(W1, b1, W2, b2);
    if (!relu) {
      const px = (x) => (x + 3) / 6 * side, py = (y) => (3 - y) / 6 * side;
      if (Math.abs(c.w[0]) > 1e-9 || Math.abs(c.w[1]) > 1e-9) {
        let a, b;
        if (Math.abs(c.w[1]) >= Math.abs(c.w[0])) { a = [-3, -(c.d + c.w[0] * -3) / c.w[1]]; b = [3, -(c.d + c.w[0] * 3) / c.w[1]]; }
        else { a = [-(c.d + c.w[1] * -3) / c.w[0], -3]; b = [-(c.d + c.w[1] * 3) / c.w[0], 3]; }
        s += '<line class="st" stroke-width="3" x1="' + r1(px(a[0])) + '" y1="' + r1(py(a[1])) + '" x2="' + r1(px(b[0])) + '" y2="' + r1(py(b[1])) + '"/>';
      }
    }
    s += T(6, 14, 'tm', 'x₂ up, x₁ right, range −3 to 3');
    $('colSvg').setAttribute('viewBox', '0 0 ' + side + ' ' + side); $('colSvg').style.height = side + 'px'; $('colSvg').style.maxWidth = side + 'px';
    $('colSvg').innerHTML = s;
    if (!relu) $('colRead').innerHTML = '<p><b>One layer does it all.</b> W′ = W₂W₁ = [' + fmt(c.w[0]) + ', ' + fmt(c.w[1]) + '],  b′ = W₂b₁ + b₂ = ' + fmt(c.d) + '.</p><span class="eq">ŷ = ' + fmt(c.w[0]) + '·x₁ + ' + pn(c.w[1]) + '·x₂ + ' + pn(c.d) + '</span><p class="note">The black line is where ŷ = 0. It is always straight.</p>';
    else $('colRead').innerHTML = '<p><b>With the bend, no single W′ exists.</b> Each hidden unit is a straight fold; the boundary can have corners. Try W₁ = [[1,−1],[−1,1]], b₁ = [−0.5, −0.5], W₂ = [1, 1], b₂ = −0.5 to see two folds make a band.</p>';
  };
  bindSl(ids, draw);
  watch('colHost', draw);
  onClick('colRelu', () => { relu = !relu; $('colRelu').setAttribute('aria-pressed', String(relu)); $('colRelu').className = relu ? 'on' : ''; $('colRelu').textContent = 'ReLU between layers: ' + (relu ? 'on' : 'off'); draw(); });
}

/* ---------- XOR with a line ---------- */
{
  let brute = null;
  const draw = () => {
    const ang = +$('xorAng').value, off = +$('xorOff').value;
    const side = Math.min(cwOf('xorHost'), 380), p = plot(side, side, [-0.6, 1.6], [-0.6, 1.6], { l: 30, r: 10, t: 10, b: 26 });
    const a = ang * Math.PI / 180, c = Math.cos(a), sn = Math.sin(a);
    let s = axesStr(p, [0, 1], [0, 1]);
    const q0 = [off * c, off * sn], dx = [-sn, c];
    s += '<line class="st" stroke-width="3" x1="' + r1(p.sx(q0[0] - 4 * dx[0])) + '" y1="' + r1(p.sy(q0[1] - 4 * dx[1])) + '" x2="' + r1(p.sx(q0[0] + 4 * dx[0])) + '" y2="' + r1(p.sy(q0[1] + 4 * dx[1])) + '"/>';
    s += '<line class="sm d" stroke-width="2" x1="' + r1(p.sx(q0[0])) + '" y1="' + r1(p.sy(q0[1])) + '" x2="' + r1(p.sx(q0[0] + 0.25 * c)) + '" y2="' + r1(p.sy(q0[1] + 0.25 * sn)) + '"/>';
    XOR_PTS.forEach((pt, n) => { s += '<circle class="' + (XOR_Y[n] ? 'fc' : 'fi') + '" stroke="var(--bg)" stroke-width="2" cx="' + r1(p.sx(pt[0])) + '" cy="' + r1(p.sy(pt[1])) + '" r="11"/>' + T(p.sx(pt[0]), p.sy(pt[1]) - 16, 'tm mono', '(' + pt[0] + ',' + pt[1] + ')', 'middle'); });
    s += T(p.sx(1.6) - 4, p.sy(-0.45), 'tm', 'x₁ →', 'end') + T(p.m.l + 4, 20, 'tm', 'x₂ ↑');
    $('xorSvg').setAttribute('viewBox', '0 0 ' + side + ' ' + side); $('xorSvg').style.maxWidth = side + 'px';
    $('xorSvg').innerHTML = s;
    const r = lineScore(ang, off), best = Math.max(r.correct, 4 - r.correct);
    if (brute === null) brute = xorBrute();
    $('xorRead').innerHTML = '<div><b class="' + (best === 4 ? 't' : 'c') + '">' + best + ' of 4</b>correct with this line</div><div><b>' + brute + ' of 4</b>best any line can reach (checked over every angle and offset)</div>';
  };
  bindSl(['xorAng', 'xorOff'], draw);
  watch('xorHost', draw);
}

/* ---------- ReLU network that solves XOR ---------- */
{
  let relu = true;
  const draw = () => {
    const rows = xorTable(relu);
    $('xorHH').textContent = relu ? 'h = ReLU(z)' : 'h = z (no bend)';
    $('xorTbl').innerHTML = rows.map((r) => '<tr><td data-l="x" class="m">(' + r.x.join(', ') + ')</td><td data-l="z" class="m">(' + r.z.map(fmt).join(', ') + ')</td><td data-l="h" class="m">(' + r.h.map(fmt).join(', ') + ')</td><td data-l="ŷ" class="m">' + fmt(r.yhat) + '</td><td data-l="label" class="m">' + r.label + '</td></tr>').join('');
    const W = cwOf('hidHost'), H = Math.round(Math.min(300, W * 0.8)), p = plot(W, H, [-0.5, 2.5], [-1.5, 1.5], { l: 36, r: 12, t: 12, b: 28 });
    let s = axesStr(p, [0, 1, 2], [-1, 0, 1]);
    s += T(p.W - p.m.r, p.H - 4, 'tm', 'h₁ →', 'end') + T(4, 14, 'tm', 'h₂ ↑');
    const seen = {};
    rows.forEach((r) => {
      const key = r.h.join(','); seen[key] = (seen[key] || 0) + 1;
      const off = (seen[key] - 1) * 14;
      s += '<circle class="' + (r.label ? 'fc' : 'fi') + '" stroke="var(--bg)" stroke-width="2" cx="' + r1(p.sx(r.h[0]) + (seen[key] - 1) * 5) + '" cy="' + r1(p.sy(r.h[1])) + '" r="' + (11 - (seen[key] - 1) * 3) + '"/>' + T(p.sx(r.h[0]), p.sy(r.h[1]) - 17 - off, 'tm mono', '(' + r.x.join(',') + ')', 'middle');
    });
    $('hidSvg').setAttribute('viewBox', '0 0 ' + W + ' ' + H); $('hidSvg').style.height = H + 'px';
    $('hidSvg').innerHTML = s;
    const ok = oneThreshold(rows);
    $('xorVerdict').innerHTML = ok ? '<span class="good">One threshold on ŷ now separates the classes:</span> the "late" points give ŷ = ' + fmt(rows[1].yhat) + ', the "on time" points give ' + fmt(rows[0].yhat) + ' and ' + fmt(rows[3].yhat) + '.' :
      '<span class="bad">No threshold on ŷ separates the classes:</span> the outputs are ' + rows.map((r) => fmt(r.yhat)).join(', ') + ' and the "late" ones (labels 1) sit in the middle of the "on time" ones.';
  };
  const setR = (v) => { relu = v; $('xorReluBtn').className = v ? 'on' : ''; $('xorLinBtn').className = v ? '' : 'on'; draw(); };
  onClick('xorReluBtn', () => setR(true)); onClick('xorLinBtn', () => setR(false));
  watch('hidHost', draw);
}

/* ---------- random stacks and training ---------- */
{
  const run = () => {
    const d = +$('rnDepth').value, w = +$('rnWidth').value, seed = 1000 + d * 20 + w;
    const lin = linStackTrials(seed, d, w, 300, 'id'), rel = linStackTrials(seed, d, w, 300, 'relu');
    let s = '';
    [2, 3, 4].forEach((a) => {
      s += '<div class="bar"><span>no bend, ' + a + ' of 4</span><i class="c" style="width:' + (lin[a] / 3) + '%"></i><em>' + lin[a] + '</em></div>';
      s += '<div class="bar"><span>ReLU, ' + a + ' of 4</span><i style="width:' + (rel[a] / 3) + '%"></i><em>' + rel[a] + '</em></div>';
    });
    $('rnBars').innerHTML = s + '<p class="note">Counts out of 300 random networks, best accuracy over any threshold and either orientation. With no bend the 4-of-4 row is always 0. With one layer (depth 1) there is no hidden layer, so ReLU has nothing to act on.</p>';
  };
  bindSl(['rnDepth', 'rnWidth'], () => {});
  onClick('rnGo', run);
  run();
}
{
  let curves = null;
  const draw = () => {
    if (!curves) return;
    const fin = (c) => !!c && Number.isFinite(c[c.length - 1]);
    const show = (c) => (fin(c) ? sci(c[c.length - 1]) : 'diverged');
    if (!fin(curves.lin) || !fin(curves.rel)) {
      $('trSvg').innerHTML = ''; $('trSvg').style.height = '0px';
      $('trRead').innerHTML = '<div><b class="c">' + show(curves.lin) + '</b>final loss, no bend</div><div><b class="t">' + show(curves.rel) + '</b>final loss, ReLU</div>';
      return;
    }
    const W = cwOf('trHost'), H = Math.round(Math.min(300, W * 0.6));
    const ymax = Math.max(0.01, Math.max(curves.lin[0], curves.rel[0])) * 1.05;
    const n = curves.lin.length - 1, p = plot(W, H, [0, n], [0, ymax], { l: 50, r: 12, t: 12, b: 28 });
    const path = (c) => { let d = ''; const step = Math.max(1, Math.floor(n / 240)); for (let e = 0; e <= n; e += step) d += (e ? 'L' : 'M') + r1(p.sx(e)) + ' ' + r1(p.sy(c[e])) + ' '; return d; };
    let s = axesStr(p, [0, Math.round(n / 2), n], [0, r1(ymax / 2 * 1000) / 1000, r1(ymax * 1000) / 1000].map((v) => Math.round(v * 1000) / 1000));
    s += '<path class="ln sc" d="' + path(curves.lin) + '"/><path class="ln si" d="' + path(curves.rel) + '"/>';
    s += '<line class="mk" x1="' + p.m.l + '" x2="' + (W - p.m.r) + '" y1="' + r1(p.sy(0.125)) + '" y2="' + r1(p.sy(0.125)) + '"/>' + T(W - p.m.r - 4, p.sy(0.125) - 5, 'tm', 'loss 0.125', 'end');
    s += T(p.m.l + 6, p.m.t + 12, 'tc', 'no bend') + T(p.m.l + 70, p.m.t + 12, 'tt', 'ReLU');
    $('trSvg').setAttribute('viewBox', '0 0 ' + W + ' ' + H); $('trSvg').style.height = H + 'px';
    $('trSvg').innerHTML = s;
    $('trRead').innerHTML = '<div><b class="c">' + show(curves.lin) + '</b>final loss, no bend</div><div><b class="t">' + show(curves.rel) + '</b>final loss, ReLU</div>';
  };
  const run = () => {
    const ep = +$('trEp').value, w = +$('trW').value, d = +$('trD').value;
    curves = { lin: trainXorBest('id', 2, ep, 0.02, w, d, 6), rel: trainXorBest('relu', 2, ep, 0.02, w, d, 6) };
    draw();
  };
  bindSl(['trEp', 'trW', 'trD'], () => {});
  onClick('trGo', run);
  watch('trHost', draw);
  run();
}

/* ---------- activations ---------- */
{
  const KEYS = ['step', 'sigmoid', 'tanh', 'relu', 'leaky'];
  const FORM = { step: '1 if x > 0 else 0', sigmoid: '1 / (1 + e⁻ˣ)', tanh: '(eˣ − e⁻ˣ) / (eˣ + e⁻ˣ)', relu: 'max(0, x)', leaky: 'x if x > 0 else 0.1x' };
  const VERD = { step: 'Slope is 0 everywhere: no learning signal', sigmoid: 'Slope at most 0.25, nearly 0 for large |x|', tanh: 'Slope at most 1, nearly 0 for large |x|', relu: 'Slope 1 for x > 0; cheap; can die', leaky: 'Like ReLU, never fully silent' };
  const FR = { step: [-0.2, 1.2], sigmoid: [-0.1, 1.1], tanh: [-1.2, 1.2], relu: [-1, 6], leaky: [-1, 6] };
  const DR = { step: [-0.2, 1.2], sigmoid: [-0.05, 0.4], tanh: [-0.1, 1.2], relu: [-0.2, 1.2], leaky: [-0.2, 1.2] };
  let cur = 'relu';
  const tabs = $('actTabs');
  tabs.innerHTML = KEYS.map((k) => '<button type="button" data-k="' + k + '" class="' + (k === cur ? 'on' : '') + '">' + ACTS[k].name + '</button>').join('');
  const chart = (svgId, hostId, fn, yr, label, x) => {
    const W = cwOf(hostId), H = Math.round(Math.min(260, W * 0.7)), p = plot(W, H, [-6, 6], yr, { l: 40, r: 12, t: 18, b: 26 });
    const yt = [yr[0], 0, yr[1]].map((v) => Math.round(v * 10) / 10).filter((v, i, a) => a.indexOf(v) === i);
    let s = axesStr(p, [-6, -3, 0, 3, 6], yt) + T(p.m.l + 4, 12, 'lab', label);
    s += '<path class="ln st" d="' + pathStr(p, fn, -6, 6, 240) + '"/>';
    s += '<line class="mk" x1="' + r1(p.sx(x)) + '" x2="' + r1(p.sx(x)) + '" y1="' + p.m.t + '" y2="' + (H - p.m.b) + '"/>';
    s += '<circle class="fc" stroke="var(--bg)" stroke-width="2" cx="' + r1(p.sx(x)) + '" cy="' + r1(p.sy(fn(x))) + '" r="6"/>';
    $(svgId).setAttribute('viewBox', '0 0 ' + W + ' ' + H); $(svgId).style.height = H + 'px';
    $(svgId).innerHTML = s;
  };
  const draw = () => {
    const x = +$('actX').value, a = ACTS[cur];
    chart('actFSvg', 'actFHost', a.f, FR[cur], a.name + ': f(x)', x);
    chart('actDSvg', 'actDHost', a.d, DR[cur], a.name + ': slope f′(x)', x);
    $('actTbl').innerHTML = KEYS.map((k) => '<tr><td data-l="Activation">' + (k === cur ? '<b>' + ACTS[k].name + '</b>' : ACTS[k].name) + '</td><td data-l="Formula" class="m">' + esc(FORM[k]) + '</td><td data-l="f(x)" class="n m">' + sci(ACTS[k].f(x)) + '</td><td data-l="f′(x)" class="n m">' + sci(ACTS[k].d(x)) + '</td><td data-l="Verdict">' + VERD[k] + '</td></tr>').join('');
  };
  tabs.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    cur = b.getAttribute('data-k');
    tabs.querySelectorAll('button').forEach((q) => { q.className = q === b ? 'on' : ''; });
    draw();
  });
  bindSl(['actX'], draw);
  watch('actFHost', draw);
  watch('actDHost', draw);
  const best = { step: 0, sigmoid: 0.25, tanh: 1, relu: 1, leaky: 1 };
  $('actDeep').innerHTML = KEYS.map((k) => '<tr><td data-l="Activation">' + ACTS[k].name + (k === 'tanh' ? ' (1 only at x = 0; ' + fmt(ACTS.tanh.d(2), 3) + ' at x = 2)' : k === 'sigmoid' ? ' (0.25 only at x = 0)' : '') + '</td><td data-l="Best slope" class="n m">' + best[k] + '</td><td data-l="Best slope¹⁰" class="n m">' + sci(Math.pow(best[k], 10)) + '</td></tr>').join('');
  // dead ReLU
  const dz = () => {
    const w = +$('dzW').value, b = +$('dzB').value, xs = [-2, -1, 0, 1, 2];
    const zs = xs.map((x) => w * x + b), on = zs.filter((z) => z > 0).length;
    $('dzGrid').innerHTML = zs.map((z) => '<span class="' + (z > 0 ? 'cl' : 'cn') + '">z=' + fmt(z) + '</span>').join('') + zs.map((z) => '<span class="' + (z > 0 ? 'cl' : 'cc') + '">gate ' + (z > 0 ? 1 : 0) + '</span>').join('');
    $('dzNote').innerHTML = 'Inputs x = −2, −1, 0, 1, 2 give z = w·x + b. ' + (on === 0 ? '<span class="bad">All five gates are closed: this unit is dead.</span> Its gradient for w and b is exactly 0 on every input, so gradient descent cannot move them (while the layers upstream stay fixed, the inputs and the gates stay the same).' : '<span class="good">' + on + ' of 5 gates open.</span> Open gates pass gradient to w and b.');
  };
  bindSl(['dzW', 'dzB'], dz); dz();
}

/* ---------- forward pass by hand ---------- */
const FS = { x: [3, 1], W1: [[1, -2], [-1, 1]], b1: [0, 1], W2: [2, -1], b2: 2, y: 1 };
{
  const draw = () => { const tr = trace(FS); $('fwdOut').innerHTML = stepsHtml(tr.T.slice(0, 4)) + '<p class="note">Shapes: x 2×1, W₁ 2×2, b₁ 2×1, z 2×1, h 2×1, W₂ 1×2, ŷ 1×1.</p>'; };
  buildEditor('fwdEd', FS, draw);
  draw();
}

/* ---------- slopes, chains, branches ---------- */
{
  const E = [1, 0.5, 0.1, 0.01, 0.001];
  const draw = () => {
    const x = +$('dvX').value, e = E[+$('dvE').value];
    $('dvEO').textContent = String(e);
    const df = (x + e) * (x + e) - x * x;
    $('dvRead').innerHTML = '<div><b>' + fmt(df, 6) + '</b>f(' + fmt(x) + ' + ' + e + ') − f(' + fmt(x) + ') = ' + fmt((x + e) * (x + e), 6) + ' − ' + fmt(x * x) + '</div><div><b class="t">' + fmt(df / e, 6) + '</b>change ÷ nudge</div><div><b class="c">' + fmt(2 * x) + '</b>exact slope 2x</div>';
  };
  $('dvX').addEventListener('input', () => { $('dvXO').textContent = fmt(+$('dvX').value); draw(); });
  $('dvE').addEventListener('input', draw);
  $('dvXO').textContent = fmt(+$('dvX').value); draw();
}
{
  const draw = () => {
    const x = +$('chX').value, u = 3 * x, v = u * u;
    let s = '<line class="e fw" x1="82" y1="70" x2="168" y2="70"/><line class="e fw" x1="262" y1="70" x2="348" y2="70"/>';
    [[50, 'x', x], [215, 'u', u], [380, 'v', v]].forEach((n) => { s += '<circle class="nd" cx="' + n[0] + '" cy="70" r="30"/>' + T(n[0], 66, 'tk', n[1], 'middle') + T(n[0], 82, 'tm mono', fmt(n[2]), 'middle'); });
    s += T(125, 54, 'wl tt mono', 'du/dx = 3', 'middle') + T(305, 54, 'wl tt mono', 'dv/du = 2u = ' + fmt(2 * u), 'middle');
    s += T(215, 124, 'tk', 'product = 3 · ' + fmt(2 * u) + ' = ' + fmt(18 * x), 'middle');
    $('chSvg').innerHTML = s;
    $('chRead').innerHTML = '<div><b>' + fmt(u) + '</b>u = 3x</div><div><b>' + fmt(v) + '</b>v = u²</div><div><b class="t">' + fmt(18 * x) + '</b>d v / d x</div>';
  };
  bindSl(['chX'], draw); draw();
}
{
  const draw = () => {
    const a = +$('brA').value, b = +$('brB').value, c = +$('brC').value, g = branchGrads(a, b, c);
    const P = { a: [50, 40], b: [50, 120], c: [50, 200], p: [190, 80], q: [190, 160], f: [350, 120] };
    const ln = (u, w, cls) => '<line class="e' + (cls ? ' ' + cls : '') + '" x1="' + P[u][0] + '" y1="' + P[u][1] + '" x2="' + P[w][0] + '" y2="' + P[w][1] + '"/>';
    let s = ln('a', 'p') + ln('c', 'q') + ln('b', 'p', 'fw') + ln('p', 'f', 'fw') + ln('b', 'q', 'bk') + ln('q', 'f', 'bk');
    [['a', a], ['b', b], ['c', c], ['p', g.p], ['q', g.q], ['f', g.f]].forEach((n) => { s += '<circle class="nd" cx="' + P[n[0]][0] + '" cy="' + P[n[0]][1] + '" r="24"/>' + T(P[n[0]][0], P[n[0]][1] - 2, 'tk', n[0], 'middle') + T(P[n[0]][0], P[n[0]][1] + 13, 'tm mono', fmt(n[1]), 'middle'); });
    s += T(120, 92, 'wl tt mono', '×1', 'middle') + T(278, 94, 'wl tt mono', '×q = ' + fmt(g.q), 'middle') + T(120, 140, 'wl tc mono', '×1', 'middle') + T(278, 150, 'wl tc mono', '×p = ' + fmt(g.p), 'middle');
    s += T(220, 224, 'tm', 'p = a + b,  q = b + c,  f = p·q', 'middle');
    $('brSvg').innerHTML = s;
    $('brRead').innerHTML = '<div><b class="t">' + fmt(g.q) + '</b>path 1 (through p)</div><div><b class="c">' + fmt(g.p) + '</b>path 2 (through q)</div><div><b>' + fmt(g.dfb) + '</b>∂f/∂b, the sum</div><div><b>' + fmt(g.dfa) + '</b>∂f/∂a (one path)</div><div><b>' + fmt(g.dfc) + '</b>∂f/∂c (one path)</div>';
  };
  bindSl(['brA', 'brB', 'brC'], draw); draw();
}

/* ---------- backprop: transpose lab, step-through ---------- */
const ST = { x: [3, 1], W1: [[1, -2], [-1, 1]], b1: [0, 1], W2: [2, -1], b2: 2, y: 1 };
let afterEdit = () => {};
const mat = (M) => M.map((r) => '[' + r.map(fmt).join(', ') + ']').join(' ; ');
{
  const draw = () => {
    const n = (id) => { const v = parseFloat($(id).value); return isFinite(v) ? v : 0; };
    const W = [[n('tpW11'), n('tpW12')], [n('tpW21'), n('tpW22')]], v = [n('tpV1'), n('tpV2')], g = [n('tpG1'), n('tpG2')];
    const dv1 = W[0][0] * g[0] + W[1][0] * g[1], dv2 = W[0][1] * g[0] + W[1][1] * g[1];
    const z = [W[0][0] * v[0] + W[0][1] * v[1], W[1][0] * v[0] + W[1][1] * v[1]];
    $('tpOut').innerHTML = '<p><b>Forward</b> <span class="note">z = Wv, shape 2×1</span></p><span class="eq">z₁ = ' + pn(W[0][0]) + '·' + pn(v[0]) + ' + ' + pn(W[0][1]) + '·' + pn(v[1]) + ' = ' + fmt(z[0]) + '\nz₂ = ' + pn(W[1][0]) + '·' + pn(v[0]) + ' + ' + pn(W[1][1]) + '·' + pn(v[1]) + ' = ' + fmt(z[1]) + '</span>' +
      '<p><b>∂L/∂v = Wᵀg</b> <span class="note">shape (2×2)ᵀ(2×1) = 2×1, same as v</span></p><span class="eq">∂L/∂v₁ = ' + pn(W[0][0]) + '·' + pn(g[0]) + ' + ' + pn(W[1][0]) + '·' + pn(g[1]) + ' = ' + fmt(dv1) + '\n∂L/∂v₂ = ' + pn(W[0][1]) + '·' + pn(g[0]) + ' + ' + pn(W[1][1]) + '·' + pn(g[1]) + ' = ' + fmt(dv2) + '</span>' +
      '<p><b>∂L/∂W = g vᵀ</b> <span class="note">shape (2×1)(1×2) = 2×2, same as W</span></p><span class="eq">' + mat([[g[0] * v[0], g[0] * v[1]], [g[1] * v[0], g[1] * v[1]]]) + '</span>';
  };
  ['tpW11', 'tpW12', 'tpW21', 'tpW22', 'tpV1', 'tpV2', 'tpG1', 'tpG2'].forEach((id) => $(id).addEventListener('input', draw));
  draw();
}
{
  const oneStep = (t, n) => '<p><b>' + (t.fwd ? 'Forward' : 'Backward') + ' ' + n + '. ' + esc(t.name) + '</b> <span class="note">shape: ' + esc(t.shape) + '</span></p><span class="eq">' + t.lines.map(esc).join('\n') + '</span>';
  const table = (g) => {
    const rows = [
      ['x', '2×1', vecs(ST.x), vecs(g.dx), '2×1'],
      ['W₁', '2×2', mat(ST.W1), mat(g.dW1), '2×2'],
      ['b₁', '2×1', vecs(ST.b1), vecs(g.db1), '2×1'],
      ['z', '2×1', vecs(g.z), vecs(g.dz), '2×1'],
      ['h', '2×1', vecs(g.h), vecs(g.dh), '2×1'],
      ['W₂', '1×2', vecs(ST.W2), vecs(g.dW2), '1×2'],
      ['b₂', '1×1', fmt(ST.b2), fmt(g.db2), '1×1'],
      ['ŷ', '1×1', fmt(g.yhat), fmt(g.delta), '1×1']
    ];
    return rows.map((r) => '<tr><td data-l="Variable">' + r[0] + '</td><td data-l="Shape" class="m">' + r[1] + '</td><td data-l="Value" class="m">' + r[2] + '</td><td data-l="Its gradient" class="m">' + r[3] + '</td><td data-l="Gradient shape" class="m">' + r[4] + '</td></tr>').join('');
  };
  let sp = null;
  const render = (k) => {
    const tr = trace(ST);
    $('bpSvg').innerHTML = netSVG(ST, tr.g, k);
    $('bpStepNo').textContent = 'Step ' + k + ' of 10';
    $('bpPanel').innerHTML = k === 0 ? '<p>Press Next. Steps 1 to 4 are the forward pass; steps 5 to 10 are the backward pass, one quantity at a time.</p>' : oneStep(tr.T[k - 1], tr.T[k - 1].fwd ? k : k - 4);
    $('bpAll').innerHTML = tr.T.map((t, i) => oneStep(t, t.fwd ? i + 1 : i - 3)).join('');
    $('bpTbl').innerHTML = table(tr.g);
  };
  sp = stepper({ back: 'bpBack', next: 'bpNext', play: 'bpPlay', reset: 'bpReset', render });
  buildEditor('bpEd', ST, () => { sp.render(); afterEdit(); });
}

/* ---------- sign intuition and finite differences ---------- */
{
  const list = paramList(), sel = $('sgP');
  sel.innerHTML = list.map((p, i) => '<option value="' + i + '">' + esc(p.name) + '</option>').join('');
  const draw = () => {
    const p = list[+sel.value], lr = +$('sgLr').value, e = Math.pow(10, -(+$('sgEps').value));
    $('sgEpsO').textContent = '10⁻' + $('sgEps').value;
    const g = bp2(ST), grad = gradP(g, p), v = getP(ST, p), fd = fdGrad(ST, p, e), nv = v - lr * grad;
    const dir = grad < 0 ? 'goes up' : grad > 0 ? 'goes down' : 'stays';
    const after = setP(cloneSt(ST), p, nv);
    $('sgRead').innerHTML = '<div><b>' + fmt(v) + '</b>' + p.name + ' now</div><div><b class="c">' + fmt(grad, 6) + '</b>backprop gradient</div><div><b class="t">' + fmt(fd, 6) + '</b>finite difference (e = ' + sci(e) + ')</div><div><b>' + dir + '</b>after w ← w − lr·grad</div><div><b>' + fmt(nv, 4) + '</b>new value</div>';
    const sv = solveB({ st: ST, p, lr });
    $('sgSteps').innerHTML = '<p><b>Backprop reading</b></p>' + sv.why.map((w) => '<p>' + esc(w) + '</p>').join('') + '<p><b>Update</b></p><span class="eq">' + p.name + ' ← ' + fmt(v) + ' − ' + fmt(lr) + '·' + pn(grad) + ' = ' + fmt(nv) + '</span><p><b>Finite-difference check</b></p><span class="eq">L(' + p.name + ' + e) − L(' + p.name + ' − e) over 2e, with e = ' + sci(e) + ', gives ' + fmt(fd, 6) + '\nBackprop gives ' + fmt(grad, 6) + '</span><p>Loss before the update: ' + fmt(loss2(ST), 4) + '. After: ' + fmt(loss2(after), 4) + '.</p>';
  };
  bindSl(['sgLr'], draw);
  $('sgEps').addEventListener('input', draw);
  sel.addEventListener('change', draw);
  const prev = afterEdit;
  afterEdit = () => { prev(); draw(); };
  draw();
  const commas = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  const nets = [['2 → 2 → 1 (this page)', paramCount(2, 2, 1)], ['3 → 4 → 1', paramCount(3, 4, 1)], ['3072 → 4000 → 10 (homework 2)', paramCount(3072, 4000, 10)]];
  $('sgCost').innerHTML = nets.map((n) => '<tr><td data-l="Network">' + n[0] + '</td><td data-l="Parameters P" class="n m">' + commas(n[1]) + '</td><td data-l="Finite differences" class="n m">' + commas(2 * n[1]) + ' forward passes</td><td data-l="Backprop" class="n m">1 forward + 1 backward</td></tr>').join('');
}

/* ---------- initialization ---------- */
{
  let mode = 'zeros', p = initState(mode, 3), steps = 0;
  const curLoss = () => { let l = 0; INIT_DATA.X.forEach((x, n) => { l += bp2({ x, W1: p.W1, b1: p.b1, W2: p.W2, b2: p.b2, y: INIT_DATA.Y[n] }).L / 4; }); return l; };
  const same = (a, b) => Math.abs(a - b) < 1e-9;
  const draw = () => {
    const f = (v) => fmt(v, 4);
    $('inTbl').innerHTML = [['W₁ row 1', f(p.W1[0][0]), f(p.W1[0][1])], ['W₁ row 2', f(p.W1[1][0]), f(p.W1[1][1])], ['b₁', f(p.b1[0]), f(p.b1[1])], ['W₂', f(p.W2[0]), f(p.W2[1])], ['b₂', f(p.b2), '—']]
      .map((r) => '<tr><td data-l="Parameter">' + r[0] + '</td><td data-l="Entry 1" class="n m">' + r[1] + '</td><td data-l="Entry 2" class="n m">' + r[2] + '</td></tr>').join('');
    const L = curLoss();
    $('inRead').innerHTML = '<div><b>' + steps + '</b>steps trained</div><div><b class="c">' + fmt(L, 4) + '</b>average loss</div>';
    const ident = same(p.W1[0][0], p.W1[1][0]) && same(p.W1[0][1], p.W1[1][1]) && same(p.W2[0], p.W2[1]) && same(p.b1[0], p.b1[1]);
    let t;
    if (mode === 'zeros') {
      const only = [].concat(p.W1[0], p.W1[1], p.b1, p.W2).every((v) => v === 0);
      t = steps === 0 ? 'Every weight is 0. Press a Train button and watch which numbers move.' : only ? '<span class="bad">Only b₂ has moved.</span> Every weight and b₁ is still exactly 0, because h = 0 and W₂ = 0 block every gradient. The network can only predict one constant.' : 'Something other than b₂ moved.';
    } else if (mode === 'equal') {
      t = steps === 0 ? 'Both hidden units start identical. Press a Train button.' : ident ? '<span class="bad">The two hidden units are still identical</span> (row 1 equals row 2 in W₁, and the two W₂ entries are equal). Training moved them together, so the width is wasted, and the loss stalls because this target needs two different units. This is symmetry.' : 'The units have separated.';
    } else {
      t = steps === 0 ? 'Small random numbers give the two units different starting rows. Press a Train button.' : ident ? 'The units are identical (unexpected).' : '<span class="good">The two hidden units stay different</span> (row 1 differs from row 2), so each can learn its own feature, and the loss keeps falling.';
    }
    $('inExplain').innerHTML = t;
  };
  const reset = () => { p = initState(mode, 3); steps = 0; draw(); };
  const run = (n) => { for (let i = 0; i < n; i++) initStep(p, 0.05); steps += n; draw(); };
  const setMode = (m, id) => { mode = m; ['inZ', 'inE', 'inR'].forEach((q) => { $(q).className = q === id ? 'on' : ''; }); reset(); };
  onClick('inZ', () => setMode('zeros', 'inZ')); onClick('inE', () => setMode('equal', 'inE')); onClick('inR', () => setMode('random', 'inR'));
  onClick('inS1', () => run(1)); onClick('inS10', () => run(10)); onClick('inS200', () => run(200)); onClick('inRst', reset);
  draw();
  const sc = () => {
    const c = +$('scC').value, r = scaleSim(c, 10, 64);
    $('scRead').innerHTML = '<div><b class="' + (r < 0.1 ? 'c' : r > 10 ? 'c' : 't') + '">' + sci(r) + '</b>size at layer 10 ÷ size at input</div><div><b>' + sci(Math.pow(c, 10)) + '</b>c¹⁰ for comparison</div><div><b>' + (r < 0.1 ? 'vanishing' : r > 10 ? 'exploding' : 'about right') + '</b></div>';
  };
  bindSl(['scC'], sc); sc();
}

/* ---------- deep networks ---------- */
{
  const vg = () => {
    const a = +$('vgS').value, k = +$('vgK').value, v = Math.pow(a, k);
    $('vgRead').innerHTML = '<div><b class="c">' + sci(v) + '</b>' + fmt(a) + '<sup>' + k + '</sup>, gradient at layer 1</div><div><b>' + sci(1 / v) + '</b>how many times bigger the signal at the output is</div>';
    const rows = [['your a = ' + fmt(a), a], ['sigmoid best 0.25', 0.25], ['a = 0.5', 0.5], ['a = 0.9', 0.9], ['a = 1', 1]];
    $('vgBars').innerHTML = rows.map((r) => { const val = Math.pow(r[1], k), w = Math.max(1, Math.min(100, (Math.log10(Math.max(val, 1e-12)) + 12) / 12 * 100)); return '<div class="bar"><span>' + r[0] + '</span><i style="width:' + w + '%"></i><em>' + sci(val) + '</em></div>'; }).join('') + '<p class="note">Bar length is on a log scale from 10⁻¹² (empty) to 1 (full), after ' + k + ' layers.</p>';
  };
  bindSl(['vgS', 'vgK'], vg); vg();
  const draw = () => {
    const a = +$('dpA').value, K = +$('dpK').value, W = cwOf('dpHost'), H = Math.round(Math.min(300, W * 0.65));
    const LO = -12, HI = Math.max(2, Math.ceil(Math.log10(Math.max(1, Math.pow(1 + a, K))) + 1));
    const p = plot(W, H, [1, Math.max(2, K)], [LO, HI], { l: 52, r: 12, t: 12, b: 28 });
    const lg = (v) => Math.max(LO, Math.min(HI, Math.log10(Math.max(v, 1e-30))));
    let s = '';
    for (let e = LO; e <= HI; e += (HI - LO > 14 ? 4 : 2)) s += '<line class="ax" x1="' + p.m.l + '" y1="' + r1(p.sy(e)) + '" x2="' + (W - p.m.r) + '" y2="' + r1(p.sy(e)) + '"/>' + T(p.m.l - 6, p.sy(e) + 4, 'tm', '1e' + (e < 0 ? MINUS : '') + Math.abs(e), 'end');
    [1, Math.round(K / 2), K].forEach((k) => { s += T(p.sx(k), H - p.m.b + 16, 'tm', String(k), 'middle'); });
    let dpl = '', drs = '';
    for (let k = 1; k <= K; k++) { dpl += (k > 1 ? 'L' : 'M') + r1(p.sx(k)) + ' ' + r1(p.sy(lg(Math.abs(plainGrad(a, k))))) + ' '; drs += (k > 1 ? 'L' : 'M') + r1(p.sx(k)) + ' ' + r1(p.sy(lg(resGrad(a, k)))) + ' '; }
    s += '<path class="ln sc" d="' + dpl + '"/><path class="ln si" d="' + drs + '"/>';
    s += T(p.m.l + 6, p.m.t + 12, 'tc', 'plain |a|ᵏ') + T(p.m.l + 90, p.m.t + 12, 'tt', 'residual (1+a)ᵏ');
    $('dpSvg').setAttribute('viewBox', '0 0 ' + W + ' ' + H); $('dpSvg').style.height = H + 'px';
    $('dpSvg').innerHTML = s;
  };
  const info = () => {
    const a = +$('dpA').value, K = +$('dpK').value;
    $('dpRead').innerHTML = '<div><b class="c">' + sci(plainGrad(a, K)) + '</b>plain: a<sup>' + K + '</sup></div><div><b class="t">' + sci(resGrad(a, K)) + '</b>residual: (1 + a)<sup>' + K + '</sup></div>';
    const shown = Math.min(K, 5), terms = expansionTerms(a, K).slice(0, shown + 1);
    $('dpTblNote').textContent = 'Expanding (1 + a)^' + K + ': the m = 0 row is the identity path, always exactly 1. ' + (K > 5 ? 'Showing m = 0 to 5 of ' + K + '.' : 'All ' + (K + 1) + ' rows shown.');
    $('dpTbl').innerHTML = terms.map((t) => '<tr><td data-l="Terms with m factors of a">m = ' + t.m + '</td><td data-l="How many" class="n m">' + Math.round(t.count) + '</td><td data-l="Value" class="n m">' + sci(t.value) + '</td></tr>').join('');
  };
  bindSl(['dpA', 'dpK'], () => { info(); draw(); });
  info();
  watch('dpHost', draw);
}

/* ---------- copy buttons ---------- */
document.addEventListener('click', (e) => {
  const b = e.target.closest ? e.target.closest('[data-copy]') : null;
  if (!b) return;
  const src = document.getElementById(b.getAttribute('data-copy'));
  if (!src) return;
  const done = (msg) => { b.textContent = msg; setTimeout(() => { b.textContent = 'Copy'; }, 1500); };
  try {
    navigator.clipboard.writeText(src.textContent).then(() => done('Copied'), () => done('Select and copy by hand'));
  } catch (err) { done('Select and copy by hand'); }
});

/* ---------- drills ---------- */
{
  const mk = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };
  const freshSeed = () => ((Date.now() ^ Math.floor(Math.random() * 4294967296)) >>> 0);
  // generic drill: cfg = { host, gen, problemHtml, fields(prob) -> [{id,label,kind,value}], solutionHtml(prob), tol }
  function drill(cfg) {
    const host = $(cfg.host);
    host.innerHTML = '';
    const prob = mk('div'), flds = mk('div', 'flds'), row = mk('div', 'row'), res = mk('p', 'res'), sol = mk('div', 'sol tight');
    const bNew = mk('button', '', 'New problem'), bChk = mk('button', '', 'Check');
    bNew.type = 'button'; bChk.type = 'button';
    row.appendChild(bNew); row.appendChild(bChk);
    res.setAttribute('aria-live', 'polite');
    host.appendChild(prob); host.appendChild(flds); host.appendChild(row); host.appendChild(res); host.appendChild(sol);
    let cur = null, fields = [];
    const fresh = () => {
      cur = cfg.gen(rng32(freshSeed()));
      prob.innerHTML = cfg.problemHtml(cur);
      flds.innerHTML = ''; res.textContent = ''; res.className = 'res'; sol.innerHTML = ''; sol.hidden = true;
      fields = cfg.fields(cur);
      fields.forEach((f) => {
        const lab = mk('label', 'fld'), sp = mk('span', '', f.label);
        let inp;
        if (f.kind === 'select') {
          inp = mk('select');
          inp.innerHTML = '<option value="">choose</option><option value="up">goes up</option><option value="down">goes down</option><option value="stay">stays the same</option>';
        } else { inp = mk('input'); inp.type = 'text'; inp.setAttribute('inputmode', 'text'); inp.setAttribute('autocomplete', 'off'); inp.setAttribute('autocapitalize', 'off'); inp.spellcheck = false; inp.placeholder = 'number or fraction'; }
        inp.id = cfg.host + '_' + f.id;
        lab.setAttribute('for', inp.id);
        lab.appendChild(sp); lab.appendChild(inp); flds.appendChild(lab);
        f.el = inp;
      });
    };
    const check = () => {
      let right = 0, blank = 0;
      fields.forEach((f) => {
        let ok;
        if (f.kind === 'select') { ok = f.el.value === f.value; if (!f.el.value) blank++; }
        else { const v = parseNum(f.el.value); ok = cfg.rel ? nearRel(v, f.value, cfg.rel) : near(v, f.value, cfg.tol || 0.005); if (f.el.value.trim() === '') blank++; }
        f.el.className = ok ? 'ok' : 'no';
        f.el.setAttribute('aria-invalid', ok ? 'false' : 'true');
        if (ok) right++;
      });
      res.textContent = right + ' of ' + fields.length + ' correct' + (blank ? ' (' + blank + ' blank)' : '') + '. The worked solution is below.';
      res.className = 'res ' + (right === fields.length ? 'good' : 'bad');
      sol.hidden = false;
      sol.innerHTML = cfg.solutionHtml(cur);
    };
    bNew.addEventListener('click', fresh);
    bChk.addEventListener('click', check);
    fresh();
  }
  const eqs = (arr) => '<span class="eq">' + arr.map(esc).join('\n') + '</span>';

  drill({
    host: 'dA',
    gen: (r) => genA(r),
    problemHtml: (pr) => {
      const s = pr.st;
      return '<span class="eq">' + esc('x  = ' + vecs(s.x) + '\nW₁ = ' + mat(s.W1) + '   (rows)\nb₁ = ' + vecs(s.b1) + '\nW₂ = ' + vecs(s.W2) + '   (1×2)\nb₂ = ' + fmt(s.b2) + '\ny  = ' + fmt(s.y)) + '</span>';
    },
    fields: (pr) => { const g = solveA(pr).ans; return ANS_A.map((a) => ({ id: a[0], label: a[1], value: a[2](g) })); },
    solutionHtml: (pr) => { const sv = solveA(pr); return stepsHtml(sv.steps.map((t, i) => ({ name: (t.fwd ? 'Forward: ' : 'Backward: ') + t.name, shape: t.shape, lines: t.lines }))); },
    tol: 0.005
  });
  drill({
    host: 'dB',
    gen: (r) => genB(r),
    problemHtml: (pr) => { const s = pr.st; return '<span class="eq">' + esc('x  = ' + vecs(s.x) + '\nW₁ = ' + mat(s.W1) + '   (rows)\nb₁ = ' + vecs(s.b1) + '\nW₂ = ' + vecs(s.W2) + '\nb₂ = ' + fmt(s.b2) + '\ny  = ' + fmt(s.y)) + '</span><p>Parameter: <b>' + esc(pr.p.name) + '</b>, learning rate <b>' + fmt(pr.lr) + '</b>. After one step w ← w − lr·∂L/∂w, does it go up, down, or stay?</p>'; },
    fields: (pr) => { const sv = solveB(pr); return [{ id: 'dir', label: 'direction', kind: 'select', value: sv.dir }, { id: 'val', label: 'new value of ' + pr.p.name, value: sv.newVal }]; },
    solutionHtml: (pr) => { const sv = solveB(pr); return sv.why.map((w) => '<p>' + esc(w) + '</p>').join('') + '<p>Update: ' + esc(pr.p.name) + ' ← ' + fmt(getP(pr.st, pr.p)) + ' − ' + fmt(pr.lr) + '·' + pn(sv.grad) + ' = ' + fmt(sv.newVal) + ', so it <b>' + (sv.dir === 'up' ? 'goes up' : sv.dir === 'down' ? 'goes down' : 'stays the same') + '</b>.</p>'; },
    tol: 0.005
  });
  drill({
    host: 'dC',
    gen: (r) => genC(r),
    problemHtml: (pr) => '<p>Layer slopes (first layer to last): <b>' + pr.a.map(fmt).join(', ') + '</b>. The gradient arriving at the output end is 1. What reaches the first layer?</p>',
    fields: (pr) => { const sv = solveC(pr); return [{ id: 'plain', label: 'plain stack', value: sv.plain }, { id: 'res', label: 'residual stack', value: sv.res }]; },
    solutionHtml: (pr) => solveC(pr).steps.map((t) => '<p>' + esc(t) + '</p>').join(''),
    rel: 0.01
  });
}

}
}
