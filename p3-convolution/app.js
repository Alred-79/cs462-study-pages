{
'use strict';
const isDoc = typeof document !== 'undefined';

/* ================= pure math (no DOM) ================= */
const outSize = (n, k, p, s) => { const span = n + 2 * p - k; return span < 0 ? 0 : Math.floor(span / s) + 1; };
const zeros2 = (h, w, v = 0) => Array.from({ length: h }, () => Array(w).fill(v));
const padMat = (X, p) => {
  const H = X.length, W = X[0].length, P = zeros2(H + 2 * p, W + 2 * p);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) P[r + p][c + p] = X[r][c];
  return P;
};
const flip180 = K => K.map(r => r.slice().reverse()).reverse();
function cellTerms(X, K, s, p, i, j) {
  const P = padMat(X, p), kh = K.length, kw = K[0].length, terms = [];
  let sum = 0;
  for (let a = 0; a < kh; a++) for (let b = 0; b < kw; b++) {
    const r = i * s + a, c = j * s + b, x = P[r][c], w = K[a][b];
    terms.push({ r, c, x, w, prod: x * w }); sum += x * w;
  }
  return { terms, sum };
}
function xcorr(X, K, s = 1, p = 0, bias = 0) {
  const oh = outSize(X.length, K.length, p, s), ow = outSize(X[0].length, K[0].length, p, s);
  const Y = zeros2(oh, ow);
  for (let i = 0; i < oh; i++) for (let j = 0; j < ow; j++) Y[i][j] = cellTerms(X, K, s, p, i, j).sum + bias;
  return Y;
}
const relu2 = M => M.map(r => r.map(v => Math.max(0, v)));
const poolWindow = (X, k, s, i, j) => { const v = []; for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) v.push(X[i * s + a][j * s + b]); return v; };
const poolVal = (vals, mode) => mode === 'max' ? Math.max(...vals) : vals.reduce((a, b) => a + b, 0) / vals.length;
function pool2(X, k, s, mode) {
  const oh = outSize(X.length, k, 0, s), ow = outSize(X[0].length, k, 0, s), Y = zeros2(oh, ow);
  for (let i = 0; i < oh; i++) for (let j = 0; j < ow; j++) Y[i][j] = poolVal(poolWindow(X, k, s, i, j), mode);
  return Y;
}
const convParams = (k, cin, cout, bias = true) => k * k * cin * cout + (bias ? cout : 0);
const linearParams = (nin, nout, bias = true) => nin * nout + (bias ? nout : 0);
const neg = v => String(v).replace('-', '−');
const fmt = v => neg(Number.isInteger(v) ? v : Math.round(v * 100) / 100);
const fmtP = v => v < 0 ? '(' + fmt(v) + ')' : fmt(v);
const big = n => Math.round(n).toLocaleString('en-US');
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

/* one pixel of a 1x1 convolution: x is a column of C_in numbers, W is C_out rows of C_in */
function oneByOne(W, b, x) {
  return W.map((row, o) => {
    const prods = row.map((w, c) => w * x[c]);
    return { prods, sum: prods.reduce((a, v) => a + v, 0), out: prods.reduce((a, v) => a + v, 0) + (b ? b[o] : 0) };
  });
}

/* shape tracer: layers are plain objects; returns one row per layer */
function traceLayers(inp, layers, bias = true) {
  let cur = { h: inp.h, w: inp.w, c: inp.c, flat: null };
  let total = 0, ok = true;
  const rows = [{ label: 'Input', shape: shapeStr(cur), params: 0, total: 0, note: 'H×W×C as given', err: null, cur: { ...cur } }];
  if (!(inp.h >= 1 && inp.w >= 1 && inp.c >= 1)) { rows[0].err = 'input sizes must be at least 1'; return { rows, ok: false, total: 0 }; }
  for (const L of layers) {
    let row = { label: '', shape: '', params: 0, total, note: '', err: null };
    if (!ok) { row.label = layerName(L); row.err = 'not reached'; rows.push(row); continue; }
    row.label = layerName(L);
    if (L.t === 'conv' || L.t === 'conv1' || L.t === 'pool') {
      const k = L.t === 'conv1' ? 1 : L.k, s = L.t === 'conv1' ? 1 : L.s, p = L.t === 'conv' ? L.p : 0;
      if (cur.flat !== null) { row.err = 'needs a spatial H×W×C input, but the tensor is already flattened'; ok = false; }
      else if (!(k >= 1 && s >= 1 && p >= 0)) { row.err = 'kernel and stride must be at least 1'; ok = false; }
      else {
        const oh = outSize(cur.h, k, p, s), ow = outSize(cur.w, k, p, s);
        if (oh < 1 || ow < 1) { row.err = 'window ' + k + '×' + k + ' does not fit in the padded input (' + (cur.h + 2 * p) + '×' + (cur.w + 2 * p) + ')'; ok = false; }
        else {
          const c2 = L.t === 'pool' ? cur.c : L.cout;
          if (!(c2 >= 1)) { row.err = 'number of filters must be at least 1'; ok = false; }
          else {
            row.params = L.t === 'pool' ? 0 : convParams(k, cur.c, c2, bias);
            row.note = '⌊(' + cur.h + ' + ' + 2 * p + ' − ' + k + ') / ' + s + '⌋ + 1 = ' + oh + (oh !== ow ? ' (rows), ' + ow + ' (cols)' : '');
            if (L.t !== 'pool') row.note += '; params ' + k + '·' + k + '·' + cur.c + '·' + c2 + (bias ? ' + ' + c2 : '') + ' = ' + big(row.params);
            else row.note += '; channels stay ' + cur.c + '; no parameters';
            cur = { h: oh, w: ow, c: c2, flat: null };
          }
        }
      }
    } else if (L.t === 'relu') {
      row.note = 'max(0, v) on every number; shape unchanged; no parameters';
    } else if (L.t === 'flatten') {
      if (cur.flat !== null) row.note = 'already flat';
      else { const n = cur.h * cur.w * cur.c; row.note = cur.h + '·' + cur.w + '·' + cur.c + ' = ' + big(n) + ' numbers in one list'; cur = { h: 1, w: 1, c: 1, flat: n }; }
    } else if (L.t === 'linear') {
      if (cur.flat === null) { row.err = 'needs a flat input: add Flatten first'; ok = false; }
      else if (!(L.out >= 1)) { row.err = 'outputs must be at least 1'; ok = false; }
      else { row.params = linearParams(cur.flat, L.out, bias); row.note = 'params ' + big(cur.flat) + '·' + L.out + (bias ? ' + ' + L.out : '') + ' = ' + big(row.params); cur = { h: 1, w: 1, c: 1, flat: L.out }; }
    }
    if (ok) { total += row.params; row.total = total; row.shape = shapeStr(cur); row.cur = { ...cur }; }
    else row.total = total;
    rows.push(row);
  }
  return { rows, ok, total };
}
function shapeStr(c) { return c.flat !== null ? String(c.flat) : c.h + '×' + c.w + '×' + c.c; }
function layerName(L) {
  switch (L.t) {
    case 'conv': return 'Conv ' + L.cout + ' filters ' + L.k + '×' + L.k + ', stride ' + L.s + ', pad ' + L.p;
    case 'conv1': return '1×1 conv ' + L.cout + ' filters';
    case 'pool': return (L.mode === 'max' ? 'Max' : 'Average') + ' pool ' + L.k + '×' + L.k + ', stride ' + L.s;
    case 'relu': return 'ReLU';
    case 'flatten': return 'Flatten';
    case 'linear': return 'Linear to ' + L.out;
  }
  return '?';
}

/* ---------- drill generators and solvers (rng = function returning [0,1)) ---------- */
function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const ri = (rng, a, b) => a + Math.floor(rng() * (b - a + 1));
const pick = (rng, arr) => arr[Math.floor(rng() * arr.length)];

/* numbers that appear in the exam questions are never generated */
const NO_OUT = [[15, 3, 1, 2], [32, 5, 0, 1], [28, 2, 0, 2], [14, 3, 0, 1], [64, 3, 1, 1]];
const NO_ANS = [896, 4640, 4608, 4624, 544, 4096, 25088, 456];
const NO_PAR = [[3, 16, 32], [5, 3, 6], [3, 3, 32], [1, 128, 32], [5, 3, 10], [3, 10, 20]];

function genOutSize(rng) {
  for (;;) {
    const kind = rng() < 0.78 ? 'conv' : 'pool';
    let n = ri(rng, 6, 40), k, p, s;
    if (kind === 'conv') { k = pick(rng, [1, 2, 3, 3, 5, 5, 7]); p = pick(rng, [0, 0, 1, 1, 2, 3]); s = pick(rng, [1, 1, 2, 2, 3]); if (p >= k) continue; }
    else { k = pick(rng, [2, 2, 3]); p = 0; s = pick(rng, [k, k, 1, 2]); }
    if (n + 2 * p < k) continue;
    if (NO_OUT.some(t => t[0] === n && t[1] === k && t[2] === p && t[3] === s)) continue;
    return { kind, n, k, p, s };
  }
}
function solveOutSize(q) {
  const span = q.n + 2 * q.p - q.k, t = Math.floor(span / q.s), ans = t + 1, exact = span % q.s === 0;
  const steps = [
    'Formula: ⌊(n + 2p − k) / s⌋ + 1.',
    'Padded width: ' + q.n + ' + 2·' + q.p + ' = ' + (q.n + 2 * q.p) + '. Room for the window to start: ' + (q.n + 2 * q.p) + ' − ' + q.k + ' = ' + span + '.',
    'Starts are 0, ' + q.s + ', ' + 2 * q.s + ', … up to ' + span + ': ' + span + ' / ' + q.s + ' = ' + (exact ? span / q.s : fmt(Math.round(span / q.s * 100) / 100)) + (exact ? ' (exact)' : ', so floor to ' + t) + '.',
    'Count of positions = ' + t + ' + 1 = ' + ans + '.' + (exact ? '' : ' The last ' + (span - t * q.s) + ' cell(s) at the right edge are never covered.')
  ];
  return { answer: ans, steps };
}
function genParams(rng) {
  for (;;) {
    const k = pick(rng, [1, 1, 3, 3, 5, 7]), cin = pick(rng, [1, 2, 3, 4, 6, 8, 16, 32]), cout = pick(rng, [2, 3, 4, 6, 8, 10, 12, 16, 24, 32]), bias = rng() < 0.6;
    if (NO_PAR.some(t => t[0] === k && t[1] === cin && t[2] === cout)) continue;
    if ((cin === 16 && cout === 32) || (cin === 32 && cout === 16)) continue;
    if (NO_ANS.includes(k * k * cin * cout + (bias ? cout : 0))) continue;
    return { k, cin, cout, bias };
  }
}
function solveParams(q) {
  const per = q.k * q.k * q.cin, w = per * q.cout, ans = w + (q.bias ? q.cout : 0);
  return { answer: ans, steps: [
    'Weights in one filter = k·k·C_in = ' + q.k + '·' + q.k + '·' + q.cin + ' = ' + per + '.',
    'All filters: ' + per + ' · ' + q.cout + ' = ' + w + ' weights.',
    q.bias ? 'One bias per filter: + ' + q.cout + ' → ' + w + ' + ' + q.cout + ' = ' + ans + '.' : 'No bias, so nothing is added: ' + ans + '.'
  ] };
}
function genHand(rng) {
  for (;;) {
    const n = pick(rng, [4, 4, 5]), kk = pick(rng, [2, 3]), s = pick(rng, [1, 1, 2]), p = pick(rng, [0, 0, 1]), mode = rng() < 0.5 ? 'max' : 'avg';
    const oh = outSize(n, kk, p, s);
    if (oh < 2 || oh > 4) continue;
    const X = Array.from({ length: n }, () => Array.from({ length: n }, () => ri(rng, -2, 3)));
    const K = Array.from({ length: kk }, () => Array.from({ length: kk }, () => pick(rng, [-1, -1, 0, 1, 1, 2])));
    if (K.flat().filter(v => v !== 0).length < 2) continue;
    return { X, K, s, p, mode };
  }
}
function solveHand(q) {
  const Y = xcorr(q.X, q.K, q.s, q.p), R = relu2(Y), P = pool2(R, 2, 2, q.mode);
  const cells = [];
  for (let i = 0; i < Y.length; i++) for (let j = 0; j < Y[0].length; j++) {
    const t = cellTerms(q.X, q.K, q.s, q.p, i, j);
    cells.push({ i, j, expr: t.terms.map(u => fmtP(u.x) + '·' + fmtP(u.w)).join(' + '), sum: t.sum });
  }
  const pcells = [];
  for (let i = 0; i < P.length; i++) for (let j = 0; j < P[0].length; j++) {
    const v = poolWindow(R, 2, 2, i, j);
    pcells.push({ i, j, vals: v, val: P[i][j], txt: q.mode === 'max' ? 'max(' + v.map(fmt).join(', ') + ') = ' + fmt(P[i][j]) : '(' + v.map(fmt).join(' + ') + ') / 4 = ' + fmt(v.reduce((a, b) => a + b, 0)) + ' / 4 = ' + fmt(P[i][j]) });
  }
  return { Y, R, P, cells, pcells };
}
function genTrace(rng) {
  for (;;) {
    const h0 = pick(rng, [12, 14, 16, 18, 20, 24, 28, 30, 34, 36]), c0 = pick(rng, [1, 3]);
    if (h0 === 32 && c0 === 3) continue;
    const nl = ri(rng, 2, 3), layers = [];
    for (let i = 0; i < nl; i++) {
      const wantPool = i > 0 && layers[i - 1].t === 'conv' && rng() < 0.5;
      if (wantPool) layers.push({ t: 'pool', mode: 'max', k: 2, s: 2 });
      else layers.push({ t: 'conv', cout: pick(rng, [4, 6, 8, 12, 16]), k: pick(rng, [3, 5]), s: pick(rng, [1, 1, 2]), p: pick(rng, [0, 1, 2]) });
    }
    if (!layers.some(l => l.t === 'conv')) continue;
    const tr = traceLayers({ h: h0, w: h0, c: c0 }, layers, true);
    if (!tr.ok || tr.rows.some(r => r.cur && r.cur.h < 2)) continue;
    return { input: { h: h0, w: h0, c: c0 }, layers };
  }
}
function solveTrace(q) {
  const tr = traceLayers(q.input, q.layers, true);
  return { shapes: tr.rows.slice(1).map(r => r.shape), total: tr.total, rows: tr.rows };
}
function parseNum(str) {
  if (str === null || str === undefined) return NaN;
  let t = String(str).trim().replace(/−/g, '-').replace(/,/g, '');
  if (t === '') return NaN;
  const m = t.match(/^(-?\d+(?:\.\d+)?)\s*\/\s*(-?\d+(?:\.\d+)?)$/);
  if (m) return Number(m[1]) / Number(m[2]);
  return /^-?(\d+\.?\d*|\.\d+)$/.test(t) ? Number(t) : NaN;
}
function parseShape(str) {
  const m = String(str).replace(/×/g, 'x').match(/-?\d+/g);
  return m ? m.map(Number) : [];
}

/* ================= exports for node tests ================= */
const API = { outSize, padMat, flip180, cellTerms, xcorr, relu2, pool2, poolWindow, poolVal, convParams, linearParams, oneByOne, traceLayers, mulberry32,
  genOutSize, solveOutSize, genParams, solveParams, genHand, solveHand, genTrace, solveTrace, parseNum, parseShape, fmt };
if (typeof module !== 'undefined' && module.exports) module.exports = API;

if (isDoc) {
/* ================= DOM helpers ================= */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const byId = id => document.getElementById(id);
const reduceMotion = !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);
const rnd = Math.random;

function mx(rows, o = {}) {
  const cols = rows[0].length;
  let h = '<div class="mx ' + (o.cls || '') + '" style="grid-template-columns:repeat(' + cols + ',var(--cs))"' + (o.attrs || '') + '>';
  rows.forEach((row, r) => row.forEach((v, c) => {
    const d = o.cell ? o.cell(r, c, v) : {};
    h += '<span data-r="' + r + '" data-c="' + c + '"' + (d.cls ? ' class="' + d.cls + '"' : '') + (d.style ? ' style="' + d.style + '"' : '') + '>' + (d.text !== undefined ? d.text : fmt(v)) + '</span>';
  }));
  return h + '</div>';
}
const fig = (cap, html, id) => '<figure class="fg"' + (id ? ' id="' + id + '"' : '') + '><figcaption>' + cap + '</figcaption>' + html + '</figure>';
const BRIGHT = 'background:#e9e6d8;color:#222', DARK = 'background:#233033;color:#d8e2e0';
const divStyle = (v, max) => {
  if (v === 0 || max === 0) return '';
  const a = Math.round(15 + 70 * Math.abs(v) / max);
  return 'background:color-mix(in srgb,var(' + (v > 0 ? '--teal' : '--coral') + ') ' + a + '%,var(--card))';
};
function btn(label, attrs, on) { return '<button type="button" ' + attrs + (on ? ' class="on" aria-pressed="true"' : ' aria-pressed="false"') + '>' + label + '</button>'; }
function setOn(group, pred) { group.forEach(b => { const on = pred(b); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on ? 'true' : 'false'); }); }
function bindSlider(id, fn) {
  const el = byId(id), out = byId(id + 'O');
  const upd = () => { if (out) out.textContent = el.value; fn(+el.value); };
  el.addEventListener('input', upd); upd(); return el;
}

/* .stack tables need data-l labels; the page cannot run inline scripts */
$$('table.stack').forEach(t => { const heads = Array.from(t.rows[0].cells).map(c => c.textContent); $$('tbody tr', t).forEach(tr => Array.from(tr.cells).forEach((td, i) => { td.dataset.l = heads[i] || ''; })); });

/* copy buttons */
document.addEventListener('click', e => {
  const b = e.target.closest && e.target.closest('button[data-copy]'); if (!b) return;
  const src = byId(b.dataset.copy); if (!src) return;
  try { const pr = navigator.clipboard.writeText(src.textContent); if (pr && pr.catch) pr.catch(() => {}); } catch (err) { /* clipboard blocked */ }
  b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1600);
});

/* ================= cross-correlation widget (hero and section 3) ================= */
function xcorrWidget(root, cfg) {
  const st = { X: cfg.X.map(r => r.slice()), kI: 0, K: cfg.K, s: cfg.s || 1, p: cfg.p || 0, flip: false, idx: 0, seen: new Set([0]), timer: null };
  root.innerHTML =
    '<div class="xrow">' +
      fig('', '<div data-role="in"></div>').replace('<figcaption></figcaption>', '<figcaption data-role="cin"></figcaption>') +
      fig('', '<div data-role="k"></div>').replace('<figcaption></figcaption>', '<figcaption data-role="ck"></figcaption>') +
      fig('', '<div data-role="out"></div>').replace('<figcaption></figcaption>', '<figcaption data-role="cout"></figcaption>') +
    '</div><div class="xprod" data-role="prod" aria-live="polite"></div><div class="row" data-role="ctl"></div>' + (cfg.full ? '<div class="row" data-role="ctl2"></div><div class="row" data-role="ctl3"></div>' : '');
  const q = r => root.querySelector('[data-role=' + r + ']');
  const inEl = q('in'), kEl = q('k'), outEl = q('out'), prodEl = q('prod');
  q('ctl').innerHTML = '<button type="button" data-act="step">Step ▶</button><button type="button" data-act="back">◀ Back</button>' + (reduceMotion ? '' : '<button type="button" data-act="run">Run</button>') + '<button type="button" data-act="reset">Reset</button>';
  if (cfg.full) {
    q('ctl2').innerHTML = '<span class="note">Kernel</span>' + cfg.kernels.map((k, i) => btn(k.name, 'data-act="ker" data-i="' + i + '"', i === 0)).join('') +
      '<span class="note">Stride</span>' + [1, 2].map(v => btn(String(v), 'data-act="stride" data-v="' + v + '"', v === st.s)).join('') +
      '<span class="note">Padding</span>' + [0, 1].map(v => btn(String(v), 'data-act="pad" data-v="' + v + '"', v === st.p)).join('');
    q('ctl3').innerHTML = btn('Flip kernel (textbook convolution)', 'data-act="flip"', false) + '<button type="button" data-act="rand">New random input</button><button type="button" data-act="all">Fill every output cell</button>';
  }
  const geomK = () => st.flip ? flip180(st.K) : st.K;
  function total() { const K = geomK(); return outSize(st.X.length, K.length, st.p, st.s) * outSize(st.X[0].length, K[0].length, st.p, st.s); }
  function draw() {
    const K = geomK(), kh = K.length, kw = K[0].length, H = st.X.length, W = st.X[0].length, s = st.s, p = st.p;
    const oh = outSize(H, kh, p, s), ow = outSize(W, kw, p, s);
    if (st.idx >= oh * ow) { st.idx = 0; st.seen = new Set([0]); }
    const i = Math.floor(st.idx / ow), j = st.idx % ow, r0 = i * s, c0 = j * s;
    const P = padMat(st.X, p), Y = xcorr(st.X, K, s, p), t = cellTerms(st.X, K, s, p, i, j);
    inEl.innerHTML = mx(P, { cell: (r, c) => {
      const pd = r < p || c < p || r >= H + p || c >= W + p, win = r >= r0 && r < r0 + kh && c >= c0 && c < c0 + kw;
      return { cls: (pd ? 'pd ' : '') + (win ? 'win' : '') };
    } });
    inEl.className = 'drag';
    kEl.innerHTML = mx(K, { cls: 'sm k' });
    outEl.innerHTML = mx(Y, { cell: (r, c, v) => { const id = r * ow + c, seen = st.seen.has(id); return { cls: id === st.idx ? 'cur' : (seen ? 'done' : 'unk'), text: seen ? fmt(v) : '·' }; } });
    q('cin').textContent = 'Input X, ' + H + '×' + W + (p ? ', padded with zeros to ' + (H + 2 * p) + '×' + (W + 2 * p) : '');
    q('ck').textContent = 'Kernel W, ' + kh + '×' + kw + (st.flip ? ' (flipped)' : '');
    q('cout').textContent = 'Output Y, ' + oh + '×' + ow + ' (tap a cell)';
    let g = '<div class="pg" style="grid-template-columns:repeat(' + kw + ',minmax(0,1fr))">';
    t.terms.forEach(u => { g += '<div><i>' + fmt(u.x) + ' × ' + fmtP(u.w) + '</i><b>' + fmt(u.prod) + '</b></div>'; });
    g += '</div>';
    prodEl.innerHTML = '<p class="xl">Output cell (row ' + i + ', col ' + j + '): window on rows ' + r0 + '–' + (r0 + kh - 1) + ', columns ' + c0 + '–' + (c0 + kw - 1) + (p ? ' of the padded grid' : '') + '. Each box is <i>input × weight</i> over its product.</p>' + g +
      '<p class="xsum">Sum = ' + t.terms.map(u => fmtP(u.prod)).join(' + ') + ' = <b>' + fmt(t.sum) + '</b></p>' +
      '<p class="note">Size: ⌊(' + H + ' + ' + 2 * p + ' − ' + kh + ') / ' + s + '⌋ + 1 = ' + oh + ' per side.</p>';
    if (cfg.onDraw) cfg.onDraw({ i, j, oh, ow, sum: t.sum, n: t.terms.length, r0, c0, kh, kw });
  }
  function go(n) { const T = total(); st.idx = ((n % T) + T) % T; st.seen.add(st.idx); draw(); }
  function reset() { st.idx = 0; st.seen = new Set([0]); draw(); }
  function stopRun() { if (st.timer) { clearInterval(st.timer); st.timer = null; const b = root.querySelector('[data-act=run]'); if (b) { b.textContent = 'Run'; b.classList.remove('on'); } } }
  root.addEventListener('click', e => {
    const b = e.target.closest('button[data-act]');
    if (b) {
      const a = b.dataset.act;
      if (a === 'step') { stopRun(); go(st.idx + 1); }
      else if (a === 'back') { stopRun(); go(st.idx - 1); }
      else if (a === 'reset') { stopRun(); reset(); }
      else if (a === 'run') { if (st.timer) stopRun(); else { b.textContent = 'Pause'; b.classList.add('on'); st.timer = setInterval(() => go(st.idx + 1), 900); } }
      else if (a === 'ker') { st.K = cfg.kernels[+b.dataset.i].K; setOn($$('[data-act=ker]', root), x => x === b); reset(); }
      else if (a === 'stride') { st.s = +b.dataset.v; setOn($$('[data-act=stride]', root), x => x === b); reset(); }
      else if (a === 'pad') { st.p = +b.dataset.v; setOn($$('[data-act=pad]', root), x => x === b); reset(); }
      else if (a === 'flip') { st.flip = !st.flip; setOn([b], () => st.flip); reset(); }
      else if (a === 'rand') { st.X = st.X.map(r => r.map(() => Math.floor(rnd() * 4))); reset(); }
      else if (a === 'all') { for (let n = 0; n < total(); n++) st.seen.add(n); draw(); }
      return;
    }
    const oc = e.target.closest('[data-role=out] span[data-r]');
    if (oc) { stopRun(); const ow = outSize(st.X[0].length, geomK()[0].length, st.p, st.s); go(+oc.dataset.r * ow + +oc.dataset.c); }
  });
  /* drag the window across the input */
  let dragging = false;
  function moveTo(ev) {
    const t = document.elementFromPoint(ev.clientX, ev.clientY), cell = t && t.closest && t.closest('[data-role=in] span[data-r]');
    if (!cell) return;
    const K = geomK(), kh = K.length, kw = K[0].length, H = st.X.length, W = st.X[0].length;
    const oh = outSize(H, kh, st.p, st.s), ow = outSize(W, kw, st.p, st.s);
    const i = clamp(Math.round((+cell.dataset.r - Math.floor(kh / 2)) / st.s), 0, oh - 1), j = clamp(Math.round((+cell.dataset.c - Math.floor(kw / 2)) / st.s), 0, ow - 1);
    const n = i * ow + j; if (n !== st.idx) { stopRun(); go(n); }
  }
  inEl.addEventListener('pointerdown', e => { dragging = true; try { inEl.setPointerCapture(e.pointerId); } catch (err) { /* ok */ } moveTo(e); });
  inEl.addEventListener('pointermove', e => { if (dragging) moveTo(e); });
  const endDrag = () => { dragging = false; };
  inEl.addEventListener('pointerup', endDrag); inEl.addEventListener('pointercancel', endDrag);
  draw();
  return { reset };
}

/* hero */
const HERO_X = [[1, 2, 0, 1, 3], [0, 1, 3, 1, 0], [2, 0, 1, 2, 1], [1, 3, 0, 0, 2], [0, 1, 2, 1, 1]];
const HERO_K = [[1, 1, 0], [1, 0, -1], [0, -1, -1]];
xcorrWidget(byId('hx'), { X: HERO_X, K: HERO_K, onDraw: d => {
  byId('hl1').textContent = 'window at row ' + d.i + ', column ' + d.j;
  byId('hl2').textContent = d.n + ' products, one per cell';
  byId('hl3').textContent = 'sum = ' + fmt(d.sum);
  byId('hl4').textContent = 'Y[' + d.i + ', ' + d.j + '] = ' + fmt(d.sum);
} });

/* section 3 */
xcorrWidget(byId('sx'), { full: true, X: [[2, 0, 1, 3, 1], [1, 2, 0, 1, 0], [0, 3, 1, 2, 2], [1, 1, 2, 0, 1], [3, 0, 1, 1, 2]], K: HERO_K,
  kernels: [{ name: 'Emboss 3×3', K: HERO_K }, { name: 'Plus 3×3', K: [[0, 1, 0], [1, 1, 1], [0, 1, 0]] }, { name: 'Corner 2×2', K: [[1, 0], [0, -1]] }, { name: 'Sum 2×2', K: [[1, 1], [1, 1]] }, { name: 'Worked example 2×2', K: [[1, -1], [2, 0]] }] });

/* ================= section: picture as numbers ================= */
(function () {
  const PAL = { '.': [3, 6, 9], Y: [9, 8, 1], W: [8, 9, 9], K: [1, 1, 1], R: [9, 1, 1] };
  const ART = ['........', '.YYYYYY.', '.YWWYWW.', '.YWWYWW.', '.YYYYYY.', '.RRRRRR.', '.YKYYKY.', '........'];
  const PIX = ART.map(row => row.split('').map(ch => PAL[ch]));
  const root = byId('imgw'); let mode = 'rgb', sel = [2, 1];
  const lum = (r, g, b) => (0.299 * r + 0.587 * g + 0.114 * b) / 9;
  const col = (r, g, b) => 'rgb(' + r * 28 + ',' + g * 28 + ',' + b * 28 + ')';
  const txt = (r, g, b) => lum(r, g, b) > 0.55 ? '#111' : '#fff';
  function draw() {
    const gray = PIX.map(row => row.map(p => Math.round((p[0] + p[1] + p[2]) / 3)));
    const cur = (r, c) => (r === sel[0] && c === sel[1] ? 'cur2' : '');
    let h = '<div class="row">' + btn('Colour (RGB): 8×8×3', 'data-m="rgb"', mode === 'rgb') + btn('Grayscale: 8×8×1', 'data-m="gray"', mode === 'gray') + '</div><div class="xrow">';
    if (mode === 'gray') {
      h += fig('One channel: 8×8 = 64 numbers (0 dark, 9 bright)', mx(gray, { cell: (r, c, v) => ({ cls: cur(r, c), style: 'background:rgb(' + v * 28 + ',' + v * 28 + ',' + v * 28 + ');color:' + (v > 4 ? '#111' : '#fff') }) }));
    } else {
      h += fig('What you see: 8×8 pixels', mx(PIX, { cell: (r, c, v) => ({ cls: cur(r, c), style: 'background:' + col(v[0], v[1], v[2]) + ';color:' + txt(v[0], v[1], v[2]), text: '' }) }));
      ['Red', 'Green', 'Blue'].forEach((nm, ch) => {
        h += fig(nm + ' channel: 64 numbers', mx(PIX.map(row => row.map(p => p[ch])), { cls: 'sm', cell: (r, c, v) => ({ cls: cur(r, c), style: 'background:' + [col(v, 0, 0), col(0, v, 0), col(0, 0, v)][ch] + ';color:' + (v > 5 ? '#111' : '#fff') }) }));
      });
    }
    h += '</div>';
    const p = PIX[sel[0]][sel[1]];
    h += '<p class="xl" aria-live="polite">Pixel at row ' + sel[0] + ', column ' + sel[1] + ' (tap any pixel): ' + (mode === 'rgb' ? 'three numbers <b>[R, G, B] = [' + p.join(', ') + ']</b> mixed into one colour.' : 'one number, the plain average of its three colour numbers: (' + p.join(' + ') + ') / 3 = <b>' + Math.round((p[0] + p[1] + p[2]) / 3) + '</b>.') + '</p>';
    root.innerHTML = h;
  }
  root.addEventListener('click', e => {
    const b = e.target.closest('button[data-m]'); if (b) { mode = b.dataset.m; draw(); return; }
    const c = e.target.closest('span[data-r]'); if (c) { sel = [+c.dataset.r, +c.dataset.c]; draw(); }
  });
  draw();
})();

/* ================= section: why not fully connected ================= */
(function () {
  const root = byId('fcw'); let pos = 2;
  const N = 12, K3 = [1, 1, 1], WFC = [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
  root.innerHTML = '<label class="sl">Person is at<input type="range" id="fcPos" min="0" max="9" step="1" value="2"><output id="fcPosO">2</output></label><div id="fcOut"></div>';
  function draw() {
    const x = Array.from({ length: N }, (_, i) => (i >= pos && i < pos + 3 ? 1 : 0));
    const fcProds = x.map((v, i) => v * WFC[i]), fc = fcProds.reduce((a, b) => a + b, 0);
    const conv = xcorr([x], [K3]);
    const best = Math.max(...conv[0]);
    const cell = (v, o) => '<span class="' + (o || '') + '">' + v + '</span>';
    const row = (arr, cl) => '<div class="strip" style="grid-template-columns:repeat(' + arr.length + ',minmax(0,1fr))">' + arr.map((v, i) => cell(fmt(v), cl ? cl(i, v) : '')).join('') + '</div>';
    byId('fcOut').innerHTML =
      '<p class="note">Camera row of 12 pixels. 1 = a person is there, 0 = empty street. The person is 3 pixels wide.</p>' + row(x, (i, v) => v ? 'cur' : '') +
      '<p class="xl"><b>Fully connected neuron.</b> It was trained when the person stood at pixels 2–4, so its 12 weights are 1 on pixels 2–4 and 0 elsewhere:</p>' + row(WFC, (i, v) => v ? 'win' : '') +
      '<p class="xsum">Response = ' + fcProds.map(fmt).join(' + ') + ' = <b class="' + (fc === 3 ? 'good' : 'bad') + '">' + fc + '</b> ' + (fc === 3 ? '(full signal)' : fc === 0 ? '(blind: those weights never met a person here)' : '(partial)') + '</p>' +
      '<p class="xl"><b>Convolution, one shared kernel [1, 1, 1].</b> The same 3 weights are tried at all 10 positions:</p>' + row(conv[0], (i, v) => v === best ? 'cur' : '') +
      '<p class="xsum">Strongest response = <b class="good">' + best + '</b>, found at position ' + conv[0].indexOf(best) + ' wherever the person stands.</p>';
  }
  bindSlider('fcPos', v => { pos = v; draw(); });
})();

(function () {
  bindSlider('parSide', side => {
    const nin = side * side * 3, nout = side * side * 16, fc = nin * nout + nout, cv = 3 * 3 * 3 * 16 + 16;
    byId('parOut').innerHTML = '<div class="read"><div>Input numbers<b>' + big(nin) + '</b><span class="note">' + side + '×' + side + '×3</span></div><div>Output numbers<b>' + big(nout) + '</b><span class="note">' + side + '×' + side + '×16</span></div></div>' +
      '<div class="bars"><div class="bar"><span>Fully conn.</span><i class="c" style="width:100%"></i><em>' + big(fc) + '</em></div><div class="bar"><span>Conv 16 filters 3×3</span><i style="width:' + Math.max(0.3, 100 * cv / fc) + '%"></i><em>' + big(cv) + '</em></div></div>' +
      '<p class="xl">Fully connected: ' + big(nin) + ' · ' + big(nout) + ' + ' + big(nout) + ' = <b class="bad">' + big(fc) + '</b> parameters (about ' + (fc * 4 / 1e9).toFixed(1) + ' GB as 32-bit floats). Convolution: 3·3·3·16 + 16 = <b class="good">' + big(cv) + '</b>. Ratio: about ' + big(fc / cv) + ' to 1.</p>';
  });
})();

/* ================= section: filters ================= */
const PICS = {
  vert: { name: 'Vertical edge', f: (r, c) => (c >= 3 ? 1 : 0) },
  horiz: { name: 'Horizontal edge', f: (r, c) => (r >= 3 ? 1 : 0) },
  diag: { name: 'Diagonal edge', f: (r, c) => (c > r ? 1 : 0) },
  box: { name: 'Box', f: (r, c) => (r >= 1 && r <= 3 && c >= 1 && c <= 3 ? 1 : 0) }
};
const KERS = {
  v: { name: 'Vertical-edge kernel', K: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  h: { name: 'Horizontal-edge kernel', K: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] },
  d: { name: 'Diagonal-edge (Sobel)', K: [[0, 1, 2], [-1, 0, 1], [-2, -1, 0]] }
};
const picMat = key => Array.from({ length: 6 }, (_, r) => Array.from({ length: 6 }, (_, c) => PICS[key].f(r, c)));
const picCell = (r, c, v) => ({ style: v ? BRIGHT : DARK });
(function () {
  const root = byId('fw'); let pic = 'vert', ker = 'v', sel = [0, 1];
  root.innerHTML = '<div class="row"><span class="note">Picture</span>' + Object.keys(PICS).map(k => btn(PICS[k].name, 'data-pic="' + k + '"', k === pic)).join('') + '</div>' +
    '<div class="row"><span class="note">Kernel</span>' + Object.keys(KERS).map(k => btn(KERS[k].name, 'data-ker="' + k + '"', k === ker)).join('') + '</div><div class="xrow" id="fwv"></div><div id="fwd"></div>';
  function draw() {
    const X = picMat(pic), K = KERS[ker].K, Y = xcorr(X, K, 1, 0), mxv = Math.max(1, ...Y.flat().map(Math.abs));
    const win = new Set(); for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) win.add((sel[0] + a) + ',' + (sel[1] + b));
    byId('fwv').innerHTML =
      fig('Picture X, 6×6 (1 = bright, 0 = dark)', mx(X, { cell: (r, c, v) => ({ style: v ? BRIGHT : DARK, cls: win.has(r + ',' + c) ? 'win' : '' }) })) +
      fig('Kernel W, 3×3', mx(K, { cls: 'sm k' })) +
      fig('Output Y, 4×4 (teal positive, coral negative; tap a cell)', mx(Y, { cls: 'o', cell: (r, c, v) => ({ style: divStyle(v, mxv), cls: r === sel[0] && c === sel[1] ? 'cur' : '' }) }));
    const t = cellTerms(X, K, 1, 0, sel[0], sel[1]);
    byId('fwd').innerHTML = '<p class="xsum">Y[' + sel[0] + ', ' + sel[1] + '] = ' + t.terms.map(u => fmtP(u.x) + '·' + fmtP(u.w)).join(' + ') + ' = <b>' + fmt(t.sum) + '</b></p>' +
      '<p class="note">' + (Y.flat().every(v => v === 0) ? 'Every output is 0: this kernel is blind to this picture. A flat patch gives 0 because the kernel weights add to 0.' : 'Away from the edge the patch is flat (all 0 or all 1) and the weights add to 0, so the output is 0. Only windows that straddle the edge give a non-zero number.') + '</p>';
  }
  root.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (b && b.dataset.pic) { pic = b.dataset.pic; setOn($$('[data-pic]', root), x => x === b); }
    else if (b && b.dataset.ker) { ker = b.dataset.ker; setOn($$('[data-ker]', root), x => x === b); }
    else { const c = e.target.closest('#fwv .o span[data-r]'); if (!c) return; sel = [+c.dataset.r, +c.dataset.c]; }
    draw();
  });
  draw();
})();

/* ================= section: padding, stride and the size calculator ================= */
(function () {
  const root = byId('calcSvg'); const S = { n: 8, k: 3, p: 1, s: 2 };
  function svgBits() {
    const { n, k, p, s } = S, tot = n + 2 * p, oc = outSize(n, k, p, s), W = Math.max(280, root.clientWidth || 300);
    const cw = Math.min(34, (W - 8) / tot), h0 = 30, bh = 9, gap = 3;
    const lastEnd = oc > 0 ? (oc - 1) * s + k - 1 : -1;
    const cover = Array(tot).fill(0);
    for (let w = 0; w < oc; w++) for (let a = 0; a < k; a++) cover[w * s + a]++;
    const H = h0 + 6 + oc * (bh + gap) + 34 + 22;
    let g = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="Window positions along one row of ' + tot + ' padded cells: ' + oc + ' windows">';
    for (let i = 0; i < tot; i++) {
      const isPad = i < p || i >= n + p, left = i > lastEnd;
      g += '<rect x="' + (4 + i * cw) + '" y="2" width="' + (cw - 2) + '" height="' + h0 + '" rx="3" fill="' + (isPad ? 'none' : left ? 'var(--coralbg)' : 'var(--card)') + '" stroke="' + (left ? 'var(--coral)' : 'var(--mute)') + '" stroke-width="1.3"' + (isPad ? ' stroke-dasharray="3 2"' : '') + '/>';
      g += '<text x="' + (4 + i * cw + (cw - 2) / 2) + '" y="' + (2 + h0 / 2 + 5) + '" text-anchor="middle" font-size="' + Math.min(13, cw * 0.4) + '" fill="var(--ink)">' + (isPad ? '0' : i - p) + '</text>';
    }
    for (let w = 0; w < oc; w++) {
      const y = h0 + 8 + w * (bh + gap);
      g += '<rect x="' + (4 + w * s * cw) + '" y="' + y + '" width="' + (k * cw - 2) + '" height="' + bh + '" rx="2" fill="var(--teal)" opacity="' + (w % 2 ? 0.55 : 0.9) + '"/>';
    }
    const yc = h0 + 14 + oc * (bh + gap);
    g += '<text x="4" y="' + (yc + 2) + '" font-size="12" fill="var(--mute)">times each cell is used</text>';
    for (let i = 0; i < tot; i++) g += '<text x="' + (4 + i * cw + (cw - 2) / 2) + '" y="' + (yc + 22) + '" text-anchor="middle" font-size="' + Math.min(14, cw * 0.45) + '" font-weight="600" fill="' + (cover[i] === 0 ? 'var(--coral)' : 'var(--ink)') + '">' + cover[i] + '</text>';
    root.innerHTML = g + '</svg>';
    return { tot, oc, lastEnd, cover };
  }
  function draw() {
    const { n, k, p, s } = S, tot = n + 2 * p, span = tot - k, oc = outSize(n, k, p, s), ex = span >= 0 && span % s === 0;
    if (span < 0) { byId('calcSvg').innerHTML = ''; byId('calcOut').innerHTML = '<p class="warn">The kernel (' + k + ') is wider than the padded input (' + tot + '), so no window fits. Output size 0.</p>'; byId('calc2d').innerHTML = ''; return; }
    const info = svgBits();
    const left = tot - ((oc - 1) * s + k);
    byId('calcOut').innerHTML =
      '<p class="eq">⌊(n + 2p − k) / s⌋ + 1 = ⌊(' + n + ' + ' + 2 * p + ' − ' + k + ') / ' + s + '⌋ + 1 = ⌊' + span + ' / ' + s + '⌋ + 1 = ⌊' + fmt(Math.round(span / s * 100) / 100) + '⌋ + 1 = ' + Math.floor(span / s) + ' + 1 = ' + oc + '</p>' +
      '<p class="xl">Padded row has ' + tot + ' cells. The window’s left edge can start at 0, ' + s + ', ' + 2 * s + ', …, so the starts are ' + Array.from({ length: Math.min(oc, 8) }, (_, i) => i * s).join(', ') + (oc > 8 ? ', …' : '') + ' (' + oc + ' of them). ' +
      (ex ? 'The last window ends exactly at the last cell.' : '<b class="bad">' + span + ' / ' + s + ' is not whole, so we floor it.</b> The last window ends ' + left + ' cell' + (left > 1 ? 's' : '') + ' before the edge, and those cells (coral) are never read.') + '</p>' +
      '<p class="note">Output is ' + oc + '×' + oc + ' = ' + oc * oc + ' numbers per filter for a square input.</p>';
    // 2D marker grid of window origins
    const cs = 'min(22px,calc((100vw - 64px) / ' + tot + '))';
    let h = '<div class="mx tiny" style="--cs:' + cs + ';grid-template-columns:repeat(' + tot + ',var(--cs))">';
    for (let r = 0; r < tot; r++) for (let c = 0; c < tot; c++) {
      const pd = r < p || c < p || r >= n + p || c >= n + p, or = r % s === 0 && c % s === 0 && r / s < oc && c / s < oc;
      h += '<span class="' + (pd ? 'pd ' : '') + (or ? 'cur' : '') + '">' + (or ? '●' : '') + '</span>';
    }
    byId('calc2d').innerHTML = '<p class="note">Same thing in 2D: each dot is where one window’s top-left corner lands (' + oc + '×' + oc + ' dots). Dashed cells are zero padding.</p>' + h + '</div>';
  }
  const ids = [['calcN', 'n'], ['calcK', 'k'], ['calcP', 'p'], ['calcS', 's']];
  ids.forEach(([id, key]) => bindSlider(id, v => { S[key] = v; draw(); }));
  const ro = new ResizeObserver(function calcResize() { if (S) draw(); });
  ro.observe(root);
  // padding visual
  const pv = byId('padVis'); let pp = 1;
  const PX = [[3, 1, 2, 0], [1, 4, 1, 2], [0, 2, 5, 1], [2, 1, 0, 3]];
  function drawPad() {
    const P = padMat(PX, pp), kk = 3;
    pv.innerHTML = '<div class="row">' + [0, 1, 2].map(v => btn('Padding ' + v, 'data-pp="' + v + '"', v === pp)).join('') + '</div><div class="xrow">' +
      fig('Input 4×4 with ' + pp + ' ring' + (pp === 1 ? '' : 's') + ' of zeros → ' + (4 + 2 * pp) + '×' + (4 + 2 * pp), mx(P, { cell: (r, c) => ({ cls: (r < pp || c < pp || r >= 4 + pp || c >= 4 + pp) ? 'pd' : (r === pp && c === pp ? 'cur' : '') }) })) +
      '</div><p class="xl">With a 3×3 kernel and stride 1 the output is (4 + ' + 2 * pp + ' − 3) + 1 = <b>' + (4 + 2 * pp - kk + 1) + '</b> per side. ' + (pp === 1 ? 'That is the input size, so this is “same” padding. The top-left input cell (outlined) is now the centre of a window, instead of only the corner of one.' : pp === 0 ? 'The output shrinks, and a corner input cell is read by just one window.' : 'The output grows past the input, and the outer windows read mostly zeros.') + '</p>';
  }
  pv.addEventListener('click', e => { const b = e.target.closest('button[data-pp]'); if (b) { pp = +b.dataset.pp; drawPad(); } });
  drawPad();
})();

/* ================= section: channels ================= */
(function () {
  const root = byId('chSvg');
  function sheets(g, x, y, n, w, h, dx, dy, fill, stroke) {
    const m = Math.min(n, 8);
    for (let i = m - 1; i >= 0; i--) g.push('<rect x="' + (x + i * dx) + '" y="' + (y - i * dy) + '" width="' + w + '" height="' + h + '" rx="2" fill="' + fill + '" stroke="' + stroke + '" stroke-width="1.5"/>');
  }
  function draw() {
    const ci = +byId('chIn').value, co = +byId('chOut').value, k = +byId('chK').value, bias = byId('chBias').checked;
    const per = k * k * ci, w = per * co, tot = w + (bias ? co : 0);
    const g = [], dx = 9, dy = 9;
    const ksz = 14 + k * 5;
    sheets(g, 20, 120, ci, 90, 90, dx, dy, 'var(--card)', 'var(--ink)');
    g.push('<text x="20" y="150" font-size="14" fill="var(--ink)" font-weight="600">Input</text><text x="20" y="170" font-size="13" fill="var(--mute)">H×W×' + ci + '</text>');
    g.push('<text x="20" y="190" font-size="12" fill="var(--mute)">' + ci + ' sheet' + (ci > 1 ? 's' : '') + ' stacked</text>');
    sheets(g, 195, 110, ci, ksz, ksz, 9, 9, 'var(--tealbg)', 'var(--teal)');
    g.push('<text x="195" y="150" font-size="14" fill="var(--ink)" font-weight="600">ONE filter</text><text x="195" y="170" font-size="13" fill="var(--mute)">' + k + '×' + k + '×' + ci + ' = ' + per + ' weights</text>');
    g.push('<text x="330" y="100" font-size="26" fill="var(--ink)">→</text><text x="318" y="118" font-size="12" fill="var(--mute)">1 map</text>');
    sheets(g, 380, 120, co, 80, 80, dx, dy, 'var(--coralbg)', 'var(--coral)');
    g.push('<text x="380" y="150" font-size="14" fill="var(--ink)" font-weight="600">Output</text><text x="380" y="170" font-size="13" fill="var(--mute)">H\'×W\'×' + co + '</text>');
    g.push('<text x="380" y="190" font-size="12" fill="var(--mute)">one sheet per filter</text>');
    root.innerHTML = '<svg viewBox="0 0 520 200" width="100%" style="min-width:520px" role="img" aria-label="Input with ' + ci + ' channels, one filter of size ' + k + ' by ' + k + ' by ' + ci + ', output with ' + co + ' channels">' + g.join('') + '</svg>';
    byId('chRead').innerHTML = '<div class="read"><div>Weights in one filter<b>' + k + '·' + k + '·' + ci + ' = ' + per + '</b></div><div>× ' + co + ' filters<b>' + big(w) + '</b></div>' + (bias ? '<div>+ ' + co + ' biases<b class="t">' + big(tot) + '</b></div>' : '<div>no bias<b class="t">' + big(tot) + '</b></div>') + '</div>';
  }
  ['chIn', 'chOut', 'chK'].forEach(id => bindSlider(id, draw));
  byId('chBias').addEventListener('change', draw);
  draw();
})();

/* two-channel one-cell example */
(function () {
  const c1 = [[1, 0, 2], [3, 1, 0], [0, 2, 1]], c2 = [[2, 1, 0], [0, 3, 1], [1, 0, 2]], K1 = [[1, -1], [0, 2]], K2 = [[2, 0], [1, 1]], b = -1;
  const t1 = cellTerms(c1, K1, 1, 0, 0, 0), t2 = cellTerms(c2, K2, 1, 0, 0, 0), tot = t1.sum + t2.sum + b;
  const Y = [0, 1].map(i => [0, 1].map(j => xcorr(c1, K1)[i][j] + xcorr(c2, K2)[i][j] + b));
  const hl = (r, c) => (r < 2 && c < 2 ? 'win' : '');
  byId('chEx').innerHTML = '<div class="xrow">' + fig('Channel 1 of X', mx(c1, { cls: 'sm', cell: (r, c) => ({ cls: hl(r, c) }) })) + fig('Filter slice for channel 1', mx(K1, { cls: 'sm k' })) + fig('Channel 2 of X', mx(c2, { cls: 'sm', cell: (r, c) => ({ cls: hl(r, c) }) })) + fig('Filter slice for channel 2', mx(K2, { cls: 'sm k' })) + fig('Output map (ONE sheet)', mx(Y, { cls: 'sm', cell: (r, c) => ({ cls: r === 0 && c === 0 ? 'cur' : '' }) })) + '</div>' +
    '<p class="xsum">Channel 1: ' + t1.terms.map(u => fmtP(u.x) + '·' + fmtP(u.w)).join(' + ') + ' = <b>' + t1.sum + '</b></p>' +
    '<p class="xsum">Channel 2: ' + t2.terms.map(u => fmtP(u.x) + '·' + fmtP(u.w)).join(' + ') + ' = <b>' + t2.sum + '</b></p>' +
    '<p class="xsum">Add both, then the bias: ' + t1.sum + ' + ' + t2.sum + ' + (' + fmt(b) + ') = <b>' + tot + '</b>. That is the single number in the top-left of the output map.</p>';
})();

/* ================= section: bias ================= */
(function () {
  const M = [[3, -2, 0], [1, 4, -1], [-3, 2, 5]];
  bindSlider('bsB', b => {
    const Y = M.map(r => r.map(v => v + b)), mxv = 8;
    byId('bsOut').innerHTML = '<div class="xrow">' + fig('Sum map from the kernel', mx(M, { cls: 'sm', cell: (r, c, v) => ({ style: divStyle(v, mxv) }) })) + fig('Add bias b = ' + fmt(b) + ' to every cell', mx(Y, { cls: 'sm', cell: (r, c, v) => ({ style: divStyle(v, mxv) }) })) + '</div>' +
      '<p class="xl">Every cell moves by the same ' + fmt(b) + '. Cells at or below zero will be wiped by a following ReLU, so the bias sets how large the sum must be before a cell survives: here ' + Y.flat().filter(v => v > 0).length + ' of 9 cells stay positive.</p>';
  });
})();

/* ================= section: pooling ================= */
(function () {
  const X0 = [[1, 3, 2, 0, 4, 1], [4, 2, 1, 1, 0, 2], [0, 1, 5, 2, 3, 1], [2, 0, 3, 1, 1, 4], [3, 1, 0, 2, 2, 0], [1, 4, 2, 3, 1, 5]];
  const root = byId('pw'); const st = { X: X0, k: 2, s: 2, mode: 'max', idx: 0, seen: new Set([0]) };
  root.innerHTML = '<div class="row"><span class="note">Window</span>' + [2, 3].map(v => btn(v + '×' + v, 'data-pk="' + v + '"', v === 2)).join('') + '<span class="note">Stride</span>' + [1, 2, 3].map(v => btn(String(v), 'data-ps="' + v + '"', v === 2)).join('') + '<span class="note">Rule</span>' + btn('Max', 'data-pm="max"', true) + btn('Average', 'data-pm="avg"', false) + '</div>' +
    '<div class="row"><button type="button" data-pa="step">Step ▶</button><button type="button" data-pa="all">Fill all</button><button type="button" data-pa="new">New numbers</button><button type="button" data-pa="reset">Reset</button></div><div class="xrow" id="pwv"></div><div id="pwd" aria-live="polite"></div>';
  function draw() {
    const { k, s, mode } = st, oh = outSize(6, k, 0, s), n = oh * oh;
    if (st.idx >= n) { st.idx = 0; st.seen = new Set([0]); }
    const i = Math.floor(st.idx / oh), j = st.idx % oh, P = pool2(st.X, k, s, mode);
    byId('pwv').innerHTML = fig('Input, 6×6', mx(st.X, { cell: (r, c) => ({ cls: r >= i * s && r < i * s + k && c >= j * s && c < j * s + k ? 'win' : '' }) })) +
      fig('Output, ' + oh + '×' + oh + ' (tap a cell)', mx(P, { cls: 'o', cell: (r, c, v) => { const id = r * oh + c; return { cls: id === st.idx ? 'cur' : st.seen.has(id) ? 'done' : 'unk', text: st.seen.has(id) ? fmt(v) : '·' }; } }));
    const v = poolWindow(st.X, k, s, i, j), tot = v.reduce((a, b) => a + b, 0);
    byId('pwd').innerHTML = '<p class="xsum">Window at rows ' + i * s + '–' + (i * s + k - 1) + ', columns ' + j * s + '–' + (j * s + k - 1) + ': values ' + v.map(fmt).join(', ') + '. ' + (mode === 'max' ? 'Largest = <b>' + fmt(Math.max(...v)) + '</b>.' : 'Sum ' + fmt(tot) + ' / ' + v.length + ' = <b>' + fmt(tot / v.length) + '</b>.') + '</p>' +
      '<p class="note">Size: ⌊(6 − ' + k + ') / ' + s + '⌋ + 1 = ' + oh + ' per side. Parameters: <b>0</b>, because nothing is learned.' + (s < k ? ' Stride is smaller than the window, so windows overlap.' : '') + '</p>';
  }
  root.addEventListener('click', e => {
    const b = e.target.closest('button'); if (b) {
      if (b.dataset.pk) { st.k = +b.dataset.pk; st.s = st.k; setOn($$('[data-pk]', root), x => x === b); setOn($$('[data-ps]', root), x => +x.dataset.ps === st.s); st.idx = 0; st.seen = new Set([0]); }
      else if (b.dataset.ps) { st.s = +b.dataset.ps; setOn($$('[data-ps]', root), x => x === b); st.idx = 0; st.seen = new Set([0]); }
      else if (b.dataset.pm) { st.mode = b.dataset.pm; setOn($$('[data-pm]', root), x => x === b); }
      else if (b.dataset.pa === 'step') { const n = Math.pow(outSize(6, st.k, 0, st.s), 2); st.idx = (st.idx + 1) % n; st.seen.add(st.idx); }
      else if (b.dataset.pa === 'all') { const n = Math.pow(outSize(6, st.k, 0, st.s), 2); for (let q = 0; q < n; q++) st.seen.add(q); }
      else if (b.dataset.pa === 'new') { st.X = st.X.map(r => r.map(() => Math.floor(rnd() * 10))); st.idx = 0; st.seen = new Set([0]); }
      else if (b.dataset.pa === 'reset') { st.X = X0; st.idx = 0; st.seen = new Set([0]); }
      draw(); return;
    }
    const c = e.target.closest('#pwv .o span[data-r]'); if (c) { const oh = outSize(6, st.k, 0, st.s); st.idx = +c.dataset.r * oh + +c.dataset.c; st.seen.add(st.idx); draw(); }
  });
  draw();
})();

/* ================= section: conv -> ReLU -> pool pipeline ================= */
(function () {
  const X = [[0, 1, 3, 3, 1, 0], [1, 0, 3, 2, 0, 1], [0, 1, 3, 3, 1, 0], [1, 0, 2, 3, 0, 1], [0, 1, 3, 3, 1, 0], [1, 0, 3, 2, 1, 0]];
  const K = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]];
  const st = { b: 0, mode: 'max', sel: { stage: 'conv', i: 0, j: 0 } };
  const root = byId('rw');
  root.innerHTML = '<label class="sl">Bias b<input type="range" id="rwB" min="-4" max="4" step="1" value="0"><output id="rwBO">0</output></label><div class="row"><span class="note">Pool rule</span>' + btn('Max', 'data-rm="max"', true) + btn('Average', 'data-rm="avg"', false) + '</div><div class="scroll"><div class="xrow nowrap" id="rwv"></div></div><div id="rwd" aria-live="polite"></div>';
  function draw() {
    const C = xcorr(X, K, 1, 0, st.b), R = relu2(C), P = pool2(R, 2, 2, st.mode), mxv = Math.max(10, ...C.flat().map(Math.abs), ...R.flat().map(Math.abs)), s = st.sel;
    const hi = (stage, h, w, set) => (r, c, v) => ({ style: divStyle(v, mxv), cls: s.stage === stage && s.i === r && s.j === c ? 'cur' : set(r, c) ? 'win' : '' });
    const wp = () => false;
    const srcX = (r, c) => s.stage === 'conv' && r >= s.i && r < s.i + 3 && c >= s.j && c < s.j + 3;
    const srcC = (r, c) => (s.stage === 'relu' && r === s.i && c === s.j) || (s.stage === 'pool' && r >= s.i * 2 && r < s.i * 2 + 2 && c >= s.j * 2 && c < s.j * 2 + 2);
    const srcR = (r, c) => s.stage === 'pool' && r >= s.i * 2 && r < s.i * 2 + 2 && c >= s.j * 2 && c < s.j * 2 + 2;
    byId('rwv').innerHTML = fig('1. Picture 6×6', mx(X, { cls: 'sm', cell: (r, c, v) => ({ style: v > 1 ? BRIGHT : DARK, cls: srcX(r, c) ? 'win' : '' }) })) +
      fig('2. Conv 3×3 + b, 4×4', mx(C, { cls: 'sm c1', cell: hi('conv', 4, 4, () => false) })) +
      fig('3. ReLU, 4×4', mx(R, { cls: 'sm c2', cell: hi('relu', 4, 4, srcR) })) +
      fig('4. ' + (st.mode === 'max' ? 'Max' : 'Average') + ' pool 2×2, 2×2', mx(P, { cls: 'sm c3', cell: hi('pool', 2, 2, wp) }));
    // mark conv cells that are sources for relu/pool selection
    $$('#rwv .c1 span', root).forEach(el => { const r = +el.dataset.r, c = +el.dataset.c; if (srcC(r, c)) el.classList.add('win'); });
    let d;
    if (s.stage === 'conv') { const t = cellTerms(X, K, 1, 0, s.i, s.j); d = 'Conv cell (' + s.i + ', ' + s.j + '): ' + t.terms.map(u => fmtP(u.x) + '·' + fmtP(u.w)).join(' + ') + ' = ' + fmt(t.sum) + '; plus bias ' + fmtP(st.b) + ' gives <b>' + fmt(C[s.i][s.j]) + '</b>.'; }
    else if (s.stage === 'relu') { const v = C[s.i][s.j]; d = 'ReLU of ' + fmt(v) + ' = max(0, ' + fmt(v) + ') = <b>' + fmt(R[s.i][s.j]) + '</b>' + (v < 0 ? ' (negative, zeroed)' : ' (not negative, unchanged)') + '.'; }
    else { const v = poolWindow(R, 2, 2, s.i, s.j); d = 'Pool cell (' + s.i + ', ' + s.j + '): window ' + v.map(fmt).join(', ') + (st.mode === 'max' ? ' → max = ' : ' → ' + fmt(v.reduce((a, b) => a + b, 0)) + ' / 4 = ') + '<b>' + fmt(P[s.i][s.j]) + '</b>.'; }
    byId('rwd').innerHTML = '<p class="xsum">' + d + '</p><p class="note">Shapes: 6×6 → ⌊(6 − 3)/1⌋ + 1 = 4×4 → 4×4 (ReLU never changes shape) → ⌊(4 − 2)/2⌋ + 1 = 2×2. Tap any cell in stages 2–4 to see its arithmetic.</p>';
  }
  bindSlider('rwB', v => { st.b = v; draw(); });
  root.addEventListener('click', e => {
    const b = e.target.closest('button[data-rm]'); if (b) { st.mode = b.dataset.rm; setOn($$('[data-rm]', root), x => x === b); draw(); return; }
    const c = e.target.closest('.c1 span, .c2 span, .c3 span'); if (!c) return;
    const m = c.parentNode.classList; st.sel = { stage: m.contains('c1') ? 'conv' : m.contains('c2') ? 'relu' : 'pool', i: +c.dataset.r, j: +c.dataset.c }; draw();
  });
})();

/* ================= section: 1x1 convolution ================= */
(function () {
  const A = [[2, 3, 1], [3, 2, 2], [1, 2, 2]], B = [[2, 0, 1], [1, 3, 0], [0, 1, 1]], C = [[0, 1, 2], [3, 0, 1], [1, 1, 0]];
  const planes = [A, B, C], W = [[1, 0, 2], [-1, 1, 1]], bb = [0, 1], SC = [2, -1, 3];
  const root = byId('ow'); const st = { r: 0, c: 0, mode: 'one' };
  root.innerHTML = '<div class="row">' + btn('1×1 convolution', 'data-om="one"', true) + btn('Average over the grid', 'data-om="gap"', false) + btn('Per-channel scaling', 'data-om="scale"', false) + '</div><div id="owv"></div><div id="owd" aria-live="polite"></div>';
  const pl = (M, nm) => fig(nm, mx(M, { cls: 'sm', cell: (r, c) => ({ cls: r === st.r && c === st.c ? 'cur' : '' }) }));
  function draw() {
    const x = planes.map(M => M[st.r][st.c]);
    let h = '<div class="xrow">' + pl(A, 'Channel 1') + pl(B, 'Channel 2') + pl(C, 'Channel 3') + '</div><p class="note">Input 3×3×3. Tap a pixel: the column of 3 numbers through the channels at that pixel is [' + x.join(', ') + '].</p>';
    let d = '';
    if (st.mode === 'one') {
      const out = [0, 1].map(o => ({ M: Array.from({ length: 3 }, (_, r) => Array.from({ length: 3 }, (_, c) => oneByOne(W, bb, planes.map(P => P[r][c]))[o].out)) }));
      const t = oneByOne(W, bb, x);
      h += '<div class="xrow">' + fig('Out channel 1', mx(out[0].M, { cls: 'sm', cell: (r, c) => ({ cls: r === st.r && c === st.c ? 'cur' : '' }) })) + fig('Out channel 2', mx(out[1].M, { cls: 'sm', cell: (r, c) => ({ cls: r === st.r && c === st.c ? 'cur' : '' }) })) + '</div>';
      d = '<p class="xl">Weights: out 1 uses [1, 0, 2] with bias 0, out 2 uses [−1, 1, 1] with bias 1. Output is 3×3×2: <b>height and width unchanged, channels 3 → 2</b>. Parameters = 3·2 + 2 = 8.</p>' +
        t.map((o, i) => '<p class="xsum">Out ' + (i + 1) + ' at (' + st.r + ', ' + st.c + '): ' + W[i].map((w, c) => fmtP(w) + '·' + x[c]).join(' + ') + ' = ' + o.sum + (bb[i] ? ', + bias ' + bb[i] : ', + bias 0') + ' = <b>' + o.out + '</b></p>').join('');
    } else if (st.mode === 'gap') {
      h += '<div class="xrow">' + fig('Output 1×1×3', mx([planes.map(P => P.flat().reduce((a, v) => a + v, 0) / 9)], { cls: 'sm' })) + '</div>';
      d = '<p class="xsum">Mean of channel 1 = (' + A.flat().join(' + ') + ') / 9 = <b>' + A.flat().reduce((a, v) => a + v, 0) / 9 + '</b>. The same for channels 2 and 3.</p><p class="bad">Fails: the 3×3 grid collapses to one number per channel, so where things are is gone, and channels never mix. A 1×1 conv keeps the grid and mixes channels.</p>';
    } else {
      h += '<div class="xrow">' + planes.map((P, i) => fig('Out channel ' + (i + 1) + ' (×' + fmtP(SC[i]) + ')', mx(P.map(row => row.map(v => v * SC[i])), { cls: 'sm', cell: (r, c) => ({ cls: r === st.r && c === st.c ? 'cur' : '' }) }))).join('') + '</div>';
      d = '<p class="xsum">At (' + st.r + ', ' + st.c + '): [' + x.map((v, i) => fmtP(SC[i]) + '·' + v).join(', ') + '] = [' + x.map((v, i) => SC[i] * v).join(', ') + '].</p><p class="bad">Fails: only 3 parameters, and output channel 1 never sees channel 2 or 3. A 1×1 conv has a full C_out × C_in weight table, so every output channel is a mix of all inputs.</p>';
    }
    byId('owv').innerHTML = h; byId('owd').innerHTML = d;
  }
  root.addEventListener('click', e => {
    const b = e.target.closest('button[data-om]'); if (b) { st.mode = b.dataset.om; setOn($$('[data-om]', root), x => x === b); draw(); return; }
    const c = e.target.closest('#owv .xrow:first-child span[data-r]'); if (c) { st.r = +c.dataset.r; st.c = +c.dataset.c; draw(); }
  });
  draw();
})();

/* ================= section: shape tracer ================= */
(function () {
  const root = byId('tw');
  const T = { inp: { h: 28, w: 28, c: 1 }, bias: true, layers: [] };
  const DEF = () => [{ t: 'conv', cout: 6, k: 5, s: 1, p: 2 }, { t: 'relu' }, { t: 'pool', mode: 'max', k: 2, s: 2 }, { t: 'conv', cout: 16, k: 5, s: 1, p: 0 }, { t: 'relu' }, { t: 'pool', mode: 'max', k: 2, s: 2 }, { t: 'flatten' }, { t: 'linear', out: 10 }];
  T.layers = DEF();
  const num = (li, f, v, lab) => '<label class="tl">' + lab + '<input class="tin" type="number" inputmode="numeric" min="1" max="999" step="1" value="' + v + '" data-li="' + li + '" data-f="' + f + '" aria-label="' + lab + ' of layer ' + (li + 1) + '"></label>';
  function layerCtl(L, i) {
    if (L.t === 'conv') return 'Conv ' + num(i, 'cout', L.cout, 'filters') + num(i, 'k', L.k, 'kernel') + num(i, 's', L.s, 'stride') + num(i, 'p', L.p, 'pad').replace('min="1"', 'min="0"');
    if (L.t === 'conv1') return '1×1 conv ' + num(i, 'cout', L.cout, 'filters');
    if (L.t === 'pool') return '<select class="tin" data-li="' + i + '" data-f="mode" aria-label="pool rule of layer ' + (i + 1) + '"><option value="max"' + (L.mode === 'max' ? ' selected' : '') + '>Max pool</option><option value="avg"' + (L.mode === 'avg' ? ' selected' : '') + '>Avg pool</option></select> ' + num(i, 'k', L.k, 'window') + num(i, 's', L.s, 'stride');
    if (L.t === 'linear') return 'Linear ' + num(i, 'out', L.out, 'outputs');
    return L.t === 'relu' ? 'ReLU' : 'Flatten';
  }
  function build() {
    let h = '<div class="row"><label class="tl">H<input class="tin" type="number" inputmode="numeric" min="1" max="999" id="trH" value="' + T.inp.h + '"></label><label class="tl">W<input class="tin" type="number" inputmode="numeric" min="1" max="999" id="trW" value="' + T.inp.w + '"></label><label class="tl">C<input class="tin" type="number" inputmode="numeric" min="1" max="999" id="trC" value="' + T.inp.c + '"></label><label class="tl"><input type="checkbox" id="trBias"' + (T.bias ? ' checked' : '') + '> biases</label></div>' +
      '<div class="row">' + [['conv', '+ Conv'], ['relu', '+ ReLU'], ['pool', '+ Pool'], ['conv1', '+ 1×1'], ['flatten', '+ Flatten'], ['linear', '+ Linear']].map(a => '<button type="button" data-add="' + a[0] + '">' + a[1] + '</button>').join('') + '<button type="button" data-tr="reset">Reset to example</button><button type="button" data-tr="clear">Clear</button></div>' +
      '<div class="scroll"><table class="tr"><thead><tr><th>Layer</th><th>Output</th><th>Params</th><th>Total</th><th></th></tr></thead><tbody><tr><td>Input (given)</td><td id="o0"></td><td>0</td><td>0</td><td></td></tr>' +
      T.layers.map((L, i) => '<tr><td><span class="lc">' + (i + 1) + '. ' + layerCtl(L, i) + '</span></td><td><b id="o' + (i + 1) + '"></b><br><span class="note" id="n' + (i + 1) + '"></span></td><td id="p' + (i + 1) + '"></td><td id="t' + (i + 1) + '"></td><td><button type="button" data-rm="' + i + '" aria-label="Remove layer ' + (i + 1) + '">Remove</button></td></tr>').join('') +
      '</tbody></table></div><div id="trBars"></div><div id="trMsg" aria-live="polite"></div>';
    root.innerHTML = h; update();
  }
  function update() {
    const tr = traceLayers(T.inp, T.layers, T.bias);
    tr.rows.forEach((r, i) => {
      const o = byId('o' + i); if (!o) return;
      o.textContent = r.err ? '—' : r.shape; if (i === 0) return;
      const n = byId('n' + i), p = byId('p' + i), t = byId('t' + i);
      n.textContent = r.err || r.note; n.className = r.err ? 'warn' : 'note'; p.textContent = r.err ? '—' : big(r.params); t.textContent = r.err ? '—' : big(r.total);
    });
    const sizes = tr.rows.filter(r => !r.err).map(r => ({ nm: r.label || 'Input', n: r.cur ? (r.cur.flat !== null ? r.cur.flat : r.cur.h * r.cur.w * r.cur.c) : 0 }));
    const m = Math.max(1, ...sizes.map(s => s.n));
    byId('trBars').innerHTML = '<p class="note">Numbers held after each layer (bar length):</p><div class="bars">' + sizes.map((s, i) => '<div class="bar"><span>' + (i === 0 ? 'Input' : 'Layer ' + i) + '</span><i style="width:' + Math.max(0.5, 100 * s.n / m) + '%"></i><em>' + big(s.n) + '</em></div>').join('') + '</div>';
    const last = tr.rows[tr.rows.length - 1];
    byId('trMsg').innerHTML = '<div class="read"><div>Total parameters<b class="t">' + big(tr.total) + '</b></div><div>Final shape<b>' + (last.err ? '—' : last.shape) + '</b></div></div>' + (tr.ok ? '' : '<p class="warn">A layer cannot run on the shape it receives (see the red note). Fix the layer above it or remove it.</p>');
  }
  root.addEventListener('input', e => {
    const t = e.target;
    if (t.id === 'trH' || t.id === 'trW' || t.id === 'trC') { const v = parseInt(t.value, 10); if (v >= 1) T.inp[t.id.slice(2).toLowerCase()] = v; update(); return; }
    if (t.dataset && t.dataset.li !== undefined) { const L = T.layers[+t.dataset.li], f = t.dataset.f; if (f === 'mode') L.mode = t.value; else { const v = parseInt(t.value, 10); if (!isNaN(v) && v >= (f === 'p' ? 0 : 1)) L[f] = v; } update(); }
  });
  root.addEventListener('change', e => { if (e.target.id === 'trBias') { T.bias = e.target.checked; update(); } });
  root.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.add) { const t = b.dataset.add; T.layers.push(t === 'conv' ? { t, cout: 8, k: 3, s: 1, p: 1 } : t === 'pool' ? { t, mode: 'max', k: 2, s: 2 } : t === 'conv1' ? { t, cout: 8 } : t === 'linear' ? { t, out: 10 } : { t }); build(); }
    else if (b.dataset.rm !== undefined) { T.layers.splice(+b.dataset.rm, 1); build(); }
    else if (b.dataset.tr === 'reset') { T.inp = { h: 28, w: 28, c: 1 }; T.layers = DEF(); build(); }
    else if (b.dataset.tr === 'clear') { T.layers = []; build(); }
  });
  build();
})();

/* ================= drills ================= */
function drill(root, o) {
  let q, sol;
  const newSeed = () => mulberry32(Math.floor(rnd() * 2147483647));
  root.innerHTML = '<div class="dr-q"></div><div class="dr-in"></div><div class="row"><button type="button" data-d="check">Check</button><button type="button" data-d="new">New problem</button></div><div class="dr-fb" aria-live="polite"></div>';
  const qEl = $('.dr-q', root), inEl = $('.dr-in', root), fb = $('.dr-fb', root);
  function fresh() { q = o.gen(newSeed()); sol = null; fb.innerHTML = ''; qEl.innerHTML = o.show(q); inEl.innerHTML = o.inputs(q); }
  root.addEventListener('click', e => {
    const b = e.target.closest('button[data-d]'); if (!b) return;
    if (b.dataset.d === 'new') fresh(); else fb.innerHTML = o.check(q, inEl);
  });
  fresh();
}
const mark = (el, ok) => { el.classList.toggle('okc', !!ok); el.classList.toggle('noc', !ok); };
const steps = a => '<ol class="stp">' + a.map(s => '<li>' + s + '</li>').join('') + '</ol>';

drill(byId('drA'), {
  gen: solveGen => genOutSize(solveGen),
  show: q => q.kind === 'conv'
    ? '<p class="q">A square input is <b>' + q.n + '×' + q.n + '</b>. A conv layer has kernel <b>' + q.k + '×' + q.k + '</b>, padding <b>' + q.p + '</b>, stride <b>' + q.s + '</b>. What is the output size per side?</p>'
    : '<p class="q">A square feature map is <b>' + q.n + '×' + q.n + '</b>. A pooling layer has window <b>' + q.k + '×' + q.k + '</b> and stride <b>' + q.s + '</b> (no padding). What is the output size per side?</p>',
  inputs: () => '<label class="tl">Output side <input class="tin" id="drAin" type="text" inputmode="numeric" autocomplete="off"></label>',
  check: (q, el) => {
    const v = parseNum($('input', el).value), r = solveOutSize(q);
    const head = isNaN(v) ? '<p class="warn">Type a whole number first. Here is the full solution anyway.</p>' : v === r.answer ? '<p class="good">Correct: ' + r.answer + '.</p>' : '<p class="bad">Not quite. You typed ' + fmt(v) + '; the answer is ' + r.answer + '.</p>';
    mark($('input', el), v === r.answer); return head + steps(r.steps);
  }
});

drill(byId('drB'), {
  gen: g => genParams(g),
  show: q => '<p class="q">A conv layer has kernel <b>' + q.k + '×' + q.k + '</b>, <b>' + q.cin + '</b> input channels, <b>' + q.cout + '</b> filters, and <b>' + (q.bias ? 'a bias for each filter' : 'no bias') + '</b>. How many learnable parameters?</p>',
  inputs: () => '<label class="tl">Parameters <input class="tin wide" id="drBin" type="text" inputmode="numeric" autocomplete="off"></label>',
  check: (q, el) => {
    const v = parseNum($('input', el).value), r = solveParams(q);
    const head = isNaN(v) ? '<p class="warn">Type a whole number first. Here is the full solution anyway.</p>' : v === r.answer ? '<p class="good">Correct: ' + big(r.answer) + '.</p>' : '<p class="bad">Not quite. You typed ' + fmt(v) + '; the answer is ' + big(r.answer) + '.</p>';
    mark($('input', el), v === r.answer); return head + steps(r.steps);
  }
});

drill(byId('drC'), {
  gen: g => genHand(g),
  show: q => {
    const r = solveHand(q);
    return '<p class="q">Cross-correlate X with W' + (q.p ? ' (zero padding ' + q.p + ')' : ' (no padding)') + ', stride ' + q.s + ', no bias. Then apply ReLU, then ' + (q.mode === 'max' ? 'max' : 'average') + ' pooling with a 2×2 window and stride 2. Fill all three grids.</p>' +
      '<div class="xrow">' + fig('X, ' + q.X.length + '×' + q.X[0].length, mx(q.X)) + fig('W, ' + q.K.length + '×' + q.K[0].length, mx(q.K, { cls: 'sm k' })) + '</div>' +
      '<p class="note">Output size: ⌊(' + q.X.length + ' + ' + 2 * q.p + ' − ' + q.K.length + ') / ' + q.s + '⌋ + 1 = ' + r.Y.length + ' per side. Pooled size: ⌊(' + r.Y.length + ' − 2) / 2⌋ + 1 = ' + r.P.length + ' per side (a leftover last row or column is dropped).</p>';
  },
  inputs: q => {
    const r = solveHand(q), grid = (id, h, w) => '<div class="ig" style="grid-template-columns:repeat(' + w + ',minmax(0,64px))">' + Array.from({ length: h * w }, (_, n) => '<input class="tin cell" type="text" inputmode="decimal" autocomplete="off" aria-label="' + id + ' row ' + Math.floor(n / w) + ' column ' + n % w + '" data-g="' + id + '" data-n="' + n + '">').join('') + '</div>';
    return '<div class="xrow"><div><p class="note">Y after conv, ' + r.Y.length + '×' + r.Y[0].length + '</p>' + grid('Y', r.Y.length, r.Y[0].length) + '<p class="note">After ReLU (type R)</p>' + grid('R', r.Y.length, r.Y[0].length) + '</div><div><p class="note">After pooling, ' + r.P.length + '×' + r.P[0].length + '</p>' + grid('P', r.P.length, r.P[0].length) + '</div></div>';
  },
  check: (q, el) => {
    const r = solveHand(q); let good = 0, tot = 0;
    $$('input[data-g]', el).forEach(inp => {
      const M = { Y: r.Y, R: r.R, P: r.P }[inp.dataset.g], w = M[0].length, n = +inp.dataset.n, want = M[Math.floor(n / w)][n % w], v = parseNum(inp.value), ok = !isNaN(v) && Math.abs(v - want) < 0.005;
      tot++; if (ok) good++; mark(inp, ok);
    });
    const cellsH = r.cells.map(c => '<li>Y[' + c.i + ',' + c.j + '] = ' + c.expr + ' = <b>' + fmt(c.sum) + '</b>; ReLU → <b>' + fmt(Math.max(0, c.sum)) + '</b></li>').join('');
    const poolH = r.pcells.map(c => '<li>P[' + c.i + ',' + c.j + '] = ' + c.txt + '</li>').join('');
    return '<p class="' + (good === tot ? 'good' : 'bad') + '">' + good + ' of ' + tot + ' cells correct.</p><p class="note">Full solution. Cells with padding use 0 for the outside entries.</p><ul class="stp">' + cellsH + '</ul><ul class="stp">' + poolH + '</ul>';
  }
});

drill(byId('drD'), {
  gen: g => genTrace(g),
  show: q => '<p class="q">Input <b>' + q.input.h + '×' + q.input.w + '×' + q.input.c + '</b>. Layers (conv layers have a bias per filter):</p><ol class="stp">' + q.layers.map(layerNameLi).join('') + '</ol><p class="note">Give the shape after each layer as H×W×C (for example 10×10×4), then the total learnable parameters.</p>',
  inputs: q => q.layers.map((L, i) => '<label class="tl">After layer ' + (i + 1) + ' <input class="tin wide" type="text" autocomplete="off" data-l="' + i + '"></label>').join('') + '<label class="tl">Total parameters <input class="tin wide" type="text" inputmode="numeric" autocomplete="off" data-t="1"></label>',
  check: (q, el) => {
    const r = solveTrace(q); let good = 0;
    $$('input[data-l]', el).forEach(inp => { const want = parseShape(r.shapes[+inp.dataset.l]), got = parseShape(inp.value), ok = want.length === got.length && want.every((v, i) => v === got[i]); if (ok) good++; mark(inp, ok); });
    const ti = $('input[data-t]', el), tv = parseNum(ti.value), tok = tv === r.total; mark(ti, tok);
    return '<p class="' + (good === q.layers.length && tok ? 'good' : 'bad') + '">' + good + ' of ' + q.layers.length + ' shapes correct; total parameters ' + (tok ? 'correct' : 'wrong') + '.</p>' +
      '<table class="tr"><thead><tr><th>Layer</th><th>Output</th><th>Working</th><th>Params</th></tr></thead><tbody>' + r.rows.slice(1).map(x => '<tr><td>' + x.label + '</td><td>' + x.shape + '</td><td>' + x.note + '</td><td>' + big(x.params) + '</td></tr>').join('') + '</tbody></table><p class="xsum">Total = ' + big(r.total) + '</p>';
  }
});
function layerNameLi(L) { return '<li>' + layerName(L) + '</li>'; }
}
}
