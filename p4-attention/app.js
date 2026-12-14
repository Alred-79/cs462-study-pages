{
'use strict';
/* ===== pure functions (tested in node) ===== */
const hasDoc = typeof document !== 'undefined';
const MINUS = '−', NINF = '−∞';
const sum = a => a.reduce((s, x) => s + x, 0);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
function fmt(x, n) {
  if (n === undefined) n = 2;
  if (x === -Infinity) return NINF;
  if (x === Infinity) return '∞';
  if (Number.isNaN(x)) return 'NaN';
  let r = Number(x.toFixed(n));
  if (Object.is(r, -0)) r = 0;
  return r.toFixed(n).replace('-', MINUS);
}
function softmax(row) {
  const mx = Math.max.apply(null, row);
  if (mx === -Infinity) return row.map(() => NaN);
  const e = row.map(x => Math.exp(x - mx));
  const s = sum(e);
  return e.map(x => x / s);
}
function attention(Q, K, V, causal) {
  const dk = Q[0].length, sc = Math.sqrt(dk);
  const S = Q.map(q => K.map(k => dot(q, k) / sc));
  const M = S.map((r, i) => r.map((x, j) => (causal && j > i) ? -Infinity : x));
  const A = M.map(softmax);
  const O = A.map(a => V[0].map((_, c) => sum(a.map((w, j) => w * V[j][c]))));
  return { S: S, M: M, A: A, O: O };
}
/* course approximations: e^1 = 2.7, e^2 = 7 */
const E_APPROX = { '0': 1, '1': 2.7, '2': 7, '3': 20, '4': 55 };
function expA(s) {
  if (s === -Infinity) return 0;
  const key = String(s);
  return Object.prototype.hasOwnProperty.call(E_APPROX, key) ? E_APPROX[key] : Math.exp(s);
}
function causalSolve(q, k, v, useApprox) {
  const ex = useApprox ? expA : Math.exp;
  const S = q.map(a => k.map(b => a * b));
  const M = S.map((r, i) => r.map((x, j) => j > i ? -Infinity : x));
  const E = M.map(r => r.map(x => x === -Infinity ? 0 : ex(x)));
  const Z = E.map(sum);
  const A = E.map((r, i) => r.map(x => x / Z[i]));
  const O = A.map(a => dot(a, v));
  return { S: S, M: M, E: E, Z: Z, A: A, O: O };
}
function noMaskRow(q, k, v, t, useApprox) {
  const ex = useApprox ? expA : Math.exp;
  const s = k.map(b => q[t] * b);
  const e = s.map(ex), z = sum(e);
  const a = e.map(x => x / z);
  return { s: s, e: e, z: z, a: a, o: dot(a, v) };
}
function rng(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const ri = (r, lo, hi) => lo + Math.floor(r() * (hi - lo + 1));
function genA(r) {
  for (let tries = 0; tries < 5000; tries++) {
    const X = [0, 1, 2].map(() => [ri(r, 0, 1), ri(r, 0, 1)]);
    if (X.some(x => x[0] + x[1] === 0)) continue;
    const wq = [ri(r, 0, 1), ri(r, 0, 1)], wk = [ri(r, 0, 1), ri(r, 0, 1)], wv = [ri(r, 0, 2), ri(r, 0, 2)];
    if (sum(wq) === 0 || sum(wk) === 0 || sum(wv) === 0) continue;
    const q = X.map(x => dot(x, wq)), k = X.map(x => dot(x, wk)), v = X.map(x => dot(x, wv));
    if (q.some(a => k.some(b => a * b > 2))) continue;
    if (new Set(q).size < 2 || new Set(k).size < 2 || new Set(v).size < 2) continue;
    return { X: X, wq: wq, wk: wk, wv: wv, q: q, k: k, v: v, t: ri(r, 0, 1) };
  }
  return { X: [[1, 0], [1, 1], [0, 1]], wq: [1, 0], wk: [1, 0], wv: [1, 2], q: [1, 1, 0], k: [1, 1, 0], v: [1, 3, 2], t: 1 };
}
function rot2(v, a) { return [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)]; }
const RAD = Math.PI / 180;
function ropeScore(m, n, thDeg, q0, k0) {
  return dot(rot2(q0, m * thDeg * RAD), rot2(k0, n * thDeg * RAD));
}
function genB(r) {
  const th = [30, 45, 60, 90][ri(r, 0, 3)];
  for (let tries = 0; tries < 5000; tries++) {
    const m1 = ri(r, 0, 9), n1 = ri(r, 0, 9), o1 = m1 - n1;
    const same = r() < 0.5;
    let m2, n2;
    if (same) {
      const sh = ri(r, 1, 4) * (r() < 0.5 ? 1 : -1);
      m2 = m1 + sh; n2 = n1 + sh;
      if (m2 < 0 || n2 < 0 || m2 > 12 || n2 > 12) continue;
    } else {
      m2 = ri(r, 0, 12); n2 = ri(r, 0, 12);
      if (m2 - n2 === o1) continue;
    }
    const s1 = ropeScore(m1, n1, th, [1, 0], [1, 0]), s2 = ropeScore(m2, n2, th, [1, 0], [1, 0]);
    if (!same && Math.abs(s1 - s2) < 1e-9) continue;
    return { th: th, m1: m1, n1: n1, m2: m2, n2: n2, same: same, s1: s1, s2: s2 };
  }
  return { th: 30, m1: 3, n1: 1, m2: 5, n2: 3, same: true, s1: ropeScore(3, 1, 30, [1, 0], [1, 0]), s2: ropeScore(5, 3, 30, [1, 0], [1, 0]) };
}
function shapeTrace(B, T, d, h) {
  const dk = d / h;
  return [
    { s: 'Input X', shape: [B, T, d], note: 'one d-vector per token' },
    { s: 'Q = X W_q (K and V the same way)', shape: [B, T, d], note: 'W_q is (d, d)' },
    { s: 'reshape: cut d into h pieces', shape: [B, T, h, dk], note: 'd = h × d/h' },
    { s: 'transpose axes 1 and 2', shape: [B, h, T, dk], note: 'heads now sit next to the batch' },
    { s: 'scores = Q Kᵀ / √(d/h)', shape: [B, h, T, T], note: 'Kᵀ is (B, h, d/h, T)' },
    { s: 'softmax over the last axis (mask first)', shape: [B, h, T, T], note: 'each row sums to 1' },
    { s: 'A V', shape: [B, h, T, dk], note: '(B,h,T,T) @ (B,h,T,d/h)' },
    { s: 'transpose back', shape: [B, T, h, dk], note: 'swap axes 1 and 2 again' },
    { s: 'reshape: glue the heads together', shape: [B, T, d], note: 'h × d/h = d' },
    { s: 'output projection W_o', shape: [B, T, d], note: 'W_o is (d, d)' }
  ];
}
function genC(r) {
  const h = [2, 3, 4][ri(r, 0, 2)], dk = ri(r, 2, 5), B = ri(r, 1, 4), T = ri(r, 3, 8);
  const types = ['qshape', 'scores', 'headout', 'weights', 'params', 'merged', 'dk'];
  return { B: B, T: T, h: h, dk: dk, d: h * dk, type: types[ri(r, 0, types.length - 1)] };
}
function answerC(p) {
  switch (p.type) {
    case 'qshape': return [p.B, p.h, p.T, p.dk];
    case 'scores': return [p.B, p.h, p.T, p.T];
    case 'headout': return [p.B, p.h, p.T, p.dk];
    case 'weights': return [p.B * p.h * p.T * p.T];
    case 'params': return [4 * p.d * p.d];
    case 'merged': return [p.B, p.T, p.d];
    default: return [p.dk];
  }
}
function parseNums(s) { return (String(s).match(/-?(?:\d+\.?\d*|\.\d+)/g) || []).map(Number); }
function peValue(pos, j, d) {
  const i = Math.floor(j / 2), w = 1 / Math.pow(10000, 2 * i / d);
  return j % 2 === 0 ? Math.sin(pos * w) : Math.cos(pos * w);
}
function layerNorm(x) {
  const m = sum(x) / x.length, v = sum(x.map(a => (a - m) * (a - m))) / x.length, s = Math.sqrt(v);
  return { mean: m, vari: v, std: s, out: x.map(a => s === 0 ? 0 : (a - m) / s) };
}
function permute(arr, p) { return p.map(i => arr[i]); }
/* order-blind demo: Q = K = V = x (+ position), scale 1/sqrt(d) */
function selfAttnVec(X) { return attention(X, X, X, false).O; }
function addPos(X, withPos) { return X.map((x, i) => withPos ? [x[0] + 0.5 * i, x[1] - 0.5 * i] : x.slice()); }

/* ===== DOM helpers ===== */
const $ = id => document.getElementById(id);
function paint(root) {
  root.querySelectorAll('[data-p]').forEach(e => e.style.setProperty('--p', e.dataset.p));
  root.querySelectorAll('[data-w]').forEach(e => { e.style.width = e.dataset.w + '%'; });
  root.querySelectorAll('[data-hh]').forEach(e => { e.style.height = e.dataset.hh + '%'; });
}
function put(el, html) { el.innerHTML = html; paint(el); }
function matTable(M, rl, cl, o) {
  o = o || {};
  const n = o.n === undefined ? 2 : o.n;
  let h = '<table class="mat"><thead><tr><th></th>' + cl.map(c => '<th>' + c + '</th>').join('') + (o.sums ? '<th>row sum</th>' : '') + '</tr></thead><tbody>';
  M.forEach((r, i) => {
    h += '<tr><th>' + rl[i] + '</th>' + r.map(x => {
      if (x === -Infinity) return '<td class="msk">' + NINF + '</td>';
      const p = o.heat ? ' data-p="' + Math.round(Math.max(0, Math.min(1, x)) * 100) + '"' : '';
      return '<td' + p + '>' + fmt(x, n) + '</td>';
    }).join('');
    if (o.sums) { const s = sum(r.map(x => x === -Infinity ? 0 : x)); h += '<td class="rs ' + (Math.abs(s - 1) < 1e-9 ? 'ok' : 'no') + '">' + fmt(s, 2) + '</td>'; }
    h += '</tr>';
  });
  return h + '</tbody></table>';
}
const vecStr = (v, n) => '[' + v.map(x => fmt(x, n === undefined ? 2 : n)).join(', ') + ']';
function fitSvg(svg, ratio) {
  const ro = new ResizeObserver(() => { svg.style.height = Math.round(svg.clientWidth * ratio) + 'px'; });
  ro.observe(svg);
}
function bind(id, ev, fn) { const e = $(id); if (e) e.addEventListener(ev, fn); }
function bindMany(ids, ev, fn) { ids.forEach(id => bind(id, ev, fn)); }
const numIn = id => { const v = parseFloat($(id).value); return Number.isFinite(v) ? v : 0; };

/* ===== sections ===== */
function initHero() {
  const T = ['when', 'is', 'the', 'next', '40', 'bus'];
  const X = [[0.3, 1.0], [0.1, 1.1], [0.0, 1.2], [0.9, 0.6], [1.4, 0.1], [1.6, 0.0]];
  const st = { mask: false, sel: 4 };
  function draw() {
    const r = attention(X, X, X, st.mask);
    let h = '<table class="mat hm"><thead><tr><th>query ↓ / key →</th>' + T.map(t => '<th>' + t + '</th>').join('') + '</tr></thead><tbody>';
    r.A.forEach((row, i) => {
      h += '<tr' + (i === st.sel ? ' class="sel"' : '') + '><th><button class="rowb' + (i === st.sel ? ' on' : '') + '" data-i="' + i + '" aria-pressed="' + (i === st.sel) + '">' + T[i] + '</button></th>';
      row.forEach(w => { h += w === 0 && st.mask ? '<td class="msk">' + NINF + '</td>' : '<td data-p="' + Math.round(w * 100) + '">' + fmt(w, 2) + '</td>'; });
      h += '</tr>';
    });
    h += '</tbody></table>';
    put($('hMat'), h);
    $('hMat').querySelectorAll('.rowb').forEach(b => b.addEventListener('click', () => { st.sel = +b.dataset.i; draw(); }));
    const a = r.A[st.sel], o = r.O[st.sel];
    let bars = '<div class="bars">';
    T.forEach((t, j) => { bars += '<div class="bar"><span>' + t + '</span><i data-w="' + Math.round(a[j] * 100) + '"></i><em>' + fmt(a[j], 2) + '</em></div>'; });
    bars += '</div><p class="hnote">Output for “' + T[st.sel] + '” = weighted mix of all word vectors = (' + fmt(o[0], 2) + ', ' + fmt(o[1], 2) + '). ' + (st.mask ? 'Mask on: words to the right of “' + T[st.sel] + '” are hidden, weights renormalise over what is left.' : 'Mask off: every word sees every word.') + '</p>';
    put($('hRow'), bars);
    const mb = $('hMask'); mb.textContent = 'Causal mask: ' + (st.mask ? 'on' : 'off'); mb.setAttribute('aria-pressed', String(st.mask)); mb.classList.toggle('on', st.mask);
  }
  bind('hMask', 'click', () => { st.mask = !st.mask; draw(); });
  draw();
}

function initTokens() {
  function draw() {
    const B = +$('tB').value, T = +$('tT').value, d = +$('tD').value;
    $('tBO').textContent = B; $('tTO').textContent = T; $('tDO').textContent = d;
    $('tShape').innerHTML = '<div>shape<b>(' + B + ', ' + T + ', ' + d + ')</b></div><div>numbers in X<b>' + (B * T * d).toLocaleString('en-US') + '</b></div><div>one token<b>' + d + ' numbers</b></div>';
  }
  bindMany(['tB', 'tT', 'tD'], 'input', draw); draw();
  const st = { inf: false };
  function sm() {
    const z = [numIn('sz0'), numIn('sz1'), st.inf ? -Infinity : numIn('sz2')];
    const mxz = Math.max.apply(null, z), e = z.map(x => x === -Infinity ? 0 : Math.exp(x - mxz)), s = sum(e);
    const p = e.map(x => x / s);
    $('sInf').textContent = st.inf ? 'Third score back to normal' : 'Set third score to ' + NINF;
    $('sInf').classList.toggle('on', st.inf);
    put($('sOut'), '<table class="mat"><thead><tr><th></th><th>score z</th><th>e<sup>z</sup></th><th>e<sup>z</sup> ÷ sum</th></tr></thead><tbody>' +
      z.map((x, i) => '<tr><th>' + (i + 1) + '</th><td>' + fmt(x, 1) + '</td><td>' + fmt(e[i], 2) + '</td><td data-p="' + Math.round(p[i] * 100) + '">' + fmt(p[i], 2) + '</td></tr>').join('') +
      '<tr><th>sum</th><td></td><td>' + fmt(s, 2) + '</td><td class="rs ok">' + fmt(sum(p), 2) + '</td></tr></tbody></table>');
  }
  bindMany(['sz0', 'sz1', 'sz2'], 'input', sm);
  bind('sInf', 'click', () => { st.inf = !st.inf; sm(); });
  sm();
}

function initBefore() {
  function draw() {
    const N = +$('bN').value, r = +$('bR').value / 100;
    $('bNO').textContent = N; $('bRO').textContent = fmt(r, 2);
    let rb = '', ab = '';
    for (let i = 1; i <= N; i++) {
      const v = Math.pow(r, N - i);
      rb += '<div class="fade"><i class="c" data-hh="' + Math.max(1, Math.round(v * 100)) + '"></i></div>';
      ab += '<div class="fade"><i data-hh="100"></i></div>';
    }
    put($('bBars'), '<p class="note">RNN: how much of each word is still in the final vector (word 1 on the left, last word on the right)</p><div class="fades">' + rb + '</div>' +
      '<p class="note">Attention: every word keeps its own slot and the last word can read any of them directly</p><div class="fades">' + ab + '</div>');
    const left = Math.pow(r, N - 1);
    put($('bRead'), '<div>word 1 still in the vector<b class="c">' + fmt(left * 100, left < 0.01 ? 2 : 1) + '%</b></div><div>steps from word 1 to the end<b>RNN ' + (N - 1) + ', attention 1</b></div><div>numbers in the summary<b>' + 8 + ' for any N</b></div><div>word pairs compared<b>' + (N * N) + '</b></div>');
  }
  bindMany(['bN', 'bR'], 'input', draw); draw();
}

function initDot() {
  const svg = $('dotSvg'); fitSvg(svg, 1);
  const C = 160, U = 50, st = { a: [2, 1], b: [1, 2] };
  const sx = x => C + x * U, sy = y => C - y * U;
  function draw() {
    const a = st.a, b = st.b, d = dot(a, b), la = Math.hypot(a[0], a[1]), lb = Math.hypot(b[0], b[1]);
    const cos = la * lb === 0 ? 0 : d / (la * lb), ang = Math.acos(Math.max(-1, Math.min(1, cos))) / RAD;
    $('dotA').setAttribute('x2', sx(a[0])); $('dotA').setAttribute('y2', sy(a[1]));
    $('dotB').setAttribute('x2', sx(b[0])); $('dotB').setAttribute('y2', sy(b[1]));
    $('dotHa').setAttribute('cx', sx(a[0])); $('dotHa').setAttribute('cy', sy(a[1]));
    $('dotHb').setAttribute('cx', sx(b[0])); $('dotHb').setAttribute('cy', sy(b[1]));
    let verdict = 'in between';
    if (cos > 0.95) verdict = 'same direction: big positive'; else if (cos < -0.95) verdict = 'opposite: negative'; else if (Math.abs(d) < 0.15) verdict = 'perpendicular: about 0'; else if (cos > 0) verdict = 'leaning the same way: positive'; else verdict = 'leaning opposite: negative';
    put($('dotRead'), '<div>a<b>(' + fmt(a[0], 1) + ', ' + fmt(a[1], 1) + ')</b></div><div>b<b>(' + fmt(b[0], 1) + ', ' + fmt(b[1], 1) + ')</b></div>' +
      '<div>a·b = ' + fmt(a[0], 1) + '×' + fmt(b[0], 1) + ' + ' + fmt(a[1], 1) + '×' + fmt(b[1], 1) + '<b class="' + (d >= 0 ? 't' : 'c') + '">' + fmt(d, 2) + '</b></div><div>angle between<b>' + fmt(ang, 0) + '°</b></div>');
    $('dotVerdict').textContent = verdict;
    const dir = Math.round(((Math.atan2(b[1], b[0]) / RAD) + 360) % 360) % 360;
    $('dotAng').value = String(dir); if ($('dotAngO')) $('dotAngO').textContent = dir + '° (angle between a and b: ' + fmt(ang, 0) + '°)';
  }
  function setFrom(ev, who) {
    const r = svg.getBoundingClientRect();
    let x = ((ev.clientX - r.left) / r.width * 320 - C) / U, y = (C - (ev.clientY - r.top) / r.height * 320) / U;
    x = Math.max(-3, Math.min(3, Math.round(x * 10) / 10)); y = Math.max(-3, Math.min(3, Math.round(y * 10) / 10));
    st[who] = [x, y]; draw();
  }
  [['dotHa', 'a'], ['dotHb', 'b']].forEach(p => {
    const h = $(p[0]); let down = false;
    h.addEventListener('pointerdown', ev => { down = true; h.setPointerCapture(ev.pointerId); ev.preventDefault(); });
    h.addEventListener('pointermove', ev => { if (down) setFrom(ev, p[1]); });
    h.addEventListener('pointerup', () => { down = false; });
    h.addEventListener('pointercancel', () => { down = false; });
    h.addEventListener('keydown', ev => {
      const dx = { ArrowLeft: -0.1, ArrowRight: 0.1 }[ev.key] || 0, dy = { ArrowDown: -0.1, ArrowUp: 0.1 }[ev.key] || 0;
      if (!dx && !dy) return;
      ev.preventDefault();
      const c = st[p[1]], cl = z => Math.max(-3, Math.min(3, Math.round(z * 10) / 10));
      st[p[1]] = [cl(c[0] + dx), cl(c[1] + dy)]; draw();
    });
  });
  bind('dotAng', 'input', () => { const L = Math.max(0.5, Math.hypot(st.b[0], st.b[1])), t = +$('dotAng').value * RAD; st.b = [Math.round(L * Math.cos(t) * 10) / 10, Math.round(L * Math.sin(t) * 10) / 10]; draw(); });
  bind('dSame', 'click', () => { st.b = [st.a[0] * 0.8, st.a[1] * 0.8].map(x => Math.round(x * 10) / 10); draw(); });
  bind('dPerp', 'click', () => { st.b = [-st.a[1], st.a[0]]; draw(); });
  bind('dOpp', 'click', () => { st.b = [-st.a[0], -st.a[1]]; draw(); });
  draw();
}

function initQKV() {
  function draw() {
    const x1 = +$('qx1').value, x2 = +$('qx2').value;
    $('qx1O').textContent = fmt(x1, 1); $('qx2O').textContent = fmt(x2, 1);
    const q = [x1 + x2, x2], k = [x2, x1], v = [2 * x1, x2];
    const line = (nm, W, r) => '<tr><th>' + nm + '</th><td>[' + fmt(x1, 1) + ', ' + fmt(x2, 1) + '] × ' + W + '</td><td>[' + fmt(x1, 1) + '×' + r[0] + ' + ' + fmt(x2, 1) + '×' + r[1] + ', ' + fmt(x1, 1) + '×' + r[2] + ' + ' + fmt(x2, 1) + '×' + r[3] + ']</td></tr>';
    put($('qOut'), '<div class="scroll"><table class="mat wide"><thead><tr><th></th><th>x × W</th><th>by hand</th><th>result (1×2)</th></tr></thead><tbody>' +
      '<tr><th>q</th><td>x × [[1,0],[1,1]]</td><td>[x₁·1 + x₂·1, x₁·0 + x₂·1]</td><td class="rs">' + vecStr(q, 1) + '</td></tr>' +
      '<tr><th>k</th><td>x × [[0,1],[1,0]]</td><td>[x₁·0 + x₂·1, x₁·1 + x₂·0]</td><td class="rs">' + vecStr(k, 1) + '</td></tr>' +
      '<tr><th>v</th><td>x × [[2,0],[0,1]]</td><td>[x₁·2 + x₂·0, x₁·0 + x₂·1]</td><td class="rs">' + vecStr(v, 1) + '</td></tr></tbody></table></div>' +
      '<p class="note">With x = (' + fmt(x1, 1) + ', ' + fmt(x2, 1) + '): q·k = ' + fmt(dot(q, k), 2) + '. The same word vector gave three different vectors because W_q, W_k, W_v are three different matrices.</p>');
  }
  bindMany(['qx1', 'qx2'], 'input', draw); draw();
}

function initAttn() {
  const WORDS = ['the', '40', 'bus', 'late'];
  const st = { mask: true, stage: 5, row: 1 };
  const DEF = { q: [1, 2, 1, 0], k: [2, 0, 1, 1], v: [4, 1, 2, 3] };
  function setDefaults() { for (let i = 0; i < 4; i++) { $('aq' + i).value = DEF.q[i]; $('ak' + i).value = DEF.k[i]; $('av' + i).value = DEF.v[i]; } }
  function read(p) { return [0, 1, 2, 3].map(i => numIn(p + i)); }
  function draw() {
    const q = read('aq'), k = read('ak'), v = read('av');
    const r = attention(q.map(x => [x]), k.map(x => [x]), v.map(x => [x]), st.mask);
    const L = ['1', '2', '3', '4'];
    const sraw = q.map(a => k.map(b => a * b));
    const names = ['1. Scores: S = Q Kᵀ', '2. Divide by √d_k (here √1 = 1)', st.mask ? '3. Causal mask: future → ' + NINF : '3. Mask is off: matrix unchanged', '4. Softmax of each row: attention matrix A', '5. Output = A V'];
    let cards = '';
    const card = (i, body) => '<div class="diff"><h4>' + names[i] + '</h4>' + body + '</div>';
    if (st.stage >= 1) cards += card(0, matTable(sraw, L, L, { n: 1 }) + '<p class="note">entry (i, j) = q<sub>i</sub> × k<sub>j</sub></p>');
    if (st.stage >= 2) cards += card(1, matTable(r.S, L, L, { n: 1 }) + '<p class="note">With real vectors of length d_k you divide by √d_k here.</p>');
    if (st.stage >= 3) cards += card(2, matTable(r.M, L, L, { n: 1 }));
    if (st.stage >= 4) cards += card(3, matTable(r.A, L, L, { heat: true, sums: true }) + '<p class="note">Each row sums to 1: row i says how much token i listens to each token.</p>');
    if (st.stage >= 5) cards += card(4, '<table class="mat"><thead><tr><th></th><th>o<sub>i</sub></th></tr></thead><tbody>' + r.O.map((o, i) => '<tr><th>' + (i + 1) + '</th><td class="rs">' + fmt(o[0], 2) + '</td></tr>').join('') + '</tbody></table>');
    let det = '';
    if (st.stage >= 4) {
      const i = st.row, mrow = r.M[i], vis = mrow.map((x, j) => x === -Infinity ? -1 : j).filter(j => j >= 0);
      const es = vis.map(j => Math.exp(mrow[j])), z = sum(es);
      det = '<div class="diff"><h4>Row ' + (i + 1) + ' in detail (token “' + WORDS[i] + '”, q = ' + fmt(q[i], 1) + ')</h4><p>scores: ' + vecStr(mrow.map(x => x), 1) + '</p>' +
        '<p>e<sup>score</sup> for each visible key: ' + vis.map((j, n) => 'e<sup>' + fmt(mrow[j], 1) + '</sup> = ' + fmt(es[n], 2)).join(', ') + '; sum = ' + fmt(z, 2) + '</p>' +
        '<p>weights = ' + vis.map((j, n) => fmt(es[n], 2) + '÷' + fmt(z, 2) + ' = ' + fmt(es[n] / z, 2)).join(', ') + (vis.length < 4 ? '; the other ' + (4 - vis.length) + ' get exactly 0' : '') + '</p>' +
        '<p>o = ' + vis.map((j, n) => fmt(es[n] / z, 2) + '×' + fmt(v[j], 1)).join(' + ') + ' = <b>' + fmt(r.O[i][0], 2) + '</b></p></div>';
    }
    put($('aOut'), '<div class="cards">' + cards + '</div>' + det);
    $('aStage').textContent = 'Step ' + st.stage + ' of 5';
    $('aBack').disabled = st.stage <= 1; $('aNext').disabled = st.stage >= 5;
    const mb = $('aMask'); mb.textContent = 'Causal mask: ' + (st.mask ? 'on' : 'off'); mb.setAttribute('aria-pressed', String(st.mask)); mb.classList.toggle('on', st.mask);
    $('aRows').querySelectorAll('button').forEach(b => { const on = +b.dataset.i === st.row; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); });
  }
  let rb = ''; WORDS.forEach((w, i) => { rb += '<button data-i="' + i + '" aria-pressed="false">Row ' + (i + 1) + '</button>'; });
  $('aRows').innerHTML = rb;
  $('aRows').querySelectorAll('button').forEach(b => b.addEventListener('click', () => { st.row = +b.dataset.i; draw(); }));
  bindMany(['aq0', 'aq1', 'aq2', 'aq3', 'ak0', 'ak1', 'ak2', 'ak3', 'av0', 'av1', 'av2', 'av3'], 'input', draw);
  bind('aMask', 'click', () => { st.mask = !st.mask; draw(); });
  bind('aBack', 'click', () => { st.stage = Math.max(1, st.stage - 1); draw(); });
  bind('aNext', 'click', () => { st.stage = Math.min(5, st.stage + 1); draw(); });
  bind('aReset', 'click', () => { setDefaults(); draw(); });
  bind('aRand', 'click', () => { for (let i = 0; i < 4; i++) { ['aq', 'ak', 'av'].forEach(p => { $(p + i).value = Math.floor(Math.random() * 7) - 2; }); } draw(); });
  setDefaults(); draw();
}

function initScale() {
  const DS = [1, 4, 16, 64, 256, 1024], st = { seed: 7 };
  function gauss(r) { return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); }
  function draw() {
    const d = DS[+$('scD').value]; $('scDO').textContent = d;
    const r = rng(st.seed * 977 + d);
    const q = Array.from({ length: d }, () => gauss(r));
    const keys = [0, 1, 2, 3].map(() => Array.from({ length: d }, () => gauss(r)));
    const raw = keys.map(k => dot(q, k)), sc = raw.map(x => x / Math.sqrt(d));
    const pu = softmax(raw), ps = softmax(sc);
    const bars = (p, cls) => '<div class="bars">' + p.map((w, j) => '<div class="bar"><span>key ' + (j + 1) + '</span><i class="' + cls + '" data-w="' + Math.round(w * 100) + '"></i><em>' + fmt(w, 2) + '</em></div>').join('') + '</div>';
    put($('scOut'), '<div class="cards"><div class="diff"><h4 class="bad">No scaling: softmax(q·k)</h4><p class="note">raw scores: ' + vecStr(raw, 1) + '</p>' + bars(pu, 'c') + '<p>biggest weight <b class="bad">' + fmt(Math.max.apply(null, pu), 2) + '</b></p></div>' +
      '<div class="diff"><h4 class="good">With scaling: softmax(q·k / √d)</h4><p class="note">scaled scores: ' + vecStr(sc, 1) + '</p>' + bars(ps, '') + '<p>biggest weight <b class="good">' + fmt(Math.max.apply(null, ps), 2) + '</b></p></div></div>');
  }
  bind('scD', 'input', draw);
  bind('scRe', 'click', () => { st.seed = Math.floor(Math.random() * 100000); draw(); });
  draw();
}

function initMLP() {
  const TS = [64, 256, 1024, 4096];
  function draw() {
    const T = TS[+$('mlT').value], h = 64; $('mlTO').textContent = T;
    const a = T * T, b = T * T * h;
    put($('mlOut'), '<div class="read"><div>dot-product: numbers in the score tensor (T, T)<b class="t">' + a.toLocaleString('en-US') + '</b></div><div>MLP attention: tensor before tanh (T, T, h=' + h + ')<b class="c">' + b.toLocaleString('en-US') + '</b></div><div>ratio<b>' + h + '×</b></div></div>');
  }
  bind('mlT', 'input', draw); draw();
}

function initMask() {
  const T = ['when', 'is', 'the', 'next', '40', 'bus'];
  let h = '<table class="mat"><thead><tr><th>query ↓ / key →</th>' + T.map(t => '<th>' + t + '</th>').join('') + '</tr></thead><tbody>';
  T.forEach((t, i) => { h += '<tr><th>' + t + '</th>' + T.map((_, j) => j <= i ? '<td class="seen">sees</td>' : '<td class="msk">' + NINF + '</td>').join('') + '</tr>'; });
  $('mkTri').innerHTML = h + '</tbody></table>';
  const S = [[2, 0, 1, 1], [1, 2, 0, 1], [0, 1, 2, 2], [1, 0, 1, 2]], V0 = [2, 4, 1];
  const st = { mode: 'correct' };
  function draw() {
    const v4 = +$('mkV').value; $('mkVO').textContent = v4;
    const v = V0.concat([v4]);
    const solve = mode => {
      let A;
      if (mode === 'correct') A = S.map((r, i) => softmax(r.map((x, j) => j > i ? -Infinity : x)));
      else if (mode === 'after') A = S.map((r, i) => softmax(r).map((w, j) => j > i ? 0 : w));
      else A = S.map(r => softmax(r));
      return { A: A, O: A.map(a => dot(a, v)) };
    };
    const r = solve(st.mode), L = ['1', '2', '3', '4'];
    const titles = { correct: 'Correct: −∞ before softmax', after: 'Wrong: zero the weights after softmax', none: 'No mask' };
    let body = matTable(S, L, L, { n: 0 }).replace('<table class="mat">', '<table class="mat sm">');
    body = '<p class="note">scores S (fixed teaching numbers)</p>' + body + '<p class="note">' + titles[st.mode] + ' gives A:</p>' + matTable(r.A.map((row, i) => row.map((w, j) => (st.mode === 'correct' && j > i) ? -Infinity : w)), L, L, { heat: true, sums: true });
    body += '<table class="mat"><thead><tr><th>output</th>' + L.map(x => '<th>o<sub>' + x + '</sub></th>').join('') + '</tr></thead><tbody><tr><th>value</th>' + r.O.map(o => '<td class="rs">' + fmt(o, 2) + '</td>').join('') + '</tr></tbody></table>';
    const leak = ['correct', 'after', 'none'].map(m => { const a = solve(m).O[0], b = (function () { const A2 = m === 'correct' ? S.map((rr, i) => softmax(rr.map((x, j) => j > i ? -Infinity : x))) : m === 'after' ? S.map((rr, i) => softmax(rr).map((w, j) => j > i ? 0 : w)) : S.map(rr => softmax(rr)); return dot(A2[0], V0.concat([0])); })(); return { m: m, o: a, moved: Math.abs(a - b) > 1e-9 }; });
    body += '<p><b>Leak test.</b> Token 1 is the first word. Move the slider (the value of the LAST token) and watch o<sub>1</sub>: ' + leak.map(x => '<span class="pill ' + (x.moved ? 'pp' : 'pi') + '">' + titles[x.m].split(':')[0] + ': o₁ = ' + fmt(x.o, 2) + (x.moved ? ' (changes: it peeked)' : ' (fixed)') + '</span>').join(' ') + '</p>';
    put($('mkOut'), body);
    document.querySelectorAll('#mkModes button').forEach(b => { const on = b.dataset.mode === st.mode; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); });
  }
  document.querySelectorAll('#mkModes button').forEach(b => b.addEventListener('click', () => { st.mode = b.dataset.mode; draw(); }));
  bind('mkV', 'input', draw); draw();
  /* padding */
  const SC = [1, 2, 0, 1, 2];
  function pdraw() {
    const n = +$('padV').value; $('padVO').textContent = n;
    const row = SC.map((x, j) => j >= n ? -1e7 : x), a = softmax(row);
    put($('padOut'), '<div class="scroll"><table class="mat"><thead><tr><th></th>' + SC.map((_, j) => '<th>key ' + (j + 1) + (j >= n ? ' (pad)' : '') + '</th>').join('') + '</tr></thead><tbody><tr><th>score</th>' + SC.map((x, j) => '<td' + (j >= n ? ' class="msk"' : '') + '>' + (j >= n ? '−1e7' : fmt(x, 0)) + '</td>').join('') + '</tr><tr><th>weight</th>' + a.map(w => '<td data-p="' + Math.round(w * 100) + '">' + fmt(w, 3) + '</td>').join('') + '</tr></tbody></table></div><p class="note">Weights sum to ' + fmt(sum(a), 3) + '. Keys at positions ≥ valid_length get weight 0.</p>');
  }
  bind('padV', 'input', pdraw); pdraw();
}

function initHeads() {
  const names = ['B', 'T', 'H', 'K'];
  function draw() {
    const B = +$('mhB').value, T = +$('mhT').value, h = +$('mhH').value, dk = +$('mhK').value, d = h * dk;
    $('mhBO').textContent = B; $('mhTO').textContent = T; $('mhHO').textContent = h; $('mhKO').textContent = dk;
    $('mhDO').textContent = d;
    const tr = shapeTrace(B, T, d, h);
    put($('mhTrace'), '<div class="scroll"><table class="stack"><thead><tr><th class="n">#</th><th>step</th><th>shape</th><th>note</th></tr></thead><tbody>' + tr.map((r, i) => '<tr><td class="n" data-l="#">' + (i + 1) + '</td><td data-l="step">' + r.s + '</td><td data-l="shape"><code>(' + r.shape.join(', ') + ')</code></td><td data-l="note">' + r.note + '</td></tr>').join('') + '</tbody></table></div>');
    const p1 = 3 * d * d, ph = 3 * h * d * d;
    put($('mhParams'), '<div class="scroll"><table class="stack"><thead><tr><th>Design</th><th class="n">Q, K, V weights</th><th class="n">attention maps per token</th></tr></thead><tbody>' +
      '<tr><td data-l="Design">1 head, full width d</td><td class="n" data-l="weights">' + p1.toLocaleString('en-US') + '</td><td class="n" data-l="maps">1</td></tr>' +
      '<tr><td data-l="Design">h heads, each full width d <span class="bad">(grows ×h)</span></td><td class="n" data-l="weights"><b class="bad">' + ph.toLocaleString('en-US') + '</b></td><td class="n" data-l="maps">' + h + '</td></tr>' +
      '<tr><td data-l="Design">h heads, each d/h wide <span class="good">(standard)</span></td><td class="n" data-l="weights"><b class="good">' + p1.toLocaleString('en-US') + '</b></td><td class="n" data-l="maps">' + h + '</td></tr></tbody></table></div>');
  }
  bindMany(['mhB', 'mhT', 'mhH', 'mhK'], 'input', draw); draw();
  const H1 = [0.05, 0.05, 0.05, 0.15, 0.55, 0.15], H2 = [0.30, 0.10, 0.05, 0.40, 0.05, 0.10], T = ['when', 'is', 'the', 'next', '40', 'bus'];
  const bars = p => '<div class="bars">' + p.map((w, j) => '<div class="bar"><span>' + T[j] + '</span><i data-w="' + Math.round(w * 100) + '"></i><em>' + fmt(w, 2) + '</em></div>').join('') + '</div>';
  put($('mhTwo'), '<div class="cards"><div class="diff"><h4>Head 1: “bus” looks at which route</h4>' + bars(H1) + '</div><div class="diff"><h4>Head 2: “bus” looks at when</h4>' + bars(H2) + '</div></div>');
}

function initPosition() {
  const W = ['next', '40', 'bus'], X = [[1, 0], [0, 1], [1, 1]];
  const PERMS = [[0, 1, 2], [1, 0, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1], [2, 0, 1]];
  const st = { pos: false, p: 1 };
  function draw() {
    const p = PERMS[st.p], Xo = addPos(X, st.pos), Xs = addPos(permute(X, p), st.pos);
    const Oo = selfAttnVec(Xo), Os = selfAttnVec(Xs);
    let rows = '', allSame = true;
    W.forEach((w, i) => {
      const j = p.indexOf(i), same = Math.abs(Oo[i][0] - Os[j][0]) < 1e-9 && Math.abs(Oo[i][1] - Os[j][1]) < 1e-9;
      if (!same) allSame = false;
      rows += '<tr><th>' + w + '</th><td>slot ' + (i + 1) + '</td><td>' + vecStr(Oo[i], 2) + '</td><td>slot ' + (j + 1) + '</td><td>' + vecStr(Os[j], 2) + '</td><td class="rs ' + (same ? 'ok' : 'no') + '">' + (same ? 'same' : 'changed') + '</td></tr>';
    });
    put($('ppOut'), '<p>Original order: <b>' + W.join(' ') + '</b>. Shuffled order: <b>' + p.map(i => W[i]).join(' ') + '</b>.</p><div class="scroll"><table class="mat wide"><thead><tr><th>word</th><th>original</th><th>output</th><th>shuffled</th><th>output</th><th></th></tr></thead><tbody>' + rows + '</tbody></table></div><p class="' + (allSame ? 'good' : 'bad') + '">' + (allSame ? 'Every word gets exactly the same output vector, only its row moved. Attention cannot tell the two orders apart.' : 'Outputs differ, because each slot has its own position signal added. Now the model can tell the orders apart.') + '</p>');
    const b = $('ppPos'); b.textContent = 'Position signal: ' + (st.pos ? 'added' : 'none'); b.setAttribute('aria-pressed', String(st.pos)); b.classList.toggle('on', st.pos);
  }
  bind('ppPos', 'click', () => { st.pos = !st.pos; draw(); });
  bind('ppShuf', 'click', () => { st.p = st.p % (PERMS.length - 1) + 1; draw(); });
  draw();
  /* sinusoidal heatmap */
  const svg = $('peSvg'); fitSvg(svg, 0.62);
  function pe() {
    const d = +$('peD').value, L = 32; $('peDO').textContent = d;
    const cw = 320 / d, ch = 200 / L;
    let s = '';
    for (let pos = 0; pos < L; pos++) for (let j = 0; j < d; j++) {
      const v = peValue(pos, j, d);
      s += '<rect x="' + (j * cw).toFixed(2) + '" y="' + (pos * ch).toFixed(2) + '" width="' + cw.toFixed(2) + '" height="' + ch.toFixed(2) + '" data-f="' + (v >= 0 ? 't' : 'c') + '" data-o="' + Math.round(Math.abs(v) * 100) + '"/>';
    }
    svg.innerHTML = '<svg viewBox="0 0 320 200" preserveAspectRatio="none" width="100%" height="100%">' + s + '</svg>';
    svg.querySelectorAll('rect').forEach(r => { r.style.fill = r.dataset.f === 't' ? 'var(--teal)' : 'var(--coral)'; r.style.fillOpacity = String(+r.dataset.o / 100); });
    const dd = 4, ps = [0, 1, 2, 3];
    put($('peTab'), '<div class="scroll"><table class="mat"><thead><tr><th>pos</th><th>sin(pos)</th><th>cos(pos)</th><th>sin(pos/100)</th><th>cos(pos/100)</th></tr></thead><tbody>' + ps.map(p2 => '<tr><th>' + p2 + '</th>' + [0, 1, 2, 3].map(j => '<td>' + fmt(peValue(p2, j, dd), 4) + '</td>').join('') + '</tr>').join('') + '</tbody></table></div>');
  }
  bind('peD', 'input', pe); pe();
  /* learned */
  function lp() {
    const mx = +$('lpMax').value, pos = +$('lpPos').value; $('lpMaxO').textContent = mx; $('lpPosO').textContent = pos;
    const ok = pos < mx;
    put($('lpOut'), '<p>Learned table: nn.Embedding(' + mx + ', d) has rows 0 to ' + (mx - 1) + '. Token at position <b>' + pos + '</b>: <b class="' + (ok ? 'good' : 'bad') + '">' + (ok ? 'row exists, reads a trained vector' : 'no such row, IndexError') + '</b>.</p><p>Sinusoidal formula at position ' + pos + ': <b>defined at any position</b> (no table to run out of), but not guaranteed to behave well at lengths never trained on (extrapolation).</p>');
  }
  bindMany(['lpMax', 'lpPos'], 'input', lp); lp();
}

function initRope() {
  const svg = $('rotSvg'); fitSvg(svg, 1);
  const C = 130, U = 40;
  function rot() {
    const a = +$('rotAng').value; $('rotAngO').textContent = a;
    const v = [2, 1], r = rot2(v, a * RAD), c = Math.cos(a * RAD), s = Math.sin(a * RAD);
    const set = (id, x, y) => { $(id).setAttribute('x2', C + x * U); $(id).setAttribute('y2', C - y * U); };
    set('rotV', v[0], v[1]); set('rotR', r[0], r[1]);
    put($('rotOut'), '<div class="read"><div>cos ' + a + '°<b>' + fmt(c, 3) + '</b></div><div>sin ' + a + '°<b>' + fmt(s, 3) + '</b></div><div>x′ = cos·x − sin·y = ' + fmt(c, 2) + '×2 − ' + fmt(s, 2) + '×1<b>' + fmt(r[0], 3) + '</b></div><div>y′ = sin·x + cos·y = ' + fmt(s, 2) + '×2 + ' + fmt(c, 2) + '×1<b>' + fmt(r[1], 3) + '</b></div><div>length before → after<b>' + fmt(Math.hypot(v[0], v[1]), 3) + ' → ' + fmt(Math.hypot(r[0], r[1]), 3) + '</b></div></div>');
  }
  bind('rotAng', 'input', rot); rot();
  const svg2 = $('rpSvg'); fitSvg(svg2, 1);
  const q0 = [2, 1], k0 = [1, 2], st = { pin: null };
  function rp() {
    const m = +$('rpM').value, n = +$('rpN').value, th = +$('rpT').value;
    $('rpMO').textContent = m; $('rpNO').textContent = n; $('rpTO').textContent = th;
    const qa = m * th, ka = n * th, sc = ropeScore(m, n, th, q0, k0);
    const qr = rot2(q0, qa * RAD), kr = rot2(k0, ka * RAD), C2 = 130, U2 = 38;
    const set = (id, x, y) => { $(id).setAttribute('x2', C2 + x * U2); $(id).setAttribute('y2', C2 - y * U2); };
    set('rpQ', qr[0], qr[1]); set('rpK', kr[0], kr[1]);
    if (!st.pin) st.pin = { m: m, n: n };
    const pinS = ropeScore(st.pin.m, st.pin.n, th, q0, k0);
    const same = (m - n) === (st.pin.m - st.pin.n);
    put($('rpOut'), '<div class="read"><div>q rotated by mθ = ' + m + '×' + th + '°<b>' + fmt(qa, 0) + '°</b></div><div>k rotated by nθ = ' + n + '×' + th + '°<b>' + fmt(ka, 0) + '°</b></div><div>offset (m − n)θ<b>' + fmt((m - n) * th, 0) + '°</b></div><div>score q′·k′ now<b>' + fmt(sc, 3) + '</b></div><div>pinned pair (m=' + st.pin.m + ', n=' + st.pin.n + ') at this θ<b>' + fmt(pinS, 3) + '</b></div></div><p class="' + (same ? 'good' : 'bad') + '">' + (same ? 'Same offset m − n = ' + (m - n) + ' as the pinned pair, so the score is the same (' + fmt(sc, 3) + ' = ' + fmt(pinS, 3) + ').' : 'Offset is ' + (m - n) + ' but the pinned pair had ' + (st.pin.m - st.pin.n) + ', so the score differs.') + '</p>');
  }
  bindMany(['rpM', 'rpN', 'rpT'], 'input', rp);
  bind('rpShiftP', 'click', () => { const m = +$('rpM').value, n = +$('rpN').value; if (m < 20 && n < 20) { $('rpM').value = m + 1; $('rpN').value = n + 1; } rp(); });
  bind('rpShiftM', 'click', () => { const m = +$('rpM').value, n = +$('rpN').value; if (m > 0 && n > 0) { $('rpM').value = m - 1; $('rpN').value = n - 1; } rp(); });
  bind('rpPin', 'click', () => { st.pin = null; rp(); });
  rp();
}

function initBlock() {
  const B = 2, T = 5, d = 8, f = 32;
  const STAGES = [
    { t: 'Input X', sh: [B, T, d], n: 'token embeddings (plus position for a learned or sinusoidal scheme)' },
    { t: 'Multi-head self-attention', sh: [B, T, d], n: 'tokens mix with each other; shape unchanged' },
    { t: 'Add & Norm', sh: [B, T, d], n: 'norm(X + attention(X)): the shortcut adds the input back, then layer norm' },
    { t: 'FFN layer 1 + ReLU', sh: [B, T, f], n: 'Linear d → 4d, applied to every token separately' },
    { t: 'FFN layer 2', sh: [B, T, d], n: 'Linear 4d → d, back to the model width' },
    { t: 'Add & Norm', sh: [B, T, d], n: 'norm(Y + FFN(Y)): block output, ready for the next block' }
  ];
  const st = { i: 0 };
  function draw() {
    let h = '<ol class="steps">';
    STAGES.forEach((s, i) => { h += '<li' + (i === st.i ? ' class="act" aria-current="step"' : '') + '><b>' + (i + 1) + '. ' + s.t + '</b> <span class="shp">(' + s.sh.join(', ') + ')</span><span class="nt">' + s.n + '</span></li>'; });
    put($('bkOut'), h + '</ol>');
    $('bkStage').textContent = 'Step ' + (st.i + 1) + ' of ' + STAGES.length;
    $('bkBack').disabled = st.i === 0; $('bkNext').disabled = st.i === STAGES.length - 1;
  }
  bind('bkBack', 'click', () => { st.i = Math.max(0, st.i - 1); draw(); });
  bind('bkNext', 'click', () => { st.i = Math.min(STAGES.length - 1, st.i + 1); draw(); });
  draw();
  function ln() {
    const x = [0, 1, 2, 3].map(i => numIn('ln' + i)), r = layerNorm(x);
    const dev = x.map(a => a - r.mean);
    put($('lnOut'), '<p>mean = (' + x.map(a => fmt(a, 1)).join(' + ') + ') ÷ 4 = <b>' + fmt(r.mean, 2) + '</b>. Deviations x − mean: ' + vecStr(dev, 2) + '. Variance = (' + dev.map(a => fmt(a * a, 2)).join(' + ') + ') ÷ 4 = <b>' + fmt(r.vari, 2) + '</b>, std = √' + fmt(r.vari, 2) + ' = <b>' + fmt(r.std, 3) + '</b>.</p><div class="read"><div>mean<b>' + fmt(r.mean, 2) + '</b></div><div>variance<b>' + fmt(r.vari, 2) + '</b></div><div>std (√variance)<b>' + fmt(r.std, 3) + '</b></div></div><p>(x − mean) ÷ std = ' + vecStr(r.out, 3) + '</p><p class="note">The result has mean 0 and std 1 for this one token, whatever scale it came in with. (The real layer then multiplies by a learned scale and adds a learned shift.)</p>');
  }
  bindMany(['ln0', 'ln1', 'ln2', 'ln3'], 'input', ln); ln();
}

/* ===== drills ===== */
function fmtList(a, n) { return a.map(x => fmt(x, n)).join(', '); }
function checkNums(inputStr, truth, tolExact, approxTruth, tolApprox) {
  const got = parseNums(inputStr.replace(/−/g, '-'));
  if (got.length !== truth.length) return false;
  return got.every((g, i) => Math.abs(g - truth[i]) <= tolExact || (approxTruth && Math.abs(g - approxTruth[i]) <= tolApprox));
}
function drillA() {
  let cur = null, seed = Date.now() % 100000;
  function newP() {
    seed += 1; cur = genA(rng(seed));
    const p = cur;
    put($('dAProb'), '<p>Three tokens, each a 2-number vector, form X. The scores use d_k = 1, so there is nothing to divide by.</p><div class="scroll"><table class="mat"><thead><tr><th></th><th>x</th></tr></thead><tbody>' + p.X.map((x, i) => '<tr><th>token ' + (i + 1) + '</th><td>' + vecStr(x, 0) + '</td></tr>').join('') + '</tbody></table></div><p>w_q = ' + vecStr(p.wq, 0) + ', w_k = ' + vecStr(p.wk, 0) + ', w_v = ' + vecStr(p.wv, 0) + ' (each x·w gives one number). Causal self-attention. Find q, k, v, then the three outputs, then the output of token ' + (p.t + 1) + ' if the mask were removed.</p>');
    ['dAq', 'dAk', 'dAv', 'dAo', 'dAn'].forEach(id => { $(id).value = ''; });
    $('dAFb').innerHTML = ''; $('dASol').innerHTML = '';
  }
  function check() {
    if (!cur) return;
    const p = cur, ap = causalSolve(p.q, p.k, p.v, true), ex = causalSolve(p.q, p.k, p.v, false);
    const nmA = noMaskRow(p.q, p.k, p.v, p.t, true), nmE = noMaskRow(p.q, p.k, p.v, p.t, false);
    const res = [
      ['q', checkNums($('dAq').value, p.q, 1e-9)],
      ['k', checkNums($('dAk').value, p.k, 1e-9)],
      ['v', checkNums($('dAv').value, p.v, 1e-9)],
      ['outputs', checkNums($('dAo').value, ex.O, 0.15, ap.O, 0.05)],
      ['no-mask token ' + (p.t + 1), checkNums($('dAn').value, [nmE.o], 0.15, [nmA.o], 0.05)]
    ];
    put($('dAFb'), res.map(r => '<span class="pill ' + (r[1] ? 'pi' : 'pp') + '">' + r[0] + ': ' + (r[1] ? 'correct' : 'check again') + '</span>').join(' '));
  }
  function sol() {
    if (!cur) return;
    const p = cur, L = ['1', '2', '3'], ap = causalSolve(p.q, p.k, p.v, true), ex = causalSolve(p.q, p.k, p.v, false);
    const nmA = noMaskRow(p.q, p.k, p.v, p.t, true), nmE = noMaskRow(p.q, p.k, p.v, p.t, false);
    const arith = p.X.map((x, i) => '<tr><th>token ' + (i + 1) + '</th><td>' + x[0] + '×' + p.wq[0] + ' + ' + x[1] + '×' + p.wq[1] + ' = ' + p.q[i] + '</td><td>' + x[0] + '×' + p.wk[0] + ' + ' + x[1] + '×' + p.wk[1] + ' = ' + p.k[i] + '</td><td>' + x[0] + '×' + p.wv[0] + ' + ' + x[1] + '×' + p.wv[1] + ' = ' + p.v[i] + '</td></tr>').join('');
    put($('dASol'), '<div class="diff"><h4>Solution</h4><div class="scroll"><table class="mat wide"><thead><tr><th></th><th>q = x·w_q</th><th>k = x·w_k</th><th>v = x·w_v</th></tr></thead><tbody>' + arith + '</tbody></table></div><p>q = ' + vecStr(p.q, 0) + ', k = ' + vecStr(p.k, 0) + ', v = ' + vecStr(p.v, 0) + '</p><p>Scores q<sub>i</sub>k<sub>j</sub>, then masked:</p>' + matTable(ap.M, L, L, { n: 0 }) +
      '<p>e<sup>score</sup> (approx table e¹≈2.7, e²≈7; masked entries are 0) and row sums: ' + ap.E.map((r, i) => 'row ' + (i + 1) + ': ' + fmtList(r, 1) + ' → ' + fmt(ap.Z[i], 1)).join('; ') + '</p>' +
      '<p>Attention matrix (approx):</p>' + matTable(ap.A, L, L, { heat: true, sums: true }) +
      '<p>Outputs: approx ' + vecStr(ap.O, 2) + ', exact ' + vecStr(ex.O, 2) + '</p>' +
      '<p>No mask, token ' + (p.t + 1) + ': scores ' + vecStr(nmA.s, 0) + ', weights ' + vecStr(nmA.a, 2) + ', output approx ' + fmt(nmA.o, 2) + ', exact ' + fmt(nmE.o, 2) + '</p></div>');
  }
  bind('dANew', 'click', newP); bind('dACheck', 'click', check); bind('dASolB', 'click', sol);
  newP();
}
function drillB() {
  let cur = null, seed = (Date.now() + 17) % 100000, pick = null;
  function newP() {
    seed += 1; cur = genB(rng(seed)); pick = null;
    const p = cur;
    put($('dBProb'), '<p>RoPE with θ = <b>' + p.th + '°</b> per position. Before rotation q = k = (1, 0). Pair 1: query at position m = <b>' + p.m1 + '</b>, key at n = <b>' + p.n1 + '</b>. Pair 2: m = <b>' + p.m2 + '</b>, n = <b>' + p.n2 + '</b>.</p><p>Is the attention score the same for the two pairs? Then give the score of pair 1 (2 decimals).</p>');
    $('dBInp').value = ''; $('dBFb').innerHTML = ''; $('dBSol').innerHTML = '';
    document.querySelectorAll('#dBYN button').forEach(b => { b.classList.remove('on'); b.setAttribute('aria-pressed', 'false'); });
  }
  document.querySelectorAll('#dBYN button').forEach(b => b.addEventListener('click', () => {
    pick = b.dataset.v === 'yes';
    document.querySelectorAll('#dBYN button').forEach(x => { const on = x === b; x.classList.toggle('on', on); x.setAttribute('aria-pressed', String(on)); });
  }));
  function check() {
    if (!cur) return;
    const p = cur, got = parseNums(($('dBInp').value || '').replace(/−/g, '-'));
    const ok1 = pick === p.same, ok2 = got.length === 1 && Math.abs(got[0] - p.s1) <= 0.011;
    put($('dBFb'), '<span class="pill ' + (ok1 ? 'pi' : 'pp') + '">same score: ' + (pick === null ? 'pick yes or no' : ok1 ? 'correct' : 'check again') + '</span> <span class="pill ' + (ok2 ? 'pi' : 'pp') + '">pair 1 score: ' + (ok2 ? 'correct' : 'check again') + '</span>');
  }
  function sol() {
    if (!cur) return;
    const p = cur;
    put($('dBSol'), '<div class="diff"><h4>Solution</h4><p>Offsets: pair 1 has m − n = ' + (p.m1 - p.n1) + ', pair 2 has m − n = ' + (p.m2 - p.n2) + '. ' + (p.same ? 'Same offset, so the score is the same.' : 'Different offsets, so the scores differ (pair 2 scores ' + fmt(p.s2, 2) + ').') + '</p><p>Score = cos((m − n)θ) = cos(' + (p.m1 - p.n1) + ' × ' + p.th + '°) = cos(' + ((p.m1 - p.n1) * p.th) + '°) = <b>' + fmt(p.s1, 2) + '</b>.</p></div>');
  }
  bind('dBNew', 'click', newP); bind('dBCheck', 'click', check); bind('dBSolB', 'click', sol);
  newP();
}
function questionC(p) {
  const base = 'Batch B = ' + p.B + ', T = ' + p.T + ' tokens, model width d = ' + p.d + ', h = ' + p.h + ' heads.';
  switch (p.type) {
    case 'qshape': return base + ' After the reshape and transpose, what is the shape of Q? (4 numbers)';
    case 'scores': return base + ' What is the shape of the score tensor Q Kᵀ? (4 numbers)';
    case 'headout': return base + ' What is the shape of A V before the heads are merged? (4 numbers)';
    case 'weights': return base + ' How many numbers are in the full attention-weight tensor? (1 number)';
    case 'params': return 'Model width d = ' + p.d + ', h = ' + p.h + ' heads, counting weights only, no biases. How many weights in W_q, W_k, W_v and W_o together? (1 number)';
    case 'merged': return base + ' After the heads are concatenated, what is the shape? (3 numbers)';
    default: return 'Model width d = ' + p.d + ', h = ' + p.h + ' heads. What is d_k per head, the number you divide by the square root of? (1 number)';
  }
}
function drillC() {
  let cur = null, seed = (Date.now() + 91) % 100000;
  function newP() { seed += 1; cur = genC(rng(seed)); put($('dCProb'), '<p>' + questionC(cur) + '</p>'); $('dCInp').value = ''; $('dCFb').innerHTML = ''; $('dCSol').innerHTML = ''; }
  function check() {
    if (!cur) return;
    const a = answerC(cur), got = parseNums($('dCInp').value), ok = got.length === a.length && got.every((g, i) => g === a[i]);
    put($('dCFb'), '<span class="pill ' + (ok ? 'pi' : 'pp') + '">' + (ok ? 'correct' : 'check again') + '</span>');
  }
  function why(p) {
    switch (p.type) {
      case 'qshape': return 'Q starts as (B, T, d) = (' + [p.B, p.T, p.d].join(', ') + '). Cut d into h pieces of d/h = ' + p.dk + ': (B, T, h, d/h). Swap axes 1 and 2 so heads sit next to the batch: (B, h, T, d/h).';
      case 'scores': return 'Every head compares every token with every token: (B, h, T, d/h) times (B, h, d/h, T) gives (B, h, T, T).';
      case 'headout': return 'The weights (B, h, T, T) times V (B, h, T, d/h) give (B, h, T, d/h). The T × T part is used up by the multiplication.';
      case 'weights': return 'The weight tensor is (B, h, T, T), so count = B × h × T × T = ' + p.B + ' × ' + p.h + ' × ' + p.T + ' × ' + p.T + '.';
      case 'params': return 'Four d × d matrices (W_q, W_k, W_v, W_o), so 4 × d² = 4 × ' + p.d + '² (the paper convention, counting weights only).';
      case 'merged': return 'Swap axes back to (B, T, h, d/h), then glue the h pieces of size d/h: h × d/h = d, giving (B, T, d).';
      default: return 'The h heads share the width d equally, so d_k = d ÷ h = ' + p.d + ' ÷ ' + p.h + '.';
    }
  }
  function sol() { if (!cur) return; put($('dCSol'), '<div class="diff"><h4>Solution</h4><p>Answer: <b>' + answerC(cur).join(', ') + '</b></p><p>' + why(cur) + '</p></div>'); }
  bind('dCNew', 'click', newP); bind('dCCheck', 'click', check); bind('dCSolB', 'click', sol);
  newP();
}

function initCopy() {
  document.querySelectorAll('[data-copy]').forEach(b => {
    b.addEventListener('click', () => {
      const src = document.getElementById(b.dataset.copy);
      const text = src ? src.textContent : '';
      const done = ok => { b.textContent = ok ? 'Copied' : 'Select and copy'; setTimeout(() => { b.textContent = 'Copy'; }, 1500); };
      try {
        navigator.clipboard.writeText(text).then(() => done(true), () => done(false));
      } catch (e) { done(false); }
    });
  });
}

if (hasDoc) {
  [initHero, initTokens, initBefore, initDot, initQKV, initAttn, initScale, initMLP, initMask, initHeads, initPosition, initRope, initBlock, drillA, drillB, drillC, initCopy].forEach(f => {
    try { f(); } catch (e) { if (typeof console !== 'undefined') console.error(f.name, e); }
  });
}
if (typeof module !== 'undefined') {
  module.exports = { sum, dot, fmt, softmax, attention, causalSolve, noMaskRow, rng, genA, rot2, ropeScore, genB, shapeTrace, genC, answerC, parseNums, peValue, layerNorm, permute, selfAttnVec, addPos, checkNums, questionC, expA };
}
}
