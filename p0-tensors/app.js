{
'use strict';
/* ---------- pure functions (tested in node, no DOM) ---------- */
const prod = a => a.reduce((x, y) => x * y, 1);
const fmt = s => '(' + s.join(', ') + (s.length === 1 ? ',' : '') + ')';
const BYTES = { float64: 8, float32: 4, float16: 2, int64: 8, int32: 4, bool: 1 };
const memBytes = (shape, dtype) => prod(shape) * BYTES[dtype];
function parseShape(str) {
  if (typeof str !== 'string' || str.trim() === '') return null;
  const t = str.replace(/[()\[\]\s]/g, '');
  if (t === '') return [];
  const out = t.split(',').filter(x => x !== '').map(Number);
  if (out.some(v => !Number.isInteger(v) || v < 0)) return null;
  return out;
}
function parseSpec(str) { // reshape spec, allows one -1
  if (typeof str !== 'string' || str.trim() === '') return null;
  const t = str.replace(/[()\[\]\s]/g, '');
  if (t === '') return null;
  const out = t.split(',').filter(x => x !== '').map(Number);
  if (out.some(v => !Number.isInteger(v) || v < -1)) return null;
  return out;
}
const sameShape = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const norm = (d, r) => (d < 0 ? d + r : d);

function inferDtype(kinds) { // kinds: array of 'int' | 'float' | 'bool' (what torch.tensor(list) does)
  if (kinds.includes('float')) return 'float32';
  if (kinds.includes('int')) return 'int64';
  return 'bool';
}

function broadcast(a, b) {
  const n = Math.max(a.length, b.length), rows = [];
  let ok = true;
  for (let k = 0; k < n; k++) {
    const x = k < a.length ? a[a.length - 1 - k] : null;
    const y = k < b.length ? b[b.length - 1 - k] : null;
    let status, r;
    if (x === null) { status = 'pad'; r = y; }
    else if (y === null) { status = 'pad'; r = x; }
    else if (x === y) { status = 'same'; r = x; }
    else if (x === 1) { status = 'stretch'; r = y; }
    else if (y === 1) { status = 'stretch'; r = x; }
    else { status = 'fail'; r = null; ok = false; }
    rows.unshift({ x, y, status, r });
  }
  return { ok, result: ok ? rows.map(r => r.r) : null, rows };
}

function matmulShape(a, b) {
  if (a.length === 0 || b.length === 0) return { ok: false, msg: '@ needs rank 1 or more' };
  if (a.length === 1 && b.length === 1) {
    return a[0] === b[0] ? { ok: true, shape: [], inner: [a[0], b[0]] }
      : { ok: false, msg: 'inner sizes differ: ' + a[0] + ' vs ' + b[0], inner: [a[0], b[0]] };
  }
  const a2 = a.length === 1 ? [1, a[0]] : a, b2 = b.length === 1 ? [b[0], 1] : b;
  const m = a2[a2.length - 2], n = a2[a2.length - 1], n2 = b2[b2.length - 2], p = b2[b2.length - 1];
  if (n !== n2) return { ok: false, msg: 'inner sizes differ: ' + n + ' vs ' + n2, inner: [n, n2] };
  const bb = broadcast(a2.slice(0, -2), b2.slice(0, -2));
  if (!bb.ok) return { ok: false, msg: 'batch dimensions do not broadcast', inner: [n, n2] };
  let shape = bb.result.slice();
  if (a.length > 1) shape.push(m);
  if (b.length > 1) shape.push(p);
  return { ok: true, shape, inner: [n, n2] };
}

function inferShape(numel, spec) {
  const neg = spec.filter(v => v === -1).length;
  if (neg > 1) return { ok: false, msg: 'only one -1 is allowed' };
  const known = prod(spec.filter(v => v !== -1));
  if (neg === 1) {
    if (known === 0 || numel % known !== 0) return { ok: false, msg: numel + ' numbers cannot be split into groups of ' + known };
    return { ok: true, shape: spec.map(v => (v === -1 ? numel / known : v)) };
  }
  if (known !== numel) return { ok: false, msg: fmt(spec) + ' holds ' + known + ' numbers but the tensor has ' + numel };
  return { ok: true, shape: spec.slice() };
}
function permuteShape(shape, perm) {
  const r = shape.length;
  const p = perm.map(d => norm(d, r));
  if (p.length !== r || new Set(p).size !== r || p.some(d => d < 0 || d >= r)) return null;
  return p.map(d => shape[d]);
}
function transposeShape(shape, a, b) {
  const r = shape.length, i = norm(a, r), j = norm(b, r);
  if (i < 0 || j < 0 || i >= r || j >= r) return null;
  const s = shape.slice(); s[i] = shape[j]; s[j] = shape[i]; return s;
}
function reduceShape(shape, dim, keepdim) {
  const r = shape.length, d = norm(dim, r);
  if (d < 0 || d >= r) return null;
  const s = shape.slice();
  if (keepdim) s[d] = 1; else s.splice(d, 1);
  return s;
}
function flattenShape(shape, start) {
  const s = norm(start, shape.length);
  return shape.slice(0, s).concat([prod(shape.slice(s))]);
}

/* ---- strides: memory as one strip ---- */
let _sid = 0;
function contigStrides(shape) {
  const s = new Array(shape.length); let a = 1;
  for (let i = shape.length - 1; i >= 0; i--) { s[i] = a; a *= Math.max(shape[i], 1); }
  return s;
}
function mkT(shape) {
  return { store: Array.from({ length: prod(shape) }, (_, i) => i), sid: ++_sid, shape: shape.slice(), strides: contigStrides(shape) };
}
function isContig(t) {
  let a = 1;
  for (let i = t.shape.length - 1; i >= 0; i--) { if (t.shape[i] !== 1 && t.strides[i] !== a) return false; a *= t.shape[i]; }
  return true;
}
function viewStrides(oldShape, oldStr, newShape) { // the rule PyTorch uses for .view
  if (oldShape.length === 0) return contigStrides(newShape);
  const ns = new Array(newShape.length);
  let vd = newShape.length - 1, chunk = oldStr[oldStr.length - 1], tn = 1, vn = 1;
  for (let td = oldShape.length - 1; td >= 0; td--) {
    tn *= oldShape[td];
    if (td === 0 || (oldShape[td - 1] !== 1 && oldStr[td - 1] !== tn * chunk)) {
      while (vd >= 0 && (vn < tn || newShape[vd] === 1)) { ns[vd] = vn * chunk; vn *= newShape[vd]; vd--; }
      if (vn !== tn) return null;
      if (td > 0) { chunk = oldStr[td - 1]; tn = 1; vn = 1; }
    }
  }
  return vd !== -1 ? null : ns;
}
function readOrder(t) { // storage positions visited when reading the tensor row by row
  const n = prod(t.shape), out = [], idx = new Array(t.shape.length).fill(0);
  for (let k = 0; k < n; k++) {
    let off = 0;
    for (let d = 0; d < idx.length; d++) off += idx[d] * t.strides[d];
    out.push(off);
    for (let d = idx.length - 1; d >= 0; d--) { idx[d]++; if (idx[d] < t.shape[d]) break; idx[d] = 0; }
  }
  return out;
}
const VIEW_MSG = "view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.";
function tView(t, spec) {
  const inf = inferShape(prod(t.shape), spec);
  if (!inf.ok) return { ok: false, msg: 'shape is invalid for input of size ' + prod(t.shape) + ' (' + inf.msg + ')' };
  const st = viewStrides(t.shape, t.strides, inf.shape);
  if (!st) return { ok: false, msg: VIEW_MSG };
  return { ok: true, t: { store: t.store, sid: t.sid, shape: inf.shape, strides: st }, copied: false };
}
function tContiguous(t) {
  if (isContig(t)) return { t, copied: false };
  return { t: { store: readOrder(t).map(o => t.store[o]), sid: ++_sid, shape: t.shape.slice(), strides: contigStrides(t.shape) }, copied: true };
}
function tReshape(t, spec) {
  const v = tView(t, spec);
  if (v.ok) return v;
  const inf = inferShape(prod(t.shape), spec);
  if (!inf.ok) return { ok: false, msg: v.msg };
  const c = tContiguous(t);
  const w = tView(c.t, spec);
  return { ok: true, t: w.t, copied: true };
}
function tTranspose(t, a, b) {
  const r = t.shape.length, i = norm(a, r), j = norm(b, r);
  const shape = t.shape.slice(), strides = t.strides.slice();
  [shape[i], shape[j]] = [shape[j], shape[i]];
  [strides[i], strides[j]] = [strides[j], strides[i]];
  return { ok: true, t: { store: t.store, sid: t.sid, shape, strides }, copied: false };
}
function ndPermute(data, shape, perm) { // copy-based permute of flat data, for checking head splits
  const nshape = perm.map(p => shape[p]), st = contigStrides(shape), pst = perm.map(p => st[p]);
  const out = [], idx = new Array(shape.length).fill(0), n = prod(nshape);
  for (let k = 0; k < n; k++) {
    let off = 0;
    for (let d = 0; d < idx.length; d++) off += idx[d] * pst[d];
    out.push(data[off]);
    for (let d = idx.length - 1; d >= 0; d--) { idx[d]++; if (idx[d] < nshape[d]) break; idx[d] = 0; }
  }
  return { data: out, shape: nshape };
}
function splitHeads(T, d, h) { // one sentence, features labelled 0..T*d-1; right way vs wrong way
  const dk = d / h, data = Array.from({ length: T * d }, (_, i) => i);
  const right = ndPermute(data, [1, T, h, dk], [0, 2, 1, 3]);
  return { right: right.data, wrong: data.slice(), shape: [1, h, T, dk] };
}
function mhaTrace(B, T, d, h) {
  const dk = d / h;
  const sc = matmulShape([B, h, T, dk], [B, h, dk, T]);
  const ov = matmulShape(sc.shape, [B, h, T, dk]);
  return [
    { code: 'x                                  # input', shape: [B, T, d], sym: '(B, T, d)', note: 'B sentences, T tokens each, d numbers per token.' },
    { code: 'x.reshape(B, T, h, d // h)', shape: [B, T, h, dk], sym: '(B, T, h, d/h)', note: 'Cut each token\'s d numbers into h pieces of d/h. Nothing moves yet; only the labels change.' },
    { code: '.transpose(1, 2)', shape: [B, h, T, dk], sym: '(B, h, T, d/h)', note: 'Swap axis 1 and axis 2 so each head owns a (T, d/h) block. Only strides change.' },
    { code: 'Q @ K.transpose(-2, -1)', shape: sc.shape, sym: '(B, h, T, T)', note: 'K^T is (B, h, d/h, T). Inner sizes d/h = d/h match. One T-by-T score table per head.' },
    { code: 'scores.softmax(dim=-1)', shape: sc.shape, sym: '(B, h, T, T)', note: 'Same shape. Each row of each table now sums to 1.' },
    { code: 'weights @ V', shape: ov.shape, sym: '(B, h, T, d/h)', note: '(T, T) times (T, d/h) is (T, d/h). Inner sizes T = T.' },
    { code: '.transpose(1, 2)', shape: [B, T, h, dk], sym: '(B, T, h, d/h)', note: 'Heads move back next to d/h. Memory is now out of order.' },
    { code: '.reshape(B, T, d)', shape: [B, T, d], sym: '(B, T, d)', note: 'Merge h and d/h. Must be reshape (or .contiguous().view): the transposed tensor is not contiguous.' }
  ];
}

/* ---- slicing ---- */
function parseAxis(s, len) {
  s = String(s).trim();
  if (s === '') return { ok: false, msg: 'empty' };
  if (!s.includes(':')) {
    let i = Number(s);
    if (!Number.isInteger(i)) return { ok: false, msg: 'not an integer' };
    if (i < 0) i += len;
    if (i < 0 || i >= len) return { ok: false, msg: 'index out of range for size ' + len };
    return { ok: true, kind: 'int', idx: [i] };
  }
  const parts = s.split(':').map(x => x.trim());
  if (parts.length > 3) return { ok: false, msg: 'too many colons' };
  const num = x => (x === '' || x === undefined ? null : Number(x));
  let [a, b, c] = [num(parts[0]), num(parts[1]), num(parts[2])];
  if ([a, b, c].some(v => v !== null && !Number.isInteger(v))) return { ok: false, msg: 'not an integer' };
  const step = c === null ? 1 : c;
  if (step <= 0) return { ok: false, msg: 'step must be greater than zero' };
  const cl = v => Math.min(Math.max(v < 0 ? v + len : v, 0), len);
  const start = a === null ? 0 : cl(a), stop = b === null ? len : cl(b);
  const idx = [];
  for (let i = start; i < stop; i += step) idx.push(i);
  return { ok: true, kind: 'slice', idx };
}
function applyBasic(mat, rs, cs) {
  const R = mat.length, C = mat[0].length;
  const r = parseAxis(rs, R), c = parseAxis(cs, C);
  if (!r.ok) return { ok: false, msg: 'rows: ' + r.msg };
  if (!c.ok) return { ok: false, msg: 'columns: ' + c.msg };
  const cells = [];
  r.idx.forEach(i => c.idx.forEach(j => cells.push([i, j])));
  const nested = r.idx.map(i => c.idx.map(j => mat[i][j]));
  let shape = [], values, show;
  if (r.kind === 'slice') shape.push(r.idx.length);
  if (c.kind === 'slice') shape.push(c.idx.length);
  if (r.kind === 'int' && c.kind === 'int') { values = [nested[0][0]]; show = nested[0][0]; }
  else if (r.kind === 'int') { values = nested[0]; show = nested[0]; }
  else if (c.kind === 'int') { values = nested.map(x => x[0]); show = values; }
  else { values = nested.flat(); show = nested; }
  return { ok: true, shape, values, show, cells };
}
function specCode(sp) {
  if (sp.k === 'basic') return 'a[' + sp.r + ', ' + sp.c + ']';
  if (sp.k === 'pairs') return 'a[[' + sp.ri.join(', ') + '], [' + sp.ci.join(', ') + ']]';
  if (sp.k === 'rows') return 'a[[' + sp.ri.join(', ') + ']]';
  return 'a[a > ' + sp.t + ']';
}
function evalSpec(mat, sp) {
  if (sp.k === 'basic') return applyBasic(mat, sp.r, sp.c);
  if (sp.k === 'pairs') { const v = sp.ri.map((i, n) => mat[i][sp.ci[n]]); return { ok: true, shape: [v.length], values: v, cells: sp.ri.map((i, n) => [i, sp.ci[n]]) }; }
  if (sp.k === 'rows') { const C = mat[0].length; return { ok: true, shape: [sp.ri.length, C], values: sp.ri.flatMap(i => mat[i]), cells: sp.ri.flatMap(i => mat[i].map((_, j) => [i, j])) }; }
  const cells = [], v = [];
  mat.forEach((row, i) => row.forEach((x, j) => { if (x > sp.t) { cells.push([i, j]); v.push(x); } }));
  return { ok: true, shape: [v.length], values: v, cells };
}

/* ---- reductions on a matrix ---- */
function reduce2D(mat, op, dim, keepdim) {
  const R = mat.length, C = mat[0].length;
  const red = list => {
    if (op === 'sum') return list.reduce((a, b) => a + b, 0);
    if (op === 'mean') return list.reduce((a, b) => a + b, 0) / list.length;
    if (op === 'max') return Math.max(...list);
    return list.indexOf(Math.max(...list)); // argmax: first maximal value
  };
  if (dim === null) {
    const v = red(mat.flat());
    return { shape: keepdim ? [1, 1] : [], values: [v], groups: [mat.flat().map((_, k) => [Math.floor(k / C), k % C])] };
  }
  if (dim === 0) {
    const vals = Array.from({ length: C }, (_, j) => red(mat.map(r => r[j])));
    return { shape: keepdim ? [1, C] : [C], values: vals, groups: vals.map((_, j) => mat.map((_, i) => [i, j])) };
  }
  const vals = mat.map(r => red(r));
  return { shape: keepdim ? [R, 1] : [R], values: vals, groups: vals.map((_, i) => mat[0].map((_, j) => [i, j])) };
}
function rowNormalize(x, keepdim) { // divide each row by its sum; keepdim=false divides columns by row sums (the bug)
  const s = x.map(r => r.reduce((a, b) => a + b, 0));
  return x.map((r, i) => r.map((v, j) => v / (keepdim ? s[i] : s[j])));
}
function pairDiff(pred, y, yIsColumn) { // pred is (B,1); y is (B,1) or (B,)
  if (yIsColumn) return pred.map((p, i) => [p - y[i]]);
  return pred.map(p => y.map(t => p - t));
}
const meanSq = m => m.flat().reduce((a, v) => a + v * v, 0) / m.flat().length;

function oneHotLoop(labels, C0) {
  const C = C0 || Math.max(...labels) + 1, y = labels.map(() => new Array(C).fill(0));
  for (let i = 0; i < labels.length; i++) y[i][labels[i]] = 1;
  return y;
}
function oneHotIndex(labels, C0) { // y = zeros(N, C); y[arange(N), labels] = 1
  const N = labels.length, C = C0 || Math.max(...labels) + 1;
  const y = Array.from({ length: N }, () => new Array(C).fill(0));
  const rows = Array.from({ length: N }, (_, i) => i);
  rows.forEach((r, k) => { y[r][labels[k]] = 1; });
  return y;
}

/* ---- drills ---- */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const ri = (rng, lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
const pick = (rng, arr) => arr[Math.floor(rng() * arr.length)];

function applyOp(shape, op) {
  const r = shape.length;
  switch (op.t) {
    case 'T': return transposeShape(shape, op.a, op.b);
    case 'P': return permuteShape(shape, op.p);
    case 'R': { const i = inferShape(prod(shape), op.spec); return i.ok ? i.shape : null; }
    case 'F': return flattenShape(shape, op.s);
    case 'U': return (op.d >= -(r + 1) && op.d <= r) ? (() => { const d = op.d < 0 ? op.d + r + 1 : op.d, s = shape.slice(); s.splice(d, 0, 1); return s; })() : null;
    case 'Q': { const d = norm(op.d, r); if (d < 0 || d >= r) return null; const s = shape.slice(); if (s[d] === 1) s.splice(d, 1); return s; }
    case 'S': case 'M': return reduceShape(shape, op.d, !!op.k);
    case 'X': case 'A': return reduceShape(shape, op.d, false);
    case 'I0': return r >= 1 ? shape.slice(1) : null;
    case 'IL': return r >= 1 ? shape.slice(0, -1) : null;
    case 'IS': return r >= 2 ? [shape[0], 1].concat(shape.slice(2)) : null;
    case 'MM': return shape.slice(0, -1).concat([op.q]);
  }
  return null;
}
function opCode(op) {
  switch (op.t) {
    case 'T': return 'x = x.transpose(' + op.a + ', ' + op.b + ')';
    case 'P': return 'x = x.permute(' + op.p.join(', ') + ')';
    case 'R': return 'x = x.reshape(' + op.spec.join(', ') + ')';
    case 'F': return 'x = x.flatten(' + op.s + ')';
    case 'U': return 'x = x.unsqueeze(' + op.d + ')';
    case 'Q': return 'x = x.squeeze(' + op.d + ')';
    case 'S': return 'x = x.sum(dim=' + op.d + (op.k ? ', keepdim=True' : '') + ')';
    case 'M': return 'x = x.mean(dim=' + op.d + (op.k ? ', keepdim=True' : '') + ')';
    case 'X': return 'x = x.max(dim=' + op.d + ').values';
    case 'A': return 'x = x.argmax(dim=' + op.d + ')';
    case 'I0': return 'x = x[0]';
    case 'IL': return 'x = x[..., 0]';
    case 'IS': return 'x = x[:, 0:1]';
    case 'MM': return 'x = x @ W    # W has shape (' + op.n + ', ' + op.q + ')';
  }
}
function opWhy(shape, op, out) {
  const r = shape.length;
  switch (op.t) {
    case 'T': return 'swap the sizes at axes ' + norm(op.a, r) + ' and ' + norm(op.b, r);
    case 'P': return 'new shape lists the old sizes of axes (' + op.p.map(d => norm(d, r)).join(', ') + ') in that order';
    case 'R': return 'same ' + prod(shape) + ' numbers regrouped' + (op.spec.includes(-1) ? '; -1 = ' + prod(shape) + ' / ' + prod(op.spec.filter(v => v !== -1)) + ' = ' + out[op.spec.indexOf(-1)] : '');
    case 'F': return 'merge axes ' + norm(op.s, r) + ' to the end into one';
    case 'U': return 'insert a size-1 axis at position ' + (op.d < 0 ? op.d + r + 1 : op.d);
    case 'Q': return shape[norm(op.d, r)] === 1 ? 'axis ' + norm(op.d, r) + ' has size 1, so it is removed' : 'axis ' + norm(op.d, r) + ' has size ' + shape[norm(op.d, r)] + ' (not 1), so squeeze does nothing';
    case 'S': case 'M': return 'axis ' + norm(op.d, r) + ' collapses' + (op.k ? ' to size 1 (keepdim)' : ' and disappears');
    case 'X': case 'A': return 'axis ' + norm(op.d, r) + ' collapses and disappears';
    case 'I0': return 'integer index removes axis 0';
    case 'IL': return 'integer index removes the last axis';
    case 'IS': return 'the slice 0:1 keeps axis 1 with size 1';
    case 'MM': return 'last size ' + shape[r - 1] + ' must equal W\'s rows; it becomes ' + op.q;
  }
}
function shapeSeq(start, ops) {
  const steps = []; let cur = start.slice();
  for (const op of ops) {
    const nx = applyOp(cur, op);
    steps.push({ op, from: cur, to: nx });
    if (!nx) break;
    cur = nx;
  }
  return { final: steps.length && steps[steps.length - 1].to ? steps[steps.length - 1].to : null, steps };
}
function randOp(shape, rng, isInt) {
  const r = shape.length, last = shape[r - 1], neg = () => rng() < 0.3;
  const dimArg = () => { const d = ri(rng, 0, r - 1); return neg() ? d - r : d; };
  const cand = [];
  if (r >= 2) cand.push(() => { let a = ri(rng, 0, r - 1), b = ri(rng, 0, r - 1); while (b === a) b = ri(rng, 0, r - 1); return { t: 'T', a: neg() ? a - r : a, b: neg() ? b - r : b }; });
  if (r >= 3) cand.push(() => { let p; do { p = shape.map((_, i) => i).sort(() => rng() - 0.5); } while (p.every((v, i) => v === i)); return { t: 'P', p }; });
  if (r >= 2) cand.push(() => ({ t: 'F', s: ri(rng, 0, r - 2) }), () => ({ t: 'R', spec: [shape[0], -1] }));
  cand.push(() => ({ t: 'R', spec: [-1] }));
  if (shape.some(v => v % 2 === 0 && v >= 4)) cand.push(() => { const i = pick(rng, shape.map((v, k) => (v % 2 === 0 && v >= 4 ? k : -1)).filter(k => k >= 0)); const spec = shape.slice(0, i).concat([2, shape[i] / 2], shape.slice(i + 1)); spec[spec.length - 1] = -1; return { t: 'R', spec }; });
  cand.push(() => ({ t: 'U', d: ri(rng, 0, r) }));
  if (shape.includes(1)) cand.push(() => ({ t: 'Q', d: shape.indexOf(1) }));
  if (r >= 2) cand.push(() => ({ t: 'S', d: dimArg(), k: rng() < 0.5 }), () => ({ t: 'X', d: dimArg() }), () => ({ t: 'A', d: dimArg() }), () => ({ t: 'I0' }), () => ({ t: 'IL' }), () => ({ t: 'IS' }));
  // mean and matmul need floats; argmax returns int64, so they are never placed after it
  if (!isInt) {
    if (r >= 2) cand.push(() => ({ t: 'M', d: dimArg(), k: rng() < 0.5 }));
    cand.push(() => ({ t: 'MM', n: last, q: pick(rng, [2, 3, 5, 6].filter(q => q !== last)) }));
  }
  for (let tries = 0; tries < 30; tries++) {
    const op = pick(rng, cand)();
    const out = applyOp(shape, op);
    if (out && out.length >= 1 && out.length <= 5 && !(op.t === 'R' && op.spec.length === shape.length && sameShape(out, shape))) return op;
  }
  return { t: 'R', spec: [-1] };
}
function genShapeDrill(rng) {
  const start = Array.from({ length: ri(rng, 3, 4) }, () => pick(rng, [2, 3, 4, 5, 6]));
  const ops = []; let cur = start, isInt = false;
  while (ops.length < 3) {
    const op = randOp(cur, rng, isInt), nx = applyOp(cur, op);
    ops.push(op); cur = nx;
    if (op.t === 'A') isInt = true;
  }
  return { start, ops, ...shapeSeq(start, ops) };
}
function genBcastDrill(rng) {
  const rank = ri(rng, 2, 4);
  const base = Array.from({ length: rank }, () => pick(rng, [2, 3, 4, 5]));
  const mk = () => { const s = base.map(v => (rng() < 0.4 ? 1 : v)); return s.slice(ri(rng, 0, Math.min(1, rank - 1))); };
  let a = mk(), b = mk();
  if (rng() < 0.7) {
    const side = rng() < 0.5 ? a : b;
    const k = ri(rng, 0, side.length - 1);
    side[k] = side[k] === 1 ? pick(rng, [2, 3]) : side[k] + pick(rng, [1, 2]);
    if (side[k] === 1) side[k] = 2;
  }
  return { a, b, ...broadcast(a, b) };
}
function genSliceDrill(rng) {
  const R = pick(rng, [3, 4]), C = pick(rng, [4, 5]);
  const mat = Array.from({ length: R }, () => Array.from({ length: C }, () => ri(rng, 0, 9)));
  const i = ri(rng, 0, R - 1), j = ri(rng, 0, C - 1), i2 = ri(rng, 0, R - 2), j2 = ri(rng, 0, C - 2);
  const kinds = [
    () => ({ k: 'basic', r: String(i), c: ':' }),
    () => ({ k: 'basic', r: i + ':' + (i + 1), c: ':' }),
    () => ({ k: 'basic', r: ':', c: String(j) }),
    () => ({ k: 'basic', r: ':', c: j + ':' + (j + 1) }),
    () => ({ k: 'basic', r: String(i2) + ':', c: j2 + ':' + (j2 + 2) }),
    () => ({ k: 'basic', r: '::2', c: '1:' }),
    () => ({ k: 'basic', r: '-1', c: '-2:' }),
    () => ({ k: 'basic', r: String(i), c: String(j) }),
    () => ({ k: 'basic', r: ':', c: '::2' }),
    () => ({ k: 'rows', ri: [R - 1, 0] }),
    () => ({ k: 'pairs', ri: [0, R - 1, i], ci: [C - 1, j, 0] }),
    () => { const t = pick(rng, [3, 4, 5, 6]); return { k: 'mask', t }; }
  ];
  const spec = pick(rng, kinds)();
  const ans = evalSpec(mat, spec);
  return { mat, spec, code: specCode(spec), ...ans };
}
const fmtVals = v => '[' + v.join(', ') + ']';

const P = {
  prod, fmt, BYTES, memBytes, parseShape, parseSpec, sameShape, inferDtype, broadcast, matmulShape, inferShape,
  permuteShape, transposeShape, reduceShape, flattenShape, contigStrides, mkT, isContig, viewStrides, readOrder,
  tView, tContiguous, tReshape, tTranspose, ndPermute, splitHeads, mhaTrace, parseAxis, applyBasic, specCode, evalSpec,
  reduce2D, rowNormalize, pairDiff, meanSq, oneHotLoop, oneHotIndex, mulberry32, applyOp, opCode, opWhy, shapeSeq,
  randOp, genShapeDrill, genBcastDrill, genSliceDrill, fmtVals
};
if (typeof module !== 'undefined' && module.exports) module.exports = P;

/*UI*/
if (typeof document !== 'undefined') {
/* ---------- helpers ---------- */
const $ = id => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
const clear = n => { while (n.firstChild) n.removeChild(n.firstChild); };
const mk = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt !== undefined) e.textContent = String(txt); return e; };
const sv = (tag, attrs, parent, txt) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (txt !== undefined) e.textContent = String(txt);
  if (parent) parent.appendChild(e);
  return e;
};
const tidy = v => String(Number(v.toFixed(3)));
const nested = x => JSON.stringify(x).replace(/,/g, ', ');
const big = n => n.toLocaleString('en-US');
const setOn = (group, btn) => group.querySelectorAll('button').forEach(b => { const on = b === btn; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on ? 'true' : 'false'); });
const onAll = (ids, fn) => ids.forEach(id => $(id).addEventListener('input', fn));
function grid(box, rows, cols, f) {
  clear(box);
  box.style.gridTemplateColumns = 'repeat(' + cols + ', 36px)';
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) { const o = f(i, j); box.appendChild(mk('span', o.c || '', o.t)); }
}
function observe(svg, draw) {
  let lw = -1;
  const run = force => {
    const w = Math.floor(svg.getBoundingClientRect().width || svg.clientWidth || 320);
    if (!force && w === lw) return;
    lw = w; draw(svg, w);
  };
  if (typeof ResizeObserver !== 'undefined') { const ro = new ResizeObserver(() => run(false)); ro.observe(svg); }
  run(true);
  return () => run(true);
}
const parseShapeIn = id => parseShape($(id).value);
const shapeHelp = 'Write shapes like (4, 3), or 4, 3, or () for a scalar.';

/* ---------- hero: shape explorer ---------- */
const hs = { r: 3, d: [2, 3, 4], sel: null };
const heroShape = () => hs.d.slice(3 - hs.r);
function heroDraw(svg, W) {
  const shape = heroShape();
  clear(svg);
  let H = 60, cs = 40;
  const cell = (x, y, k) => {
    const g = sv('g', { class: 'hcell' }, svg), sel = hs.sel === k;
    sv('rect', { x, y, width: cs - 3, height: cs - 3, rx: 5, fill: sel ? '#fff' : '#ffffff1f', stroke: sel ? '#ffb49f' : '#ffffff55', 'stroke-width': sel ? 2.5 : 1 }, g);
    const t = sv('text', { x: x + (cs - 3) / 2, y: y + (cs - 3) / 2 + 4.5, 'text-anchor': 'middle' }, g, hs.r === 0 ? '7' : k);
    t.style.fill = sel ? 'var(--hero)' : '#fff'; t.style.fontWeight = '600'; t.style.fontSize = cs < 26 ? '10px' : '13px';
    g.addEventListener('click', () => { hs.sel = k; heroUpdate(); });
  };
  if (hs.r === 0) { cs = 48; cell(4, 4, 0); H = 56; }
  else if (hs.r === 1) { const n = shape[0]; cs = Math.min(44, Math.floor((W - 4) / n)); for (let k = 0; k < n; k++) cell(2 + k * cs, 4, k); H = cs + 8; }
  else if (hs.r === 2) { const R = shape[0], C = shape[1]; cs = Math.min(40, Math.floor((W - 4) / C)); for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) cell(2 + j * cs, 4 + i * cs, i * C + j); H = R * cs + 8; }
  else {
    const S = shape[0], R = shape[1], C = shape[2], gap = 14;
    cs = Math.min(34, Math.floor((W - 4) / C));
    const sw = C * cs, per = Math.max(1, Math.floor((W + gap) / (sw + gap))), rows = Math.ceil(S / per), rh = R * cs + 18 + gap;
    for (let s = 0; s < S; s++) {
      const ox = 2 + (s % per) * (sw + gap), oy = Math.floor(s / per) * rh + 18;
      sv('text', { x: ox, y: oy - 5, class: 'lab' }, svg, 'axis 0 index i = ' + s);
      for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) cell(ox + j * cs, oy + i * cs, s * R * C + i * C + j);
    }
    H = rows * rh;
  }
  svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
  svg.style.height = H + 'px';
}
let heroRedraw = () => {};
function heroUpdate() {
  const shape = heroShape(), n = prod(shape);
  if (hs.sel !== null && hs.sel >= n) hs.sel = null;
  [0, 1, 2].forEach(k => {
    const lab = $('hl' + k), used = k >= 3 - hs.r;
    lab.hidden = !used;
    lab.firstChild.nodeValue = 'Axis ' + (k - (3 - hs.r)) + ' size';
    $('hD' + k).value = hs.d[k]; $('hD' + k + 'o').textContent = hs.d[k];
  });
  $('hShape').textContent = fmt(shape); $('hRank').textContent = shape.length; $('hNumel').textContent = n;
  document.querySelectorAll('#top [data-rank]').forEach(b => { const on = +b.dataset.rank === hs.r; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on ? 'true' : 'false'); });
  document.querySelectorAll('#hLoop li').forEach(li => li.classList.toggle('act', +li.dataset.r === hs.r));
  if (hs.sel === null) $('hPick').textContent = hs.r === 0 ? 'A scalar has no axes, so it needs no index. It holds one number.' : 'Click a cell (or focus the grid and use arrow keys). Each cell shows its position in memory order, 0 to numel minus 1.';
  else if (hs.r === 0) $('hPick').textContent = 'x is the single number 7.0. No axes, so no index.';
  else {
    const st = contigStrides(shape), idx = st.map((s, a) => Math.floor(hs.sel / s) % shape[a]);
    $('hPick').textContent = 'x[' + idx.join(', ') + '] is stored at position ' + idx.map((v, a) => v + '×' + st[a]).join(' + ') + ' = ' + hs.sel + '.';
  }
  heroRedraw();
}
document.querySelectorAll('#top [data-rank]').forEach(b => b.addEventListener('click', () => { hs.r = +b.dataset.rank; heroUpdate(); }));
document.querySelectorAll('#hLoop li').forEach(li => {
  const go = () => { hs.r = +li.dataset.r; heroUpdate(); };
  li.addEventListener('click', go);
  li.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
});
[0, 1, 2].forEach(k => $('hD' + k).addEventListener('input', () => { hs.d[k] = +$('hD' + k).value; heroUpdate(); }));
$('hSvg').setAttribute('tabindex', '0');
$('hSvg').addEventListener('keydown', e => {
  const n = prod(heroShape()); if (hs.r === 0 || n === 0) return;
  const last = heroShape()[hs.r - 1], moves = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: last, ArrowUp: -last };
  if (!(e.key in moves)) return;
  e.preventDefault();
  hs.sel = Math.min(n - 1, Math.max(0, (hs.sel === null ? 0 : hs.sel) + moves[e.key]));
  heroUpdate();
});
const heroRO = observe($('hSvg'), heroDraw);
heroRedraw = heroRO;
heroUpdate();

/* ---------- what: real batches ---------- */
function imUpdate() {
  const B = +$('imB').value, C = +$('imC').value, H = +$('imH').value;
  $('imBo').textContent = B; $('imCo').textContent = C; $('imHo').textContent = H;
  $('imS').textContent = fmt([B, C, H, H]); $('imN').textContent = big(B * C * H * H);
}
function snUpdate() {
  const B = +$('snB').value, T = +$('snT').value, d = +$('snD').value;
  $('snBo').textContent = B; $('snTo').textContent = T; $('snDo').textContent = d;
  $('snS').textContent = fmt([B, T, d]); $('snN').textContent = big(B * T * d);
}
onAll(['imB', 'imC', 'imH'], imUpdate); onAll(['snB', 'snT', 'snD'], snUpdate); imUpdate(); snUpdate();

/* ---------- dtype ---------- */
const dS = { sh: [32, 3, 224, 224], dt: 'float32' };
const human = b => (b >= 1e9 ? (b / 1e9).toFixed(2) + ' GB' : b >= 1e6 ? (b / 1e6).toFixed(1) + ' MB' : b >= 1e3 ? (b / 1e3).toFixed(1) + ' KB' : b + ' B');
function dUpdate() {
  const n = prod(dS.sh);
  $('dN').textContent = big(n); $('dB').textContent = BYTES[dS.dt]; $('dT').textContent = big(memBytes(dS.sh, dS.dt)) + ' B';
  const box = $('dBars'); clear(box);
  ['float64', 'int64', 'float32', 'float16', 'bool'].forEach(dt => {
    const row = mk('div', 'bar'), tr = mk('span'), i = mk('i', dt === dS.dt ? 'c' : '');
    i.style.width = (BYTES[dt] / 8 * 100) + '%'; tr.appendChild(i);
    row.appendChild(mk('span', '', dt)); row.appendChild(tr); row.appendChild(mk('em', '', human(n * BYTES[dt])));
    box.appendChild(row);
  });
}
$('dSh').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; dS.sh = b.dataset.sh.split(',').map(Number); setOn($('dSh'), b); dUpdate(); });
$('dDt').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; dS.dt = b.dataset.dt; setOn($('dDt'), b); dUpdate(); });
dUpdate();
const DQ = [
  ['torch.tensor([1, 2, 3])', ['int', 'int', 'int'], 'All entries are whole numbers.'],
  ['torch.tensor([1., 2., 3.])', ['float', 'float', 'float'], 'A decimal point makes a float.'],
  ['torch.tensor([1, 2.5])', ['int', 'float'], 'One float in the list makes the whole tensor float.'],
  ['torch.tensor([True, False])', ['bool', 'bool'], 'Only booleans in the list.'],
  ['torch.arange(5)', ['int'], 'Whole-number arguments give integers.'],
  ['torch.zeros(3)', ['float'], 'zeros, ones and randn default to floats.'],
  ['x > 0   (x is a float tensor)', ['bool'], 'Comparisons return a bool mask.']
];
DQ.forEach(q => {
  const b = mk('button', '', q[0]); b.type = 'button';
  b.addEventListener('click', () => { const dt = inferDtype(q[1]); $('dQo').textContent = q[0] + '  →  ' + dt + ' (' + BYTES[dt] + ' byte' + (BYTES[dt] > 1 ? 's' : '') + ' each). ' + q[2]; });
  $('dQ').appendChild(b);
});

/* ---------- create ---------- */
const cS = { m: 'zeros' };
const fnum = (v, isF) => (isF && Number.isInteger(v) ? v + '.' : String(v));
function cRender() {
  const m = cS.m, R = Math.min(5, Math.max(1, Math.floor(+$('cR').value) || 1)), C = Math.min(6, Math.max(1, Math.floor(+$('cC').value) || 1));
  $('cShape').hidden = m === 'arange'; $('cAr').hidden = m !== 'arange'; $('cVL').hidden = m !== 'full';
  let code, shape, dtype, rows, cols, cellText;
  if (m === 'zeros' || m === 'ones') {
    code = 'torch.' + m + '(' + R + ', ' + C + ')'; shape = [R, C]; dtype = 'float32'; rows = R; cols = C;
    cellText = () => (m === 'zeros' ? '0.' : '1.');
  } else if (m === 'full') {
    const v = +$('cV').value || 0, isF = !Number.isInteger(v);
    code = 'torch.full((' + R + ', ' + C + '), ' + v + ')'; shape = [R, C]; dtype = isF ? 'float32' : 'int64'; rows = R; cols = C;
    cellText = () => String(v);
  } else if (m === 'arange') {
    const a = +$('cA').value, b = +$('cB').value, s = +$('cS').value;
    const isF = ![a, b, s].every(Number.isInteger);
    code = 'torch.arange(' + a + ', ' + b + ', ' + s + ')';
    if (!(s > 0) || !(b > a)) { $('cCode').textContent = code; clear($('cGrid')); $('cSh').textContent = 'empty'; $('cDt').textContent = '-'; return; }
    const n = Math.ceil((b - a) / s), shown = Math.min(n, 16);
    shape = [n]; dtype = isF ? 'float32' : 'int64'; rows = 1; cols = shown;
    cellText = (i, j) => fnum(Number((a + j * s).toFixed(4)), isF);
  } else {
    code = 'torch.tensor(' + nestedList(R, C) + ')'; shape = [R, C]; dtype = 'int64'; rows = R; cols = C;
    cellText = (i, j) => String(i * C + j + 1);
  }
  $('cCode').textContent = code; $('cSh').textContent = fmt(shape); $('cDt').textContent = dtype;
  grid($('cGrid'), rows, cols, (i, j) => ({ t: cellText(i, j), c: '' }));
}
const nestedList = (R, C) => '[' + Array.from({ length: R }, (_, i) => '[' + Array.from({ length: C }, (_, j) => i * C + j + 1).join(', ') + ']').join(', ') + ']';
$('cMode').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; cS.m = b.dataset.m; setOn($('cMode'), b); cRender(); });
onAll(['cR', 'cC', 'cV', 'cA', 'cB', 'cS'], cRender); cRender();

/* ---------- slicing ---------- */
const sBase = () => Array.from({ length: 4 }, (_, i) => Array.from({ length: 5 }, (_, j) => 10 * i + j));
let sA = sBase(), sExtra = '';
function sRender() {
  const rs = $('sR').value, cs = $('sC').value;
  $('sCode').textContent = 'a[' + rs.trim() + ', ' + cs.trim() + ']';
  const res = applyBasic(sA, rs, cs), hit = new Set();
  if (res.ok) res.cells.forEach(c => hit.add(c[0] + ',' + c[1]));
  grid($('sGrid'), 4, 5, (i, j) => ({ t: sA[i][j], c: hit.has(i + ',' + j) ? 'sel' : '' }));
  $('sAssign').disabled = !res.ok;
  if (!res.ok) { $('sShape').textContent = 'error'; $('sRank').textContent = '-'; $('sVals').textContent = ''; $('sNote').textContent = res.msg + '. ' + sExtra; return; }
  $('sShape').textContent = fmt(res.shape); $('sRank').textContent = res.shape.length;
  $('sVals').textContent = 'values = ' + nested(res.show);
  const pr = parseAxis(rs, 4), pc = parseAxis(cs, 5), word = (p, nm) => nm + ': ' + (p.kind === 'int' ? 'an integer, so this axis is removed' : 'a slice with ' + p.idx.length + ' kept, so this axis stays');
  $('sNote').textContent = word(pr, 'rows') + '; ' + word(pc, 'columns') + '. ' + sExtra;
}
onAll(['sR', 'sC'], () => { sExtra = ''; sRender(); });
$('sPre').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; $('sR').value = b.dataset.r; $('sC').value = b.dataset.c; sExtra = ''; sRender(); });
$('sAssign').addEventListener('click', () => {
  const res = applyBasic(sA, $('sR').value, $('sC').value); if (!res.ok) return;
  res.cells.forEach(c => { sA[c[0]][c[1]] = 0; });
  sExtra = 'Wrote 0 into ' + res.cells.length + ' cells of a itself. A slice is a window onto a, not a copy.'; sRender();
});
$('sReset').addEventListener('click', () => { sA = sBase(); sExtra = ''; sRender(); });
sRender();

/* ---------- index arrays and masks ---------- */
const FP = [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4], [0.2, 0.5, 0.3]], fy = [0, 1, 2, 1], fBtn = [];
(function fBuild() {
  const box = $('fGrid'); box.style.gridTemplateColumns = '44px repeat(3, 56px)';
  box.appendChild(mk('span', 'hd', ''));
  ['class 0', 'class 1', 'class 2'].forEach(t => box.appendChild(mk('span', 'hd', t)));
  FP.forEach((row, i) => {
    box.appendChild(mk('span', 'hd', 'row ' + i)); fBtn.push([]);
    row.forEach((v, j) => {
      const b = mk('button', 'c', v); b.type = 'button'; b.style.minWidth = '56px';
      b.setAttribute('aria-label', 'row ' + i + ' class ' + j + ' value ' + v + ': set label to ' + j);
      b.addEventListener('click', () => { fy[i] = j; fRender(); });
      box.appendChild(b); fBtn[i].push(b);
    });
  });
})();
function fRender() {
  fBtn.forEach((r, i) => r.forEach((b, j) => b.classList.toggle('sel', fy[i] === j)));
  const o = $('fOut'); o.classList.add('pre-w');
  o.textContent = 'y = ' + fmtVals(fy) + '\np[arange(4), y] = ' + fmtVals(fy.map((c, i) => FP[i][c])) + '\nshape (4,): one number per row';
}
fRender();
const KM0 = [[3, -2, 0, 5], [-1, 4, -6, 2], [0, -3, 1, -4]];
let kM = KM0.map(r => r.slice()), kExtra = '';
function kRender() {
  const t = +$('kT').value; $('kTo').textContent = t;
  $('kCode').textContent = 'mask = x < ' + t + '    # bool, same shape as x';
  grid($('kGrid'), 3, 4, (i, j) => ({ t: kM[i][j], c: kM[i][j] < t ? 'hit' : '' }));
  const vals = kM.flat().filter(v => v < t);
  const o = $('kOut'); o.classList.add('pre-w');
  o.textContent = 'mask.sum() = ' + vals.length + '\nx[mask] = ' + fmtVals(vals);
  $('kNote').textContent = (kExtra || 'Red cells are True. x[mask] = 0 writes 0 into every red cell; with t = 0 that is ReLU (replace negatives by 0), the activation used inside networks.');
}
$('kT').addEventListener('input', () => { kExtra = ''; kRender(); });
$('kWrite').addEventListener('click', () => { const t = +$('kT').value; let n = 0; kM = kM.map(r => r.map(v => { if (v < t) { n++; return 0; } return v; })); kExtra = 'Wrote 0 into ' + n + ' cells. Move the slider or Reset x.'; kRender(); });
$('kReset').addEventListener('click', () => { kM = KM0.map(r => r.slice()); kExtra = ''; kRender(); });
kRender();

/* ---------- one-hot ---------- */
const O_C = 5; // C is given in advance in this demo
const oS = { labels: [2, 0, 1, 2], k: 0, mode: 'none' };
function oRender() {
  const L = oS.labels, N = L.length, C = O_C;
  const done = oS.mode === 'vec' ? N : oS.k;
  grid($('oGrid'), N, C, (i, j) => { const w = i < done && L[i] === j; return { t: w ? 1 : 0, c: w ? (oS.mode === 'loop' && i === done - 1 ? 'hit' : 'sel') : '' }; });
  const info = $('oInfo');
  if (oS.mode === 'none') info.textContent = 'N = ' + N + ' labels, C = ' + C + ' (given), so y has shape ' + fmt([N, C]) + '. Nothing written yet.';
  else if (oS.mode === 'vec') info.textContent = 'One call wrote ' + N + ' cells: y[arange(' + N + '), labels] = 1. Python-level steps: 1.';
  else info.textContent = 'Loop step ' + done + ' of ' + N + (done > 0 ? ': y[' + (done - 1) + ', ' + L[done - 1] + '] = 1' : '') + '. Python-level steps so far: ' + done + '.';
  $('oLoop').disabled = oS.mode === 'vec' || done >= N;
}
$('oSet').addEventListener('click', () => {
  const parts = $('oIn').value.split(/[,\s]+/).filter(x => x !== ''), L = parts.map(Number);
  if (!L.length || L.length > 12 || L.some(v => !Number.isInteger(v) || v < 0 || v >= O_C)) { $('oInfo').textContent = 'Use 1 to 12 whole numbers from 0 to ' + (O_C - 1) + ', separated by commas.'; return; }
  oS.labels = L; oS.k = 0; oS.mode = 'none'; oRender();
});
$('oLoop').addEventListener('click', () => { oS.mode = 'loop'; oS.k = Math.min(oS.labels.length, oS.k + 1); oRender(); });
$('oVec').addEventListener('click', () => { oS.mode = 'vec'; oS.k = oS.labels.length; oRender(); });
$('oReset').addEventListener('click', () => { oS.mode = 'none'; oS.k = 0; oRender(); });
oRender();

/* ---------- reshape lab ---------- */
const RS = { base: [2, 3], t: null, hist: [], msg: '', err: false };
function rReset(base) { if (base) RS.base = base; RS.t = mkT(RS.base); RS.hist = []; RS.msg = ''; RS.err = false; rRender(); }
function rRender() {
  const t = RS.t, order = readOrder(t), rk = new Array(t.store.length);
  order.forEach((o, k) => { rk[o] = k; });
  const strip = $('rStrip'); clear(strip);
  t.store.forEach((v, p) => { const d = mk('div'); d.appendChild(mk('b', '', v)); d.appendChild(mk('small', '', '#' + rk[p])); strip.appendChild(d); });
  const cols = t.shape[t.shape.length - 1], rows = prod(t.shape) / Math.max(cols, 1), vals = order.map(o => t.store[o]);
  grid($('rGrid'), rows, cols, (i, j) => ({ t: vals[i * cols + j], c: '' }));
  $('rShape').textContent = fmt(t.shape); $('rStr').textContent = fmt(t.strides); $('rCon').textContent = isContig(t) ? 'True' : 'False';
  const m = $('rMsg'); m.textContent = RS.msg; m.className = RS.err ? 'err' : '';
  $('rHist').textContent = 'x' + RS.hist.join('');
}
function rDo(kind) {
  const spec = parseSpec($('rSpec').value);
  if (!spec) { RS.msg = 'Write sizes like 6, or 3, -1, or (2, 3).'; RS.err = true; rRender(); return; }
  const r = kind === 'view' ? tView(RS.t, spec) : tReshape(RS.t, spec);
  if (!r.ok) { RS.msg = 'RuntimeError: ' + r.msg; RS.err = true; rRender(); return; }
  const prev = RS.t.sid; RS.t = r.t; RS.err = false;
  RS.hist.push('.' + kind + '(' + spec.join(', ') + ')');
  RS.msg = kind === 'view' ? 'view worked: same storage, nothing copied.' : (r.copied ? 'reshape could not view, so it copied into a new strip (new storage).' : 'reshape returned a view: same storage, nothing copied.');
  if (RS.t.sid === prev && kind === 'reshape' && !r.copied) RS.msg += '';
  rRender();
}
$('rBase').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; setOn($('rBase'), b); rReset(b.dataset.base.split(',').map(Number)); });
$('rT').addEventListener('click', () => {
  if (RS.t.shape.length < 2) { RS.msg = 'transpose(0, 1) needs at least 2 axes.'; RS.err = true; rRender(); return; }
  RS.t = tTranspose(RS.t, 0, 1).t; RS.hist.push('.transpose(0, 1)'); RS.msg = 'transpose moved no numbers: same storage, shape and strides swapped.'; RS.err = false; rRender();
});
$('rCont').addEventListener('click', () => {
  const c = tContiguous(RS.t); RS.t = c.t; RS.err = false; if (c.copied) RS.hist.push('.contiguous()');
  RS.msg = c.copied ? 'contiguous() copied the numbers into a new strip, in reading order.' : 'Already contiguous: nothing copied.'; rRender();
});
$('rView').addEventListener('click', () => rDo('view'));
$('rRes').addEventListener('click', () => rDo('reshape'));
$('rReset').addEventListener('click', () => rReset());
rReset();

/* ---------- permute: MHA tracer ---------- */
const mS = { B: 2, T: 10, d: 32, h: 4, s: 0 };
function mRender() {
  $('mBo').textContent = mS.B; $('mTo').textContent = mS.T;
  document.querySelectorAll('#mH button').forEach(b => { b.disabled = mS.d % +b.dataset.h !== 0; });
  const steps = mhaTrace(mS.B, mS.T, mS.d, mS.h), list = $('mList'); clear(list);
  steps.forEach((st, i) => {
    const li = mk('li', i === mS.s ? 'act' : '');
    li.appendChild(mk('code', '', (i + 1) + '. ' + st.code));
    li.appendChild(mk('span', 'shp', fmt(st.shape) + '   =   ' + st.sym));
    li.appendChild(mk('span', 'nt', st.note + ' (numel ' + big(prod(st.shape)) + ')'));
    list.appendChild(li);
  });
  $('mPrev').disabled = mS.s === 0; $('mNext').disabled = mS.s === steps.length - 1;
}
onAll(['mB', 'mT'], () => { mS.B = +$('mB').value; mS.T = +$('mT').value; mRender(); });
$('mD').addEventListener('click', e => { const b = e.target.closest('button[data-d]'); if (!b) return; mS.d = +b.dataset.d; setOn($('mD'), b); mRender(); });
$('mH').addEventListener('click', e => { const b = e.target.closest('button[data-h]'); if (!b || b.disabled) return; mS.h = +b.dataset.h; setOn($('mH'), b); mRender(); });
$('mPrev').addEventListener('click', () => { mS.s = Math.max(0, mS.s - 1); mRender(); });
$('mNext').addEventListener('click', () => { mS.s = Math.min(7, mS.s + 1); mRender(); });
$('mReset').addEventListener('click', () => { mS.s = 0; mRender(); });
mRender();
(function wrongRight() {
  const box = $('mWrong'), sp = splitHeads(3, 4, 2), T = 3, dk = 2, h = 2;
  const block = (title, flat) => {
    const d = mk('div'); d.appendChild(mk('p', 'note', title));
    const row = mk('div', 'cell-out');
    for (let hd = 0; hd < h; hd++) {
      const w = mk('div'); w.appendChild(mk('span', 'note', 'head ' + hd));
      const g = mk('div', 'mg'); g.style.gridTemplateColumns = 'repeat(' + dk + ', 36px)';
      for (let t = 0; t < T; t++) for (let c = 0; c < dk; c++) { const v = flat[hd * T * dk + t * dk + c]; g.appendChild(mk('span', v < 4 ? 'g0' : v < 8 ? 'g1' : 'g2', v)); }
      w.appendChild(g); row.appendChild(w);
    }
    d.appendChild(row); return d;
  };
  box.appendChild(mk('p', 'note', 'Token a holds numbers 0 to 3 (teal), token b holds 4 to 7 (coral), token c holds 8 to 11 (outlined). Each head must see a piece of every token: a 3 × 2 block (T rows, dk columns).'));
  box.appendChild(block('Wrong: x.reshape(1, 2, 3, 2) straight from (1, 3, 4), read as (B, h, T, dk). Head 0 gets all of a and half of b.', sp.wrong));
  box.appendChild(block('Right: x.reshape(1, 3, 2, 2) is (B, T, h, dk), then transpose(1, 2) gives (B, h, T, dk). Head 0 gets the first half of a, b and c.', sp.right));
})();

/* ---------- broadcasting ---------- */
function bRender() {
  const a = parseShapeIn('bA'), b = parseShapeIn('bB'), tb = $('bTbl'), res = $('bRes'); clear(tb); clear(res);
  if (!a || !b) { res.appendChild(mk('p', 'err', shapeHelp)); return; }
  const r = broadcast(a, b), tbl = mk('table', 'tbl-b');
  const add = (label, f, cls) => { const tr = mk('tr', cls); tr.appendChild(mk('th', '', label)); r.rows.forEach(x => tr.appendChild(f(x))); tbl.appendChild(tr); };
  add('A', x => mk('td', x.status === 'pad' && x.x === null ? 'pad' : (x.status === 'stretch' && x.x === 1 ? 'stretch' : x.status === 'fail' ? 'fail' : x.status === 'same' ? 'same' : ''), x.x === null ? '_' : x.x));
  add('B', x => mk('td', x.status === 'pad' && x.y === null ? 'pad' : (x.status === 'stretch' && x.y === 1 ? 'stretch' : x.status === 'fail' ? 'fail' : x.status === 'same' ? 'same' : ''), x.y === null ? '_' : x.y));
  add('result', x => mk('td', x.status === 'fail' ? 'fail' : '', x.r === null ? 'x' : x.r), 'res');
  tb.appendChild(tbl);
  res.appendChild(mk('p', r.ok ? 'good' : 'err', r.ok ? 'Broadcasts. Result shape ' + fmt(r.result) + '.' : 'Error: the shapes do not broadcast.'));
  const ul = mk('ul');
  r.rows.slice().reverse().forEach((x, k) => {
    let t;
    if (x.status === 'pad') t = (x.x === null ? 'B' : 'A') + ' has an axis of size ' + x.r + ' here and the other shape has none (treated as 1): size ' + x.r + ' is kept.';
    else if (x.status === 'same') t = x.x + ' and ' + x.y + ' are equal.';
    else if (x.status === 'stretch') t = (x.x === 1 ? 'A' : 'B') + "'s size 1 stretches to " + x.r + '.';
    else t = x.x + ' vs ' + x.y + ': neither is 1 and they differ, so this fails.';
    ul.appendChild(mk('li', '', 'Position ' + (k + 1) + ' from the right: ' + t));
  });
  res.appendChild(ul);
}
onAll(['bA', 'bB'], bRender);
$('bPre').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; $('bA').value = '(' + b.dataset.a + ')'; $('bB').value = '(' + b.dataset.b + ')'; bRender(); });
bRender();
const BA = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], BV = [10, 20, 30, 40], BW = [100, 200, 300];
let bvMode = 'row';
function bvRender() {
  const row = bvMode === 'row';
  grid($('bvA'), 3, 4, (i, j) => ({ t: BA[i][j] }));
  if (row) {
    $('bvLab').textContent = 'v, shape (4,): read as (1, 4), stretched down to (3, 4)';
    grid($('bvV'), 3, 4, (i, j) => ({ t: BV[j], c: i === 0 ? 'sel' : 'ghost' }));
    grid($('bvR'), 3, 4, (i, j) => ({ t: BA[i][j] + BV[j], c: 'new' }));
  } else {
    $('bvLab').textContent = 'w, shape (3, 1): stretched sideways to (3, 4)';
    grid($('bvV'), 3, 4, (i, j) => ({ t: BW[i], c: j === 0 ? 'sel' : 'ghost' }));
    grid($('bvR'), 3, 4, (i, j) => ({ t: BA[i][j] + BW[i], c: 'new' }));
  }
}
$('bvMode').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; bvMode = b.dataset.m; setOn($('bvMode'), b); bvRender(); });
bvRender();
const BG = { pred: [1, 4, 9], y: [2, 3, 7], mode: 'bug' };
function bgRender() {
  const bug = BG.mode === 'bug', d = pairDiff(BG.pred, BG.y, !bug);
  grid($('bgGrid'), d.length, d[0].length, (i, j) => ({ t: d[i][j], c: bug ? 'hit' : 'sel' }));
  $('bgShape').textContent = fmt([d.length, d[0].length]); $('bgMse').textContent = tidy(meanSq(d));
  $('bgNote').textContent = bug ? 'pred (3, 1) minus y (3,) ran with no error. Each prediction was compared with every target: 9 numbers, loss 16 instead of 2.' : 'Both are (3, 1): the first prediction is compared with the first target. 3 numbers, loss 2.';
}
$('bgMode').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; BG.mode = b.dataset.m; setOn($('bgMode'), b); bgRender(); });
bgRender();

/* ---------- matmul ---------- */
let mmRedraw = () => {};
function mmDraw(svg, W) {
  const m = +$('xm').value, n = +$('xn').value, n2 = +$('xn2').value, p = +$('xp').value, okm = n === n2;
  clear(svg);
  const u = Math.max(8, Math.min(30, Math.floor((W - 120) / (n + 2 * p)))), top = 30;
  const xa = 6, xb = xa + n * u + 34, xc = xb + p * u + 34, hmax = Math.max(m, n2) * u, H = top + hmax + 30;
  const blk = (x, rows, cols, fill, stroke, name) => {
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) sv('rect', { x: x + j * u, y: top + i * u, width: u - 1.5, height: u - 1.5, rx: 3, fill, stroke, 'stroke-width': 1 }, svg);
    sv('text', { x: x, y: top + rows * u + 16, class: 'lab' }, svg, name);
  };
  blk(xa, m, n, 'var(--tealbg)', 'var(--teal)', 'A ' + fmt([m, n]));
  blk(xb, n2, p, okm ? 'var(--tealbg)' : 'var(--coralbg)', okm ? 'var(--teal)' : 'var(--coral)', 'B ' + fmt([n2, p]));
  if (okm) blk(xc, m, p, 'var(--card)', 'var(--ink)', 'C ' + fmt([m, p]));
  else { const nr = sv('text', { x: xc, y: top + 18, class: 'lab' }, svg, 'no result'); nr.style.fill = 'var(--coral)'; }
  sv('text', { x: xa + n * u + 10, y: top + 18 }, svg, '@'); sv('text', { x: xb + p * u + 10, y: top + 18 }, svg, '=');
  const inner = (x, w, v, nm) => { const t = sv('text', { x: x + w / 2, y: top - 10, 'text-anchor': 'middle', class: 'lab' }, svg, nm + ' = ' + v); t.style.fill = okm ? 'var(--teal)' : 'var(--coral)'; };
  inner(xa, n * u, n, 'n'); inner(xb, p * u, n2, "n'");
  svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H); svg.style.height = H + 'px';
}
function mmUpdate() {
  const m = +$('xm').value, n = +$('xn').value, n2 = +$('xn2').value, p = +$('xp').value;
  $('xmo').textContent = m; $('xno').textContent = n; $('xn2o').textContent = n2; $('xpo').textContent = p;
  const o = $('xOut'); o.className = n === n2 ? 'good' : 'err';
  o.textContent = n === n2 ? fmt([m, n]) + ' @ ' + fmt([n2, p]) + ' = ' + fmt([m, p]) + '. Inner sizes ' + n + ' and ' + n2 + ' match.' : 'Error: inner sizes ' + n + ' and ' + n2 + ' differ. The two blocks cannot meet.';
  mmRedraw();
}
onAll(['xm', 'xn', 'xn2', 'xp'], mmUpdate);
const mmRO = observe($('xSvg'), mmDraw);
mmRedraw = mmRO; mmUpdate();
function xRender() {
  const a = parseShapeIn('xA'), b = parseShapeIn('xB'), res = $('xRes'); clear(res);
  if (!a || !b) { res.appendChild(mk('p', 'err', shapeHelp)); return; }
  const r = matmulShape(a, b);
  if (r.ok) {
    res.appendChild(mk('p', 'good', fmt(a) + ' @ ' + fmt(b) + ' = ' + fmt(r.shape)));
    res.appendChild(mk('p', '', 'Inner sizes ' + r.inner[0] + ' and ' + r.inner[1] + ' match. Leading (batch) axes are broadcast; the last two axes follow (m, n) @ (n, p) = (m, p).'));
  } else res.appendChild(mk('p', 'err', 'Error: ' + r.msg + '.'));
}
onAll(['xA', 'xB'], xRender);
$('xPre').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; $('xA').value = '(' + b.dataset.a + ')'; $('xB').value = '(' + b.dataset.b + ')'; xRender(); });
xRender();

/* ---------- reductions ---------- */
const VM = [[2, 7, 1, 4], [5, 3, 8, 6], [9, 0, 4, 2]], vS = { op: 'sum', dim: 1, keep: false };
function vRender() {
  const all = vS.dim === null, keep = !all && vS.keep, r = reduce2D(VM, vS.op, vS.dim, keep);
  $('vKeep').disabled = all; $('vKeep').setAttribute('aria-pressed', keep ? 'true' : 'false'); $('vKeep').classList.toggle('on', keep);
  const callOp = vS.op === 'max' ? (all ? 'x.max()' : 'x.max(dim=' + vS.dim + (keep ? ', keepdim=True' : '') + ').values') : (all ? 'x.' + vS.op + '()' : 'x.' + vS.op + '(dim=' + vS.dim + (keep ? ', keepdim=True' : '') + ')');
  $('vCode').textContent = callOp + '    # x has shape (3, 4)';
  const where = new Map();
  r.groups.forEach((g, gi) => g.forEach(c => where.set(c[0] + ',' + c[1], gi)));
  grid($('vGrid'), 3, 4, (i, j) => {
    const gi = where.get(i + ',' + j);
    let c = gi % 2 === 0 ? 'g0' : 'g1';
    if ((vS.op === 'max' || vS.op === 'argmax')) { const grp = r.groups[gi]; const mx = Math.max(...grp.map(q => VM[q[0]][q[1]])); if (VM[i][j] === mx && grp.findIndex(q => VM[q[0]][q[1]] === mx) === grp.findIndex(q => q[0] === i && q[1] === j)) c = 'hit'; }
    return { t: VM[i][j], c };
  });
  const vals = r.values.map(v => tidy(v)), sh = r.shape;
  let rr, cc;
  if (sh.length === 0) { rr = 1; cc = 1; } else if (sh.length === 1) { rr = 1; cc = sh[0]; } else { rr = sh[0]; cc = sh[1]; }
  grid($('vRes'), rr, cc, (i, j) => ({ t: vals[i * cc + j], c: 'new' }));
  $('vShape').textContent = fmt(sh);
}
$('vOp').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; vS.op = b.dataset.op; setOn($('vOp'), b); vRender(); });
$('vDim').addEventListener('click', e => {
  const b = e.target.closest('button[data-dim]'); if (!b) return;
  vS.dim = b.dataset.dim === 'all' ? null : +b.dataset.dim; setOn($('vDim'), b); vRender();
});
$('vKeep').addEventListener('click', () => { vS.keep = !vS.keep; vRender(); });
vRender();
const KX = [[1, 2, 1], [2, 2, 4], [3, 1, 1]];
let kdMode = 'bug';
function kdRender() {
  const out = rowNormalize(KX, kdMode === 'ok'), sums = out.map(r => r.reduce((a, b) => a + b, 0));
  grid($('kdGrid'), 3, 4, (i, j) => (j < 3 ? { t: tidy(out[i][j]) } : { t: tidy(sums[i]), c: Math.abs(sums[i] - 1) < 1e-9 ? 'g0' : 'g1' }));
  const o = $('kdOut'); o.classList.add('pre-w');
  o.textContent = kdMode === 'ok' ? 'x / x.sum(dim=1, keepdim=True): (3, 3) / (3, 1). Every row sums to 1 (last column).' : 'x / x.sum(dim=1): (3, 3) / (3,). Ran without error, but each column was divided by a row sum. Row sums (last column): ' + sums.map(tidy).join(', ') + '.';
}
$('kdMode').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; kdMode = b.dataset.m; setOn($('kdMode'), b); kdRender(); });
kdRender();

/* ---------- drills ---------- */
const seed = () => Math.floor(Math.random() * 4294967296);
const fb = (id, ok, text) => { const e = $(id); e.textContent = text; e.className = 'fb ' + (ok ? 'good' : 'bad'); };
const solBox = (id, title, lines) => {
  const box = $(id); clear(box);
  const d = mk('div', 'solution'); d.appendChild(mk('b', '', title));
  const ol = mk('ol'); lines.forEach(l => ol.appendChild(mk('li', '', l))); d.appendChild(ol); box.appendChild(d);
};
let dr1, dr2, dr3;
function aNew(s) {
  dr1 = genShapeDrill(mulberry32(s === undefined ? seed() : s));
  $('aQ').textContent = 'x = torch.randn(' + dr1.start.join(', ') + ')\n' + dr1.ops.map(opCode).join('\n') + '\n# what is x.shape now?';
  $('aIn').value = ''; $('aFb').textContent = ''; $('aFb').className = 'fb'; clear($('aSol'));
}
$('aNew').addEventListener('click', () => aNew());
$('aChk').addEventListener('click', () => {
  const ans = parseShapeIn('aIn');
  if (!ans) { fb('aFb', false, shapeHelp); return; }
  const ok = sameShape(ans, dr1.final);
  fb('aFb', ok, ok ? 'Correct: ' + fmt(dr1.final) + '.' : 'Not quite. The answer is ' + fmt(dr1.final) + '.');
  solBox('aSol', 'Worked solution, starting from ' + fmt(dr1.start), dr1.steps.map(st => st.op.t === 'MM' ? opCode(st.op).split('#')[0].trim() + ': ' + fmt(st.from) + ' becomes ' + fmt(st.to) + ' (' + opWhy(st.from, st.op, st.to) + ')' : opCode(st.op) + ': ' + fmt(st.from) + ' becomes ' + fmt(st.to) + ' (' + opWhy(st.from, st.op, st.to) + ')'));
});
function bNew(s) {
  dr2 = genBcastDrill(mulberry32(s === undefined ? seed() : s));
  $('bQ').textContent = 'A = torch.zeros(' + dr2.a.join(', ') + ')\nB = torch.zeros(' + dr2.b.join(', ') + ')\nC = A + B\n# result shape of C, or "error"?';
  $('bIn').value = ''; $('bFb').textContent = ''; $('bFb').className = 'fb'; clear($('bSol'));
}
$('bNew').addEventListener('click', () => bNew());
$('bChk').addEventListener('click', () => {
  const raw = $('bIn').value.trim().toLowerCase();
  let ok;
  if (/^(e|er|err|error|n|no|fail|fails)/.test(raw) && raw !== '') ok = !dr2.ok;
  else { const s = parseShape($('bIn').value); if (!s) { fb('bFb', false, 'Write a shape like (4, 3), or the word error.'); return; } ok = dr2.ok && sameShape(s, dr2.result); }
  fb('bFb', ok, (ok ? 'Correct: ' : 'Not quite. The answer is: ') + (dr2.ok ? 'it broadcasts to ' + fmt(dr2.result) + '.' : 'error, the shapes do not broadcast.'));
  const lines = dr2.rows.slice().reverse().map((x, k) => {
    let t;
    if (x.status === 'pad') t = (x.x === null ? 'A' : 'B') + ' has no axis here (treated as size 1), the other has ' + x.r + ': keep ' + x.r + '.';
    else if (x.status === 'same') t = x.x + ' and ' + x.y + ' are equal: keep ' + x.r + '.';
    else if (x.status === 'stretch') t = (x.x === 1 ? 'A' : 'B') + "'s 1 stretches to " + x.r + '.';
    else t = x.x + ' vs ' + x.y + ': different and neither is 1. Error.';
    return 'Position ' + (k + 1) + ' from the right: ' + t;
  });
  lines.push(dr2.ok ? 'Result: ' + fmt(dr2.result) + '.' : 'Because one position fails, C = A + B raises an error.');
  solBox('bSol', 'Worked solution: ' + fmt(dr2.a) + ' with ' + fmt(dr2.b), lines);
});
function cNew(s) {
  dr3 = genSliceDrill(mulberry32(s === undefined ? seed() : s));
  const w = Math.max(...dr3.mat.flat().map(v => String(v).length));
  $('cQ').textContent = 'a = tensor([' + dr3.mat.map((r, i) => (i ? '            ' : '') + '[' + r.join(', ') + ']').join(',\n') + '])    # shape ' + fmt([dr3.mat.length, dr3.mat[0].length]) + '\n' + dr3.code + '    # shape and values?';
  $('cIn1').value = ''; $('cIn2').value = ''; $('cFb').textContent = ''; $('cFb').className = 'fb'; clear($('cSol'));
  void w;
}
$('cNew').addEventListener('click', () => cNew());
$('cChk').addEventListener('click', () => {
  const sh = parseShapeIn('cIn1');
  if (!sh) { fb('cFb', false, shapeHelp); return; }
  const parts = $('cIn2').value.replace(/[\[\]()]/g, ' ').split(/[,\s]+/).filter(x => x !== '');
  const vals = parts.map(Number);
  if (vals.some(v => Number.isNaN(v))) { fb('cFb', false, 'Values must be numbers, row by row, like 1, 2, 3.'); return; }
  const okS = sameShape(sh, dr3.shape), okV = vals.length === dr3.values.length && vals.every((v, i) => v === dr3.values[i]);
  const ok = okS && okV;
  fb('cFb', ok, ok ? 'Correct.' : 'Not quite. Shape ' + (okS ? 'is right' : 'should be ' + fmt(dr3.shape)) + '; values ' + (okV ? 'are right' : 'should be ' + fmtVals(dr3.values)) + '.');
  const sp = dr3.spec; let how;
  if (sp.k === 'basic') how = 'Rows ' + sp.r + ' and columns ' + sp.c + '. An integer removes its axis; a slice (a colon) keeps it, even at size 1.';
  else if (sp.k === 'rows') how = 'A list of row numbers picks whole rows, in the order listed, and keeps all columns.';
  else if (sp.k === 'pairs') how = 'Two index lists pair up position by position: ' + dr3.cells.map(c => '(' + c[0] + ', ' + c[1] + ')').join(', ') + '. One value per pair, shape (' + dr3.values.length + ',).';
  else how = 'The mask is True where a > ' + sp.t + '. Boolean indexing returns those cells in row-major order as a flat 1-D tensor.';
  solBox('cSol', 'Worked solution: ' + dr3.code, [how, 'Cells read (row, column): ' + dr3.cells.map(c => '(' + c[0] + ', ' + c[1] + ')').join(', ') + '.', 'Shape ' + fmt(dr3.shape) + ', values ' + fmtVals(dr3.values) + '.']);
});
aNew(7); bNew(19); cNew(31);

/* ---------- copy buttons ---------- */
document.addEventListener('click', e => {
  const b = e.target.closest('[data-copy]'); if (!b) return;
  const pre = $(b.dataset.copy); if (!pre) return;
  const old = b.textContent, done = t => { b.textContent = t; setTimeout(() => { b.textContent = old; }, 1600); };
  const fallback = () => { try { const r = document.createRange(); r.selectNodeContents(pre); const s = window.getSelection(); s.removeAllRanges(); s.addRange(r); done('Selected: press copy'); } catch (err) { done('Select the code'); } };
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(pre.textContent).then(() => done('Copied'), fallback);
    else fallback();
  } catch (err) { fallback(); }
});
}
}
