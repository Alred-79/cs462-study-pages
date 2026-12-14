{
'use strict';

/* =========================================================
   PURE FUNCTIONS (no DOM). Tested in node via test.mjs.
   ========================================================= */
const sum = a => a.reduce((s, v) => s + v, 0);
const f32 = Math.fround;
const ri = (rng, a, b) => a + Math.floor(rng() * (b - a + 1));
const pick = (rng, arr) => arr[Math.floor(rng() * arr.length)];

const softmax = (z, T = 1) => {
  const s = z.map(v => v / T);
  const m = Math.max(...s);
  const e = s.map(v => Math.exp(v - m));
  const t = sum(e);
  return e.map(v => v / t);
};
const logsumexp = z => {
  const m = Math.max(...z);
  return m + Math.log(sum(z.map(v => Math.exp(v - m))));
};
const ceIndex = (z, t) => logsumexp(z) - z[t];                  // t is 0-based
const ceSoft = (y, q) => -sum(y.map((v, k) => (v === 0 ? 0 : v * Math.log(q[k]))));
const entropy = y => -sum(y.map(v => (v > 0 ? v * Math.log(v) : 0)));
const smoothTarget = (eps, K, t1) =>                             // t1 is 1-based
  Array.from({ length: K }, (_, k) => (k === t1 - 1 ? 1 - eps : 0) + eps / K);
const nll = (mu, sig, y) => Math.log(sig) + (y - mu) ** 2 / (2 * sig ** 2);
const optSigma = (mu, y) => Math.abs(y - mu);
const sigmoid = z => 1 / (1 + Math.exp(-z));

// Pipeline with optional float32 rounding, for the overflow demo.
const trace = (z, bits, shift) => {
  const r = bits === 32 ? f32 : (x => x);
  const m = shift === 'max' ? Math.max(...z) : shift === 'min' ? Math.min(...z) : 0;
  const s = z.map(v => r(v - m));
  const e = s.map(v => r(Math.exp(v)));
  let S = 0;
  for (const v of e) S = r(S + v);
  const q = e.map(v => r(v / S));
  return { m, s, e, S, q };
};

// Temperature limits
const limitSmall = z => {
  const m = Math.max(...z);
  const n = z.filter(v => v === m).length;
  return z.map(v => (v === m ? 1 / n : 0));
};
const limitLarge = z => z.map(() => 1 / z.length);

// Parsing answers
const parseNum = s => {
  const t = String(s).trim().replace(/−/g, '-').replace(/\s*\/\s*/g, '/');
  if (!t) return NaN;
  const m = t.match(/^(-?\d*\.?\d+)\/(-?\d*\.?\d+)$/);
  if (m) return +m[1] / +m[2];
  return /^-?\d*\.?\d+(e-?\d+)?$/i.test(t) ? +t : NaN;
};
const parseVec = s => {
  const t = String(s).replace(/[()\[\]]/g, ' ').replace(/−/g, '-').replace(/\s*\/\s*/g, '/').trim();
  if (!t) return null;
  const v = t.split(/[,\s;]+/).filter(Boolean).map(parseNum);
  return v.some(Number.isNaN) ? null : v;
};
const vecClose = (a, b, tol) => !!a && a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= tol);
const numClose = (a, b, tol) => Number.isFinite(a) && Math.abs(a - b) <= tol;

// A drill is skipped when its shifted exponent pattern (z minus max, after dividing by T) is blocked.
const blockedGaps = (gaps, alsoTwoTop) => { if (gaps.length !== 3) return false; const k = [...gaps].sort((x, y) => x - y).join(); return k === '0,2,2' || (alsoTwoTop && k === '0,0,2'); };

// Hand approximations used in solutions
const EAPX = { 0: 1, '-1': 0.37, '-2': 1 / 7 };

// ---- Drill A: stable softmax -------------------------------------------
const genA = rng => {
  for (;;) {
    const K = rng() < 0.7 ? 3 : 4;
    const gaps = Array.from({ length: K }, () => ri(rng, 0, 2));
    gaps[ri(rng, 0, K - 1)] = 0;
    if (gaps.every(g => g === 0)) continue;
    const mx = rng() < 0.4 ? ri(rng, -8, -1) : ri(rng, 0, 12);
    const z = gaps.map(g => mx - g);
    if (blockedGaps(gaps, true)) continue;
    return { z };
  }
};
const solveA = p => {
  const m = Math.max(...p.z);
  const shifted = p.z.map(v => v - m);
  const eA = shifted.map(v => EAPX[String(v)]);
  const SA = sum(eA);
  return { sub: m, shifted, eA, SA, qA: eA.map(v => v / SA), q: softmax(p.z) };
};
const checkA = (p, ans) => {
  const s = solveA(p);
  return [numClose(parseNum(ans[0]), s.sub, 1e-9), vecClose(parseVec(ans[1]), s.q, 0.02)];
};

// ---- Drill B: temperature ----------------------------------------------
const genB = rng => {
  for (;;) {
    const T = pick(rng, [2, 3, 4]);
    const gaps = Array.from({ length: 3 }, () => ri(rng, 0, 2));
    gaps[ri(rng, 0, 2)] = 0;
    if (gaps.every(g => g === 0)) continue;
    const b = ri(rng, 0, 3);
    const z = gaps.map(g => T * (b - g));
    if (blockedGaps(gaps)) continue;
    return { z, T };
  }
};
const solveB = p => {
  const x = p.z.map(v => v / p.T);
  const m = Math.max(...x);
  const shifted = x.map(v => v - m);
  const eA = shifted.map(v => EAPX[String(v)]);
  const SA = sum(eA);
  return { x, m, shifted, eA, SA, qA: eA.map(v => v / SA), q: softmax(p.z, p.T), lim0: limitSmall(p.z), limInf: limitLarge(p.z) };
};
const checkB = (p, ans) => {
  const s = solveB(p);
  return [vecClose(parseVec(ans[0]), s.q, 0.02), vecClose(parseVec(ans[1]), s.lim0, 0.02), vecClose(parseVec(ans[2]), s.limInf, 0.02)];
};

// ---- Drill C: label smoothing ------------------------------------------
const genC = rng => {
  for (;;) {
    const eps = pick(rng, [0.15, 0.2, 0.25, 0.4, 0.5]);
    const K = pick(rng, [3, 4, 5, 6]);
    const t = ri(rng, 1, K);
    return { eps, K, t };
  }
};
const solveC = p => ({ y: smoothTarget(p.eps, p.K, p.t), other: p.eps / p.K, tru: 1 - p.eps + p.eps / p.K });
const checkC = (p, ans) => [vecClose(parseVec(ans[0]), solveC(p).y, 0.006)];

// ---- Drill D: Gaussian NLL ---------------------------------------------
const genD = rng => {
  for (;;) {
    const sigma = pick(rng, [0.5, 1, 2, 4]);
    const d = ri(rng, 1, 5);
    const mu = ri(rng, 0, 6);
    const y = rng() < 0.5 ? mu + d : mu - d;
    if (Math.abs(nll(mu, sigma, y) - (Math.LN2 + 2)) < 1e-9) continue;
    return { mu, sigma, y };
  }
};
const solveD = p => {
  const d = Math.abs(p.y - p.mu);
  const lnS = Math.log(p.sigma);
  const sq = d * d / (2 * p.sigma * p.sigma);
  return { d, lnS, sq, L: lnS + sq, best: optSigma(p.mu, p.y), Lbest: Math.log(d) + 0.5 };
};
const checkD = (p, ans) => {
  const s = solveD(p);
  return [numClose(parseNum(ans[0]), s.L, 0.03), numClose(parseNum(ans[1]), s.best, 0.02)];
};

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    softmax, logsumexp, ceIndex, ceSoft, entropy, smoothTarget, nll, optSigma, sigmoid, trace,
    limitSmall, limitLarge, parseNum, parseVec,
    genA, solveA, checkA, genB, solveB, checkB, genC, solveC, checkC, genD, solveD, checkD, f32
  };
}

/* =========================================================
   UI (browser only)
   ========================================================= */
if (typeof document !== 'undefined') {
  const $ = id => document.getElementById(id);
  const mi = s => String(s).replace(/-/g, '−');
  const fx = (x, d = 3) => {
    if (Number.isNaN(x)) return 'NaN';
    if (x === Infinity) return 'Infinity';
    if (x === -Infinity) return '−Infinity';
    const v = Math.abs(x) < 0.5 * 10 ** -d ? 0 : x;
    return mi(v.toFixed(d));
  };
  const fn = x => mi(+(+x).toFixed(2));                    // slider output
  const fp = x => (x === 0 ? '0' : x < 0.001 ? '<0.001' : x.toFixed(3));
  const fsci = x => {
    if (Number.isNaN(x)) return 'NaN';
    if (x === Infinity) return 'Infinity';
    if (x === -Infinity) return '−Infinity';
    if (x === 0) return '0';
    const a = Math.abs(x);
    if (Number.isInteger(x) && a < 1e4) return mi(String(x));
    return mi(a >= 1e4 || a < 1e-3 ? x.toExponential(2) : x.toFixed(3));
  };
  const fvec = (v, f = fx) => '(' + v.map(x => f(x)).join(', ') + ')';
  const fint = v => '(' + v.map(x => mi(x)).join(', ') + ')';
  const fvec2 = v => '(' + v.map(x => fx(x, 2)).join(', ') + ')';

  const setText = (id, t) => { $(id).textContent = t; };

  // ---- sliders factory
  const makeSliders = (el, cb) => {
    const names = el.dataset.names.split(',');
    const init = el.dataset.init.split(',').map(Number);
    const ins = [];
    names.forEach((n, i) => {
      const lab = document.createElement('label');
      lab.className = 'sl';
      lab.appendChild(document.createTextNode(n));
      const inp = document.createElement('input');
      inp.type = 'range';
      inp.min = el.dataset.min; inp.max = el.dataset.max; inp.step = el.dataset.step;
      inp.value = init[i];
      inp.id = el.id + '_' + i;
      const out = document.createElement('output');
      out.textContent = fn(init[i]);
      inp.addEventListener('input', () => { out.textContent = fn(inp.value); cb(); });
      lab.appendChild(inp); lab.appendChild(out);
      el.appendChild(lab);
      ins.push({ inp, out });
    });
    return {
      get: () => ins.map(o => +o.inp.value),
      set: arr => { arr.forEach((v, i) => { ins[i].inp.value = v; ins[i].out.textContent = fn(ins[i].inp.value); }); },
      min: +el.dataset.min, max: +el.dataset.max
    };
  };

  const barsHTML = (names, vals, hi, fmt = fp) =>
    names.map((n, k) => `<div class="bar"><span>${n}</span><i${k === hi ? ' class="c"' : ''} style="width:${Math.max(0, Math.min(1, vals[k])) * 100}%"></i><em>${fmt(vals[k])}</em></div>`).join('');

  // ---- chart helper
  const plot = (svg, o) => {
    const W = Math.max(240, svg.parentElement.clientWidth || 320);
    const H = o.h || 210;
    const ml = 44, mr = 12, mt = 12, mb = 34;
    const w = W - ml - mr, h = H - mt - mb;
    const lg = o.xlog ? Math.log10 : (v => v);
    const X = v => ml + (lg(v) - lg(o.xmin)) / (lg(o.xmax) - lg(o.xmin)) * w;
    const Y = v => Math.max(-1e4, Math.min(1e4, mt + (1 - (v - o.ymin) / (o.ymax - o.ymin)) * h));
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('height', H);
    let s = `<defs><clipPath id="clip_${svg.id}"><rect x="${ml}" y="${mt}" width="${w}" height="${h}"/></clipPath></defs>`;
    (o.xticks || []).forEach(t => {
      s += `<line class="ax" x1="${X(t[0])}" x2="${X(t[0])}" y1="${mt}" y2="${mt + h}"/><text x="${X(t[0])}" y="${H - 16}" text-anchor="middle">${t[1]}</text>`;
    });
    (o.yticks || []).forEach(t => {
      s += `<line class="ax" x1="${ml}" x2="${ml + w}" y1="${Y(t[0])}" y2="${Y(t[0])}"/><text x="${ml - 6}" y="${Y(t[0]) + 4}" text-anchor="end">${t[1]}</text>`;
    });
    if (o.xlabel) s += `<text x="${ml + w / 2}" y="${H - 2}" text-anchor="middle">${o.xlabel}</text>`;
    if (o.ylabel) s += `<text x="${ml + 6}" y="${mt + 12}">${o.ylabel}</text>`;
    const N = 220;
    (o.marks || []).forEach(m => {
      s += `<line class="mk" x1="${X(m)}" x2="${X(m)}" y1="${mt}" y2="${mt + h}"/>`;
    });
    o.series.forEach(se => {
      let d = '', pen = false;
      for (let i = 0; i <= N; i++) {
        const x = o.xlog ? o.xmin * (o.xmax / o.xmin) ** (i / N) : o.xmin + (o.xmax - o.xmin) * i / N;
        const y = se.f(x);
        if (!Number.isFinite(y)) { pen = false; continue; }
        d += (pen ? 'L' : 'M') + X(x).toFixed(1) + ' ' + Y(y).toFixed(1);
        pen = true;
      }
      s += `<g clip-path="url(#clip_${svg.id})"><path class="ln ${se.cls}${se.dash ? ' d' : ''}" d="${d}"/></g>`;
      if (se.dot !== undefined && Number.isFinite(se.f(se.dot))) s += `<circle cx="${X(se.dot)}" cy="${Y(se.f(se.dot))}" r="5"/>`;
      if (se.label) s += `<text class="${se.cls === 'c' ? 'cc2' : se.cls === 't' ? 'tc' : ''}" x="${X(se.label.x) + (se.label.dx || 0)}" y="${Y(se.f(se.label.x)) + (se.label.dy || -7)}">${se.label.t}</text>`;
    });
    s += `<line class="ax" x1="${ml}" x2="${ml + w}" y1="${mt + h}" y2="${mt + h}"/><line class="ax" x1="${ml}" x2="${ml}" y1="${mt}" y2="${mt + h}"/>`;
    svg.innerHTML = s;
  };
  const watch = (svg, draw) => {
    const ro = new ResizeObserver(() => draw());
    ro.observe(svg.parentElement);
    draw();
    return ro;
  };

  const CLASSES = ['on time', 'a bit late', 'very late'];

  /* ---------- HERO ---------- */
  const hero = (() => {
    const sl = makeSliders($('hSl'), () => upd());
    const upd = () => {
      const z = sl.get();
      const e = z.map(Math.exp), S = sum(e), q = e.map(v => v / S);
      $('hBars').innerHTML = barsHTML(CLASSES, q, q.indexOf(Math.max(...q)));
      setText('hL1', e.map(v => fx(v, 2)).join(' · '));
      setText('hL2', e.map(v => fx(v, 2)).join(' + ') + ' = ' + fx(S, 2));
      setText('hL3', q.map(v => fx(v, 3)).join(' · ') + '  (adds to ' + fx(sum(q), 3) + ')');
    };
    const shift = c => {
      const z = sl.get().map(v => v + c);
      if (z.some(v => v < sl.min || v > sl.max)) return;
      sl.set(z); upd();
    };
    $('hP').addEventListener('click', () => shift(1));
    $('hM').addEventListener('click', () => shift(-1));
    $('hR').addEventListener('click', () => { sl.set([2, 1, -1]); upd(); });
    upd();
  })();

  /* ---------- ON-RAMP ---------- */
  const onramp = (() => {
    const upd = () => {
      const x = +$('xX').value, e = Math.exp(x);
      setText('xXo', fn(x));
      setText('xE', fx(e, 3));
      setText('xI', fx(1 / e, 3));
      setText('xL', fx(Math.log(e), 2));
      $('xB').style.width = Math.min(100, e / Math.exp(4) * 100) + '%';
      setText('xBo', e > 100 ? '>100' : fx(e, 2));
    };
    $('xX').addEventListener('input', upd);
    upd();
  })();

  /* ---------- LOGITS ---------- */
  const logits = (() => {
    const sl = makeSliders($('lgSl'), () => upd());
    const row = (t, ok, txt) => `<tr><td>${t}</td><td class="${ok ? 'good' : 'bad'}">${ok ? 'passes' : 'fails'}: ${txt}</td></tr>`;
    const upd = () => {
      const z = sl.get(), S = sum(z);
      const inside = z.filter(v => v >= 0 && v <= 1).length;
      const neg = z.filter(v => v < 0).length;
      $('lgTbl').innerHTML =
        row('No negative entries', neg === 0, neg + ' negative') +
        row('Every entry between 0 and 1', inside === z.length, inside + ' of 3 inside') +
        row('Entries add to 1', Math.abs(S - 1) < 1e-9, 'sum = ' + fx(S, 2));
    };
    upd();
  })();

  /* ---------- SOFTMAX STEP-THROUGH ---------- */
  const soft = (() => {
    let st = 0;
    const sl = makeSliders($('stSl'), () => upd());
    const notes = ['Step 0: only the scores.', 'Step 1: exponentiate each score.', 'Step 2: add the exponentials. S is the same for every class.', 'Step 3: divide each by S.'];
    const upd = () => {
      const z = sl.get(), e = z.map(Math.exp), S = sum(e), q = e.map(v => v / S);
      $('stTbl').innerHTML = z.map((v, k) => `<tr><td>${CLASSES[k]}</td><td class="n">${fx(v, 1)}</td><td class="n">${st >= 1 ? fx(e[k], 3) : '·'}</td><td class="n">${st >= 3 ? fx(q[k], 3) : '·'}</td></tr>`).join('');
      setText('stS', st >= 2 ? 'S = ' + fx(S, 3) : '');
      setText('stQ', st >= 3 ? 'adds to ' + fx(sum(q), 3) : '');
      $('stBars').innerHTML = st >= 3 ? barsHTML(CLASSES, q, q.indexOf(Math.max(...q))) : '';
      setText('stNote', notes[st]);
      $('stBack').disabled = st === 0;
      $('stFwd').disabled = st === 3;
    };
    $('stBack').addEventListener('click', () => { st = Math.max(0, st - 1); upd(); });
    $('stFwd').addEventListener('click', () => { st = Math.min(3, st + 1); upd(); });
    $('stAll').addEventListener('click', () => { st = 3; upd(); });
    upd();
    // alternatives table
    const z = [2.5, -1, 0.5];
    const r1 = z.map(v => v / sum(z));
    const r2 = z.map(v => v * v / sum(z.map(u => u * u)));
    const r3 = softmax(z);
    const tr = (nm, v, verdict, cls) => `<tr><td data-l="Recipe">${nm}</td>${v.map((x, i) => `<td class="n" data-l="class ${i + 1}">${fx(x, 3)}</td>`).join('')}<td data-l="Verdict" class="${cls}">${verdict}</td></tr>`;
    $('altTbl').innerHTML =
      tr('z / Σz', r1, `class 2 is ${fx(r1[1], 2)}, a negative probability`, 'bad') +
      tr('z² / Σz²', r2, `score −1 gets ${fx(r2[1], 2)} but score 0.5 gets ${fx(r2[2], 2)}: order broken`, 'bad') +
      tr('exp(z) / Σ exp(z)', r3, 'positive, order kept, adds to 1', 'good');
  })();

  /* ---------- SHIFT ---------- */
  const shiftSec = (() => {
    const base = [2, 0, -1];
    const upd = () => {
      const c = +$('shC').value;
      setText('shCo', fn(c));
      const z = base.map(v => v + c), e = z.map(Math.exp), q = softmax(z);
      $('shTbl').innerHTML = z.map((v, k) => `<tr><td>${CLASSES[k]}</td><td class="n">${fx(v, 0)}</td><td class="n">${fsci(e[k])}</td><td class="n">${fx(q[k], 3)}</td></tr>`).join('');
      $('shBars').innerHTML = barsHTML(CLASSES, q, 0);
    };
    $('shC').addEventListener('input', upd);
    upd();
  })();

  /* ---------- CROSS-ENTROPY ---------- */
  const ceSec = (() => {
    const svg = $('ceSvg');
    const draw = () => {
      const p = +$('ceP').value;
      plot(svg, {
        xmin: 0, xmax: 1, ymin: 0, ymax: 5, h: 220,
        xticks: [[0, '0'], [0.25, '0.25'], [0.5, '0.5'], [0.75, '0.75'], [1, '1']],
        yticks: [[0, '0'], [1, '1'], [2, '2'], [3, '3'], [4, '4'], [5, '5']],
        xlabel: 'p the model gave the true class', ylabel: 'loss = −ln p',
        marks: [p],
        series: [{ f: x => -Math.log(x), cls: 'c', dot: p }]
      });
    };
    const upd = () => {
      const p = +$('ceP').value;
      setText('cePo', fx(p, 2));
      setText('ceR', fx(-Math.log(p), 3));
      setText('ceRp', fx(p, 2));
      draw();
    };
    $('ceP').addEventListener('input', upd);
    watch(svg, upd);
    const rows = [[1, 'sure and right'], [0.9, 'confident and right'], [0.5, 'coin flip'], [0.25, 'one chance in four'], [0.1, 'it expected this rarely'], [0.01, 'almost ruled it out'], [0.001, 'ruled it out: huge loss']];
    $('ceTbl').innerHTML = rows.map(r => `<tr><td class="n" data-l="p">${r[0]}</td><td class="n" data-l="loss">${fx(-Math.log(r[0]), 3)}</td><td data-l="reading">${r[1]}</td></tr>`).join('');

    // entropy bridge
    const y = [0.6, 0.3, 0.1];
    const sl = makeSliders($('enSl'), () => ent());
    const ent = () => {
      const z = sl.get(), q = softmax(z);
      const names = [], vals = [];
      y.forEach((v, k) => { names.push('target y' + (k + 1)); vals.push(v); names.push('model q' + (k + 1)); vals.push(q[k]); });
      $('enBars').innerHTML = names.map((n, i) => `<div class="bar"><span>${n}</span><i${i % 2 === 0 ? ' class="c"' : ''} style="width:${vals[i] * 100}%"></i><em>${fx(vals[i], 3)}</em></div>`).join('');
      const H = entropy(y), C = ceSoft(y, q);
      setText('enH', fx(H, 3)); setText('enC', fx(C, 3)); setText('enG', fx(C - H, 3));
    };
    $('enBtn').addEventListener('click', () => { sl.set(y.map(Math.log)); ent(); });
    ent();
  })();

  /* ---------- SQUARED ERROR vs CE ---------- */
  const mseSec = (() => {
    const q = z => sigmoid(z);
    const ceL = z => -Math.log(q(z));
    const ceG = z => 1 - q(z);                              // size of the slope
    const seL = z => 2 * (1 - q(z)) ** 2;
    const seG = z => 4 * q(z) * (1 - q(z)) ** 2;
    const sv1 = $('msLoss'), sv2 = $('msGrad');
    const xt = [[-8, '−8'], [-4, '−4'], [0, '0'], [4, '4'], [8, '8']];
    const draw = () => {
      const z = +$('msZ').value;
      plot(sv1, {
        xmin: -8, xmax: 8, ymin: 0, ymax: 8.5, h: 200, xticks: xt, yticks: [[0, '0'], [2, '2'], [4, '4'], [6, '6'], [8, '8']],
        xlabel: 'logit gap g (true minus other)', ylabel: 'loss', marks: [z],
        series: [
          { f: ceL, cls: 't', dot: z, label: { x: -6, t: 'cross-entropy', dx: 0, dy: -8 } },
          { f: seL, cls: 'c', dot: z, label: { x: -6.5, t: 'squared error', dx: 0, dy: -8 } }]
      });
      plot(sv2, {
        xmin: -8, xmax: 8, ymin: 0, ymax: 1.1, h: 200, xticks: xt, yticks: [[0, '0'], [0.5, '0.5'], [1, '1']],
        xlabel: 'logit gap g (true minus other)', ylabel: 'size of the slope (the push on z)', marks: [z],
        series: [
          { f: ceG, cls: 't', dot: z, label: { x: -2, t: 'cross-entropy', dx: -90, dy: -8 } },
          { f: seG, cls: 'c', dot: z, label: { x: 1.5, t: 'squared error', dx: 6, dy: -8 } }]
      });
    };
    const upd = () => {
      const z = +$('msZ').value;
      setText('msZo', fn(z));
      setText('msQ', fx(q(z), 4));
      setText('msGc', fx(-ceG(z), 4));
      setText('msGs', fx(-seG(z), 4));
      draw();
    };
    $('msZ').addEventListener('input', upd);
    watch(sv1, upd);
    new ResizeObserver(() => draw()).observe(sv2.parentElement);
    $('msTbl').innerHTML = [0, -2, -5, -8].map(z =>
      `<tr><td class="n" data-l="g">${mi(z)}</td><td class="n" data-l="q">${fx(q(z), 4)}</td><td class="n" data-l="CE loss">${fx(ceL(z), 3)}</td><td class="n" data-l="CE slope">${fx(-ceG(z), 4)}</td><td class="n" data-l="squared-error loss">${fx(seL(z), 3)}</td><td class="n" data-l="squared-error slope">${fx(-seG(z), 4)}</td></tr>`).join('');
  })();

  /* ---------- GRADIENT q - y ---------- */
  const gradSec = (() => {
    let t = 1;
    const sl = makeSliders($('grSl'), () => upd());
    const box = $('grTrue');
    [0, 1, 2].forEach(i => {
      const b = document.createElement('button');
      b.textContent = 'True: ' + CLASSES[i];
      b.id = 'grT' + i;
      b.addEventListener('click', () => { t = i; upd(); });
      box.appendChild(b);
    });
    const upd = () => {
      const z = sl.get(), q = softmax(z), y = [0, 1, 2].map(i => (i === t ? 1 : 0));
      [0, 1, 2].forEach(i => { $('grT' + i).className = i === t ? 'on' : ''; $('grT' + i).setAttribute('aria-pressed', i === t); });
      const h = 1e-4;
      const meas = z.map((_, k) => {
        const a = z.slice(), b = z.slice(); a[k] += h; b[k] -= h;
        return (ceIndex(a, t) - ceIndex(b, t)) / (2 * h);
      });
      $('grTbl').innerHTML = z.map((_, k) => `<tr><td>${CLASSES[k]}</td><td class="n">${fx(q[k], 3)}</td><td class="n">${y[k]}</td><td class="n">${fx(q[k] - y[k], 3)}</td><td class="n">${fx(meas[k], 3)}</td></tr>`).join('');
    };
    upd();
  })();

  /* ---------- STABLE SOFTMAX ---------- */
  const stable = (() => {
    let bits = 32;
    const presets = [['1. big positive', [1002, 1000, 999]], ['2. all negative', [-3, -5, -4]], ['3. big negative', [-1000, -1001, -1002]], ['4. wide range', [0, 100, 90]], ['5. small', [3, 1, 2]]];
    const inRow = $('sbIn');
    const ins = [0, 1, 2].map(i => {
      const inp = document.createElement('input');
      inp.type = 'number'; inp.step = 'any'; inp.id = 'sbIn' + i; inp.setAttribute('aria-label', 'score ' + (i + 1));
      inp.value = presets[0][1][i];
      inp.addEventListener('input', upd);
      inRow.appendChild(inp);
      return inp;
    });
    presets.forEach((p, i) => {
      const b = document.createElement('button');
      b.textContent = p[0];
      b.addEventListener('click', () => { p[1].forEach((v, k) => { ins[k].value = v; }); upd(); });
      $('sbPre').appendChild(b);
    });
    const setBits = b => { bits = b; $('sb32').className = b === 32 ? 'on' : ''; $('sb64').className = b === 64 ? 'on' : ''; $('sb32').setAttribute('aria-pressed', b === 32); $('sb64').setAttribute('aria-pressed', b === 64); upd(); };
    $('sb32').addEventListener('click', () => setBits(32));
    $('sb64').addEventListener('click', () => setBits(64));
    function upd() {
      const z = ins.map(i => +i.value);
      const A = trace(z, bits, 'none'), B = trace(z, bits, 'max'), C = trace(z, bits, 'min');
      const v = a => '(' + a.map(fsci).join(', ') + ')';
      const row = (n, a, b, c) => `<tr><td>${n}</td><td>${a}</td><td>${b}</td><td>${c}</td></tr>`;
      $('sbTbl').innerHTML =
        row('1. shift m', 'none', 'max = ' + fsci(B.m), 'min = ' + fsci(C.m)) +
        row('2. scores used', v(z), v(B.s), v(C.s)) +
        row('3. exp of them', v(A.e), v(B.e), v(C.e)) +
        row('4. sum S', fsci(A.S), fsci(B.S), fsci(C.S)) +
        row('5. q = e / S', v(A.q), v(B.q), v(C.q));
      const bad = a => a.q.some(x => !Number.isFinite(x));
      let note = bad(A) ? 'Without the trick the result is broken (Infinity or NaN). ' : 'Without the trick this input still works, but only because it is small. ';
      note += bad(B) ? 'The max trick failed here (this should not happen).' : 'Subtracting the max gives a clean answer.';
      if (bad(C) && !bad(B)) note += ' Subtracting the min still overflows.';
      if (B.m < 0) note += ' The max is negative (' + fsci(B.m) + '), so z − m adds ' + fsci(-B.m) + ' to every score.';
      setText('sbNote', note);
    }
    upd();
    // log-sum-exp demo, float32
    const z = [0, -200], t = 1;
    const A = trace(z, 32, 'none');
    const naive = -Math.log(A.q[t]);
    const lse = logsumexp(z);
    $('lseTbl').innerHTML =
      `<tr><td>softmax, then ln</td><td>q = ${fvec(A.q, fsci)} so −ln q<sub>true</sub> = ${fsci(naive)}</td></tr>` +
      `<tr><td>logsumexp</td><td>lse = ${fx(lse, 1)}, loss = lse − z<sub>true</sub> = ${fx(lse, 1)} − (${fx(z[t], 0)}) = ${fx(lse - z[t], 1)}</td></tr>`;
  })();

  /* ---------- TEMPERATURE ---------- */
  const tempSec = (() => {
    const sl = makeSliders($('tSl'), () => upd());
    const svg = $('tSvg');
    const getT = () => 10 ** +$('tT').value;
    const draw = () => {
      const z = sl.get(), T = getT();
      plot(svg, {
        xmin: 0.05, xmax: 20, ymin: 0, ymax: 1.05, h: 210, xlog: true,
        xticks: [[0.1, '0.1'], [0.5, '0.5'], [1, '1'], [5, '5'], [20, '20']],
        yticks: [[0, '0'], [0.5, '0.5'], [1, '1']],
        xlabel: 'temperature T (log scale)', ylabel: 'probability', marks: [T],
        series: [
          { f: x => softmax(z, x)[0], cls: 't', dot: T, label: { x: 3, t: 'z1', dy: -7 } },
          { f: x => softmax(z, x)[1], cls: 'c', dot: T, label: { x: 3, t: 'z2', dy: -7 } },
          { f: x => softmax(z, x)[2], cls: 'g', dot: T, label: { x: 3, t: 'z3', dy: 16 } }]
      });
    };
    function upd() {
      const z = sl.get(), T = getT();
      setText('tTo', T < 1 ? fx(T, 2) : fx(T, 1));
      const q = softmax(z, T);
      $('tBars').innerHTML = barsHTML(['z1', 'z2', 'z3'], q, q.indexOf(Math.max(...q)));
      setText('tL0', fvec(softmax(z, 0.01)));
      setText('tLi', fvec(softmax(z, 1000)));
      draw();
    }
    $('tT').addEventListener('input', upd);
    $('tP1').addEventListener('click', () => { $('tT').value = -1; upd(); });
    $('tP2').addEventListener('click', () => { $('tT').value = 0; upd(); });
    $('tP3').addEventListener('click', () => { $('tT').value = 1; upd(); });
    $('tTie').addEventListener('click', () => { sl.set([3, 3, 0]); upd(); });
    watch(svg, upd);
  })();

  /* ---------- LABEL SMOOTHING ---------- */
  const lsSec = (() => {
    let t = 1;
    const svg = $('lsSvg');
    const st = () => ({ eps: +$('lsE').value, K: +$('lsK').value, g: +$('lsG').value });
    const qv = (g, K) => { const e = Math.exp(g), S = e + K - 1; return [e / S].concat(Array(K - 1).fill(1 / S)); };
    const yv = (eps, K) => smoothTarget(eps, K, 1);       // true class first, for the chart setup
    const draw = () => {
      const { eps, K, g } = st();
      const y = yv(eps, K);
      const one = x => Math.log(1 + (K - 1) * Math.exp(-x));
      const smo = x => ceSoft(y, qv(x, K));
      let ymax = 0;
      for (let x = 0; x <= 14; x += 0.5) ymax = Math.max(ymax, one(x), smo(x));
      ymax = Math.ceil(ymax * 2) / 2 + 0.5;
      const gs = eps > 0 ? Math.log(y[0] / y[1]) : null;
      plot(svg, {
        xmin: 0, xmax: 14, ymin: 0, ymax, h: 210,
        xticks: [[0, '0'], [2, '2'], [4, '4'], [6, '6'], [8, '8'], [10, '10'], [12, '12'], [14, '14']],
        yticks: Array.from({ length: Math.floor(ymax) + 1 }, (_, i) => [i, String(i)]),
        xlabel: 'logit gap g', ylabel: 'loss', marks: gs !== null && gs <= 14 ? [g, gs] : [g],
        series: [
          { f: one, cls: 'c', dot: g, label: { x: 9, t: 'one-hot target', dy: -8 } },
          { f: smo, cls: 't', dot: g, label: { x: 9, t: 'smoothed target', dy: -8 } }]
      });
    };
    function upd() {
      const { eps, K, g } = st();
      if (t > K) t = K;
      setText('lsEo', fx(eps, 2)); setText('lsKo', String(K)); setText('lsGo', fn(g));
      const tb = $('lsTrue');
      if (tb.children.length !== K) {
        tb.innerHTML = '';
        for (let i = 1; i <= K; i++) {
          const b = document.createElement('button');
          b.textContent = 'True ' + i; b.dataset.i = i; b.id = 'lsT' + i;
          b.addEventListener('click', () => { t = i; upd(); });
          tb.appendChild(b);
        }
      }
      [...tb.children].forEach((b, i) => { b.className = i + 1 === t ? 'on' : ''; b.setAttribute('aria-pressed', i + 1 === t); });
      const y = smoothTarget(eps, K, t);
      $('lsBars').innerHTML = barsHTML(y.map((_, k) => 'class ' + (k + 1)), y, t - 1, v => fx(v, 3));
      setText('lsSum', fx(sum(y), 3));
      const yy = yv(eps, K), q = qv(g, K);
      setText('lsQ', fx(q[0], 4));
      const l1 = Math.log(1 + (K - 1) * Math.exp(-g));
      setText('lsL1', l1 < 1e-3 ? l1.toExponential(2) : fx(l1, 4));
      setText('lsL2', fx(ceSoft(yy, q), 3));
      setText('lsGs', eps > 0 ? fx(Math.log(yy[0] / yy[1]), 2) : 'infinite');
      setText('lsH', fx(entropy(yy), 3));
      draw();
    }
    ['lsE', 'lsK', 'lsG'].forEach(id => $(id).addEventListener('input', upd));
    watch(svg, upd);
  })();

  /* ---------- GAUSSIAN NLL ---------- */
  const nllSec = (() => {
    const svg = $('nlSvg');
    const draw = () => {
      const d = +$('nlD').value, s = +$('nlS').value;
      const L = x => Math.log(x) + d * d / (2 * x * x);
      const W = x => d * d / (2 * x * x);
      const Lm = Math.log(d) + 0.5;
      const ymin = Math.min(Lm - 1, -0.5), ymax = ymin + 8;
      plot(svg, {
        xmin: 0.2, xmax: 8, ymin, ymax, h: 220,
        xticks: [[1, '1'], [2, '2'], [4, '4'], [6, '6'], [8, '8']],
        yticks: Array.from({ length: Math.floor(ymax) - Math.ceil(ymin) + 1 }, (_, i) => [Math.ceil(ymin) + i, mi(Math.ceil(ymin) + i)]),
        xlabel: 'σ', ylabel: 'loss for this one example', marks: [d],
        series: [
          { f: L, cls: 't', dot: s, label: { x: 6.2, t: 'ln σ + d²/(2σ²)', dy: -8, dx: -110 } },
          { f: W, cls: 'c', dash: true, dot: s, label: { x: 4.2, t: 'without ln σ', dy: 18, dx: -20 } }]
      });
    };
    const upd = () => {
      const d = +$('nlD').value, s = +$('nlS').value;
      setText('nlDo', fx(d, 1)); setText('nlSo', fx(s, 1));
      const L = Math.log(s) + d * d / (2 * s * s), slope = 1 / s - d * d / s ** 3;
      setText('nlL', fx(L, 3)); setText('nlG', fx(slope, 3)); setText('nlB', fx(d, 1));
      setText('nlM', fx(Math.log(d) + 0.5, 3)); setText('nlW', fx(d * d / (2 * s * s), 3));
      setText('nlNote', Math.abs(slope) < 0.005 ? 'Slope is about 0: this σ is the minimum, σ = d.' : slope > 0 ? 'Slope is positive: lowering σ lowers the loss.' : 'Slope is negative: raising σ lowers the loss.');
      draw();
    };
    ['nlD', 'nlS'].forEach(id => $(id).addEventListener('input', upd));
    watch(svg, upd);
    const buses = [['easy bus', 0.5], ['hard bus', 4]];
    $('nlTbl').innerHTML = buses.map(b => {
      const d = b[1];
      return `<tr><td data-l="Bus">${b[0]}</td><td class="n" data-l="miss d">${d}</td><td class="n" data-l="fixed σ = 1">${fx(d * d / 2, 3)}</td><td class="n" data-l="learned σ = d">${d}</td><td class="n" data-l="learned L">${fx(Math.log(d) + 0.5, 3)}</td></tr>`;
    }).join('');
  })();

  /* ---------- COPY BUTTONS + BUG DEMO ---------- */
  const codeSec = (() => {
    document.querySelectorAll('button[data-copy]').forEach(b => {
      b.addEventListener('click', () => {
        const text = $(b.dataset.copy).textContent;
        const done = msg => { b.textContent = msg; setTimeout(() => { b.textContent = 'Copy'; }, 1500); };
        try {
          navigator.clipboard.writeText(text).then(() => done('Copied'), () => done('Copy failed'));
        } catch (e) { done('Copy failed'); }
      });
    });
    const z = [2, 0, -1];
    const right = ceIndex(z, 0), bug = ceIndex(softmax(z), 0), floor = ceIndex([1, 0, 0], 0);
    setText('bugOut', `correct loss ${fx(right, 3)} | with softmax first (bug) ${fx(bug, 3)} | lowest the bug can ever reach ${fx(floor, 3)}`);
  })();

  /* ---------- DRILLS ---------- */
  const drill = (root, cfg) => {
    let p = null;
    const id = root.id;
    root.innerHTML = `<h3 style="margin-top:0">${cfg.title}</h3><div class="prob" id="${id}-q"></div>` +
      cfg.fields.map((f, i) => `<div class="fld"><span>${f}</span><div><input type="text" id="${id}-f${i}" autocomplete="off" aria-label="${f}"><b class="res" id="${id}-r${i}"></b></div></div>`).join('') +
      `<div class="row"><button id="${id}-new">New problem</button><button id="${id}-chk">Check</button></div><div class="sol" id="${id}-sol" hidden></div>`;
    const fresh = () => {
      p = cfg.gen(Math.random);
      $(id + '-q').innerHTML = cfg.show(p);
      cfg.fields.forEach((_, i) => { $(`${id}-f${i}`).value = ''; setText(`${id}-r${i}`, ''); });
      $(id + '-sol').hidden = true;
    };
    $(id + '-new').addEventListener('click', fresh);
    $(id + '-chk').addEventListener('click', () => {
      const ans = cfg.fields.map((_, i) => $(`${id}-f${i}`).value);
      const ok = cfg.check(p, ans);
      ok.forEach((v, i) => {
        const r = $(`${id}-r${i}`);
        r.textContent = v ? 'correct' : 'not quite';
        r.className = 'res ' + (v ? 'good' : 'bad');
      });
      $(id + '-sol').innerHTML = cfg.solve(p);
      $(id + '-sol').hidden = false;
    });
    fresh();
  };

  const LN_NOTE = { 0.5: '= −ln 2', 1: '= 0', 2: '= ln 2', 4: '= 2 ln 2' };
  const eTxt = v => v === 0 ? 'e⁰ = 1' : v === -1 ? 'e⁻¹ ≈ 0.37' : 'e⁻² ≈ 1/7 ≈ 0.14';

  drill($('dA'), {
    title: 'Drill A: stable softmax',
    gen: genA, check: checkA,
    fields: ['Subtract (one number)', 'Probabilities, in the same order (comma separated)'],
    show: p => `Compute softmax(z) stably for z = ${fint(p.z)}.`,
    solve: p => {
      const s = solveA(p);
      const neg = s.sub < 0 ? ` The max is negative, so subtracting it adds ${fx(-s.sub, 0)} to every score.` : '';
      return `<p><b>1.</b> Subtract the max, m = ${mi(s.sub)}.${neg}</p>` +
        `<p><b>2.</b> z − m = ${fint(s.shifted)}.</p>` +
        `<p><b>3.</b> Exponentiate, with e⁰ = 1, e⁻¹ ≈ 0.37, e⁻² ≈ 1/7 ≈ 0.14: ${s.shifted.map(eTxt).join('; ')}.</p>` +
        `<p><b>4.</b> Sum ≈ ${s.eA.map(v => fx(v, 2)).join(' + ')} = ${fx(s.SA, 2)}.</p>` +
        `<p><b>5.</b> Divide each by ${fx(s.SA, 2)}: q ≈ ${fvec2(s.qA)}. With exact exponentials: ${fvec(s.q)}. Two decimals within about 0.02 is accepted.</p>`;
    }
  });

  drill($('dB'), {
    title: 'Drill B: temperature',
    gen: genB, check: checkB,
    fields: ['softmax(z / T), as a vector', 'as T → 0⁺, softmax(z / T) →', 'as T → ∞, softmax(z / T) →'],
    show: p => `z = ${fint(p.z)}, T = ${p.T}.`,
    solve: p => {
      const s = solveB(p);
      return `<p><b>1.</b> Divide by T: z/T = ${fint(s.x)}.</p>` +
        `<p><b>2.</b> Subtract the max (${mi(s.m)}) to keep exponentials small: ${fint(s.shifted)}.</p>` +
        `<p><b>3.</b> Exponentiate: ${s.shifted.map(eTxt).join('; ')}. Sum ≈ ${fx(s.SA, 2)}.</p>` +
        `<p><b>4.</b> Divide: softmax(z/T) ≈ ${fvec2(s.qA)} (exact ${fvec(s.q)}).</p>` +
        `<p><b>5.</b> T → 0⁺: gaps blow up, so all the mass goes to the max. Answer ${fvec(s.lim0, v => fx(v, 3))}${s.lim0.filter(v => v > 0).length > 1 ? ' (a tie at the top splits the mass evenly)' : ''}.</p>` +
        `<p><b>6.</b> T → ∞: every z/T → 0, every exponential → 1, so q = 1/K = 1/${p.z.length} each: ${fvec2(s.limInf)}.</p>`;
    }
  });

  drill($('dC'), {
    title: 'Drill C: label smoothing',
    gen: genC, check: checkC,
    fields: ['Target vector y (K numbers, comma separated)'],
    show: p => `ε = ${p.eps}, K = ${p.K}, true class ${p.t} (counting from 1), using y_k = (1 − ε)·1[k = true class] + ε/K.`,
    solve: p => {
      const s = solveC(p);
      return `<p><b>1.</b> Every class gets ε/K = ${p.eps}/${p.K} = ${fx(s.other, 4)}.</p>` +
        `<p><b>2.</b> The true class (number ${p.t}) also gets 1 − ε = ${fx(1 - p.eps, 2)}, so it holds ${fx(1 - p.eps, 2)} + ${fx(s.other, 4)} = ${fx(s.tru, 4)}.</p>` +
        `<p><b>3.</b> y = ${fvec(s.y, v => fx(v, 3))}.</p>` +
        `<p><b>4.</b> Check the sum: ${fx(sum(s.y), 3)}.</p>`;
    }
  });

  drill($('dD'), {
    title: 'Drill D: Gaussian NLL',
    gen: genD, check: checkD,
    fields: ['NLL value (2 decimals)', 'Best σ for this μ and y'],
    show: p => `A network predicts μ = ${p.mu} and σ = ${p.sigma} for target y = ${p.y}. Using L = ln σ + (y − μ)² / (2σ²), (1) find L, (2) find the σ &gt; 0 that minimizes L for this μ and y.`,
    solve: p => {
      const s = solveD(p);
      return `<p><b>1.</b> Miss: y − μ = ${mi(p.y - p.mu)}, squared = ${s.d * s.d}.</p>` +
        `<p><b>2.</b> ln σ = ln ${p.sigma} ${LN_NOTE[p.sigma]} ≈ ${fx(s.lnS, 3)} (ln 2 ≈ 0.693).</p>` +
        `<p><b>3.</b> (y − μ)² / (2σ²) = ${s.d * s.d} / (2 · ${p.sigma * p.sigma}) = ${fx(s.sq, 3)}.</p>` +
        `<p><b>4.</b> L = ${fx(s.lnS, 3)} + ${fx(s.sq, 3)} = <b>${fx(s.L, 3)}</b>.</p>` +
        `<p><b>5.</b> Best σ: slope 1/σ − d²/σ³ = 0 gives σ = d = |y − μ| = <b>${s.best}</b>. There L = ln ${s.best} + ½ ≈ ${fx(s.Lbest, 3)}.</p>`;
    }
  });
}
}
