{
const $ = id => document.getElementById(id);
const mn = s => String(s).replace(/-/g, '−');
const fmt = (v, d = 2) => isFinite(v) ? mn(+v.toFixed(d)) : (isNaN(v) ? 'NaN' : (v > 0 ? '∞' : '−∞'));
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const path = pts => 'M' + pts.map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join('L');
const clampY = (g, y) => Math.max(-50, Math.min(g.H + 50, y));

// ---------- tiny SVG plotter ----------
function plot(svg, dom, draw, o = {}) {
  const W = svg.clientWidth || 600, H = +svg.dataset.h || 240;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('height', H);
  const p = { l: o.l ?? 44, r: o.r ?? 14, t: o.t ?? 12, b: o.b ?? 30 };
  const [x0, x1] = dom.x, [y0, y1] = dom.y, lg = !!o.logx;
  const tx = v => lg ? Math.log10(v) : v;
  const sx = x => p.l + (tx(x) - tx(x0)) / (tx(x1) - tx(x0)) * (W - p.l - p.r);
  const sy = y => H - p.b - (y - y0) / (y1 - y0) * (H - p.t - p.b);
  const ix = X => { const t = (X - p.l) / (W - p.l - p.r); return lg ? 10 ** (tx(x0) + t * (tx(x1) - tx(x0))) : x0 + t * (x1 - x0); };
  const iy = Y => y0 + (H - p.b - Y) / (H - p.t - p.b) * (y1 - y0);
  const g = { sx, sy, ix, iy, W, H, p };
  const gc = o.grid || 'var(--rule)', xf = o.xf || mn, yf = o.yf || mn;
  let a = '';
  for (const v of o.xt || []) a += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${p.t}" y2="${H - p.b}" stroke="${gc}"/><text x="${sx(v)}" y="${H - p.b + 18}" text-anchor="middle">${xf(v)}</text>`;
  for (const v of o.yt || []) a += `<line x1="${p.l}" x2="${W - p.r}" y1="${sy(v)}" y2="${sy(v)}" stroke="${gc}"/><text x="${p.l - 6}" y="${sy(v) + 4}" text-anchor="end">${yf(v)}</text>`;
  if (o.xl) a += `<text x="${W - p.r}" y="${H - p.b - 6}" text-anchor="end">${o.xl}</text>`;
  if (o.yl) a += `<text x="${p.l + 6}" y="${p.t + 13}">${o.yl}</text>`;
  svg.innerHTML = a + draw(g);
  svg._g = g;
  return g;
}
const watch = (svg, fn) => { const ro = new ResizeObserver(() => fn()); ro.observe(svg); };
const svgPt = (svg, e) => { const r = svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };

// ---------- hero: one training loop ----------
const HX = [1, 2, 3, 4, 5, 6], HY = [4, 7, 8, 12, 13, 17];
let hw = 0, hb = 0, hHist = [], hTimer = null, hBusy = false;
const hLoss = (w, b) => HX.reduce((s, x, i) => s + 0.5 * (w * x + b - HY[i]) ** 2, 0) / HX.length;
const hGrad = (w, b) => { let gw = 0, gb = 0; HX.forEach((x, i) => { const r = w * x + b - HY[i]; gw += r * x; gb += r; }); return [gw / 6, gb / 6]; };
function hDraw() {
  plot($('heroSvg'), { x: [0, 7], y: [0, 22] }, g => {
    let s = '';
    HX.forEach((x, i) => { const yh = hw * x + hb; s += `<line x1="${g.sx(x)}" x2="${g.sx(x)}" y1="${g.sy(HY[i])}" y2="${clampY(g, g.sy(yh))}" stroke="#ff9f87" stroke-width="3" stroke-linecap="round"/>`; });
    s += `<line x1="${g.sx(0)}" y1="${clampY(g, g.sy(hb))}" x2="${g.sx(7)}" y2="${clampY(g, g.sy(hw * 7 + hb))}" stroke="#fff" stroke-width="3"/>`;
    HX.forEach((x, i) => s += `<circle cx="${g.sx(x)}" cy="${g.sy(HY[i])}" r="7" fill="#0b5d63" stroke="#fff" stroke-width="2.5"/>`);
    const ly = hw * 6.6 + hb;
    if (ly > 1 && ly < 21) s += `<text class="lab" x="${g.sx(6.6)}" y="${g.sy(ly) + (ly > 17 ? 22 : -12)}" text-anchor="end">model ŷ = ${fmt(hw)}·x + ${fmt(hb)}</text>`;
    s += `<text class="lab" x="${g.sx(1) + 12}" y="${g.sy(4) - 10}">data: one day</text>`;
    const r6 = hw * 6 + hb - 17;
    if (Math.abs(r6) > 1.5) s += `<text x="${g.sx(6) - 10}" y="${clampY(g, g.sy(17 + r6 / 2))}" text-anchor="end" style="fill:#ffb49f;font-weight:600">miss ${fmt(r6, 1)}</text>`;
    return s;
  }, { xt: [0, 1, 2, 3, 4, 5, 6, 7], yt: [0, 5, 10, 15, 20], xl: 'traffic level', yl: 'minutes late', grid: '#ffffff26' });
  const n = Math.max(20, hHist.length), top = hHist[0] * 1.1;
  plot($('heroLoss'), { x: [0, n], y: [0, top] }, g => {
    const pts = hHist.map((v, i) => [g.sx(i), Math.max(g.p.t, g.sy(Math.min(v, top * 2)))]);
    const last = hHist[hHist.length - 1];
    return `<path d="${path(pts)}" fill="none" stroke="#ffb49f" stroke-width="2.5"/><circle cx="${pts[pts.length - 1][0]}" cy="${pts[pts.length - 1][1]}" r="4.5" fill="#fff"/><text class="lab" x="${g.W - 14}" y="${g.p.t + 13}" text-anchor="end">loss ${fmt(last, last > 100 ? 0 : 3)} after ${hHist.length - 1} steps</text>`;
  }, { yt: [0], xl: 'step', grid: '#ffffff26', b: 26, l: 14, yf: () => '' });
}
function hText(w, b) {
  const L = hLoss(w, b), [gw, gb] = hGrad(w, b);
  $('hl0').textContent = `ŷ = ${fmt(w)}·x + ${fmt(b)} for all 6 days`;
  $('hl1').textContent = `L = average ½(ŷ − y)² = ${fmt(L, 3)}`;
  $('hl2').textContent = `∂L/∂w = ${fmt(gw)},  ∂L/∂b = ${fmt(gb)}`;
  return [gw, gb];
}
function hStep(anim) {
  if (hBusy) return;
  const lr = +$('hLr').value, [gw, gb] = hText(hw, hb);
  const apply = () => {
    hw -= lr * gw; hb -= lr * gb;
    $('hl3').textContent = `w ← ${fmt(hw)},  b ← ${fmt(hb)}  (lr ${lr})`;
    hHist.push(hLoss(hw, hb)); hDraw();
    if (!isFinite(hw) || hHist[hHist.length - 1] > 1e6) { hStop(); $('hl3').textContent = 'Diverged: the loss blew up. Lower the learning rate and press Reset.'; }
  };
  const lis = [...document.querySelectorAll('#hLoop li')];
  if (!anim || reduce) { lis.forEach(l => l.classList.toggle('act', l.dataset.i === '3')); apply(); return; }
  hBusy = true;
  [0, 1, 2, 3].forEach(i => setTimeout(() => { lis.forEach(l => l.classList.toggle('act', +l.dataset.i === i)); if (i === 3) { apply(); hBusy = false; } }, i * 260));
}
function hStop() { clearInterval(hTimer); hTimer = null; $('hRun').textContent = 'Run'; $('hRun').classList.remove('on'); }
function hReset() { hStop(); hw = 0; hb = 0; hHist = [hLoss(0, 0)]; hText(0, 0); $('hl3').textContent = 'w ← w − lr·∂L/∂w,  b ← b − lr·∂L/∂b'; document.querySelectorAll('#hLoop li').forEach(l => l.classList.remove('act')); hDraw(); }
$('hStep').onclick = () => { hStop(); hStep(true); };
$('hRun').onclick = () => { if (hTimer) return hStop(); $('hRun').textContent = 'Pause'; $('hRun').classList.add('on'); hTimer = setInterval(() => { hStep(false); if (hHist.length > 300) hStop(); }, 90); };
$('hReset').onclick = hReset;
$('hLr').oninput = () => { $('hLrO').textContent = $('hLr').value; };
hReset(); watch($('heroSvg'), hDraw);

// ---------- quiz component ----------
function quiz(el, items, opts) {
  let i = 0, score = 0, done = false;
  const render = () => {
    const it = items[i], last = i === items.length - 1;
    el.innerHTML = `<p class="note">${i + 1} of ${items.length} · ${score} right so far</p><p class="q">${it.q}</p><div class="row">${opts.map((o, j) => `<button data-j="${j}">${o}</button>`).join('')}</div><p class="fb" aria-live="polite"></p><button class="nx" hidden>${last ? 'Start over' : 'Next'}</button>`;
    el.querySelectorAll('[data-j]').forEach(b => b.onclick = () => {
      if (done) return; done = true;
      const ok = +b.dataset.j === it.a; if (ok) score++;
      b.classList.add('on');
      el.querySelector('.fb').innerHTML = `<span class="${ok ? 'good' : 'bad'}">${ok ? 'Right.' : 'No: ' + opts[it.a] + '.'}</span> ${it.why}${last ? ` <b>Final: ${score} of ${items.length}.</b>` : ''}`;
      const nx = el.querySelector('.nx'); nx.hidden = false; nx.focus();
    });
    el.querySelector('.nx').onclick = () => { i = (i + 1) % items.length; if (!i) score = 0; done = false; render(); };
  };
  render();
}
quiz($('qTypes'), [
  { q: 'Predict tomorrow\'s electricity use from past days\' recorded use.', a: 0, why: 'Every past day comes with its measured answer.' },
  { q: '200 X-rays labelled by doctors, 50,000 with no label.', a: 1, why: 'Only some examples have answers.' },
  { q: 'Hide the color of photos and train a model to put it back.', a: 2, why: 'The answer is a hidden piece of the data itself.' },
  { q: 'Split thousands of bus calls into groups. Nobody says what the groups are.', a: 3, why: 'No answers at all; it finds structure, like k-means.' },
  { q: 'A simulated robot is scored by how far it walks before falling.', a: 4, why: 'The answer is a score that arrives after acting.' },
  { q: 'Gradient descent.', a: 5, why: 'It is an algorithm. It is used inside supervised, self-supervised and the rest.' },
  { q: 'A CNN.', a: 5, why: 'It is a model, not a type of learning.' }
], ['Supervised', 'Semi-supervised', 'Self-supervised', 'Unsupervised', 'Reinforcement', 'Not a type']);
quiz($('qParams'), [
  { q: 'Traffic level on a given day', a: 0, why: 'Measured from the world. Not learned, not chosen.' },
  { q: 'w1, the weight on rain', a: 1, why: 'Training sets it.' },
  { q: 'The learning rate', a: 2, why: 'You pick it before training; it belongs to the algorithm.' },
  { q: 'b in ŷ = w·x + b', a: 1, why: 'Training sets it, just like a weight.' },
  { q: 'k in kNN', a: 2, why: 'Chosen on validation data. kNN has no learned parameters.' },
  { q: 'λ in ridge', a: 2, why: 'Chosen; it sets how hard the penalty pulls weights to 0.' },
  { q: 'Polynomial degree', a: 2, why: 'Chosen; the coefficients are the parameters.' },
  { q: 'The center positions in k-means', a: 1, why: 'The algorithm moves them: learned.' },
  { q: 'K in k-means', a: 2, why: 'Chosen before running.' },
  { q: 'Batch size', a: 2, why: 'A setting of the algorithm.' },
  { q: 'The numbers inside a CNN filter', a: 1, why: 'Learned. Filter size and count are chosen.' },
  { q: 'h in KDE', a: 2, why: 'Chosen on held-out data. KDE has no learned parameters.' },
  { q: 'The 1 in the "is bus 40" column', a: 0, why: 'An input. The weight on that column is the parameter.' },
  { q: 'Number of epochs', a: 2, why: 'Chosen before training.' }
], ['Input (measured)', 'Parameter (learned)', 'Hyperparameter (chosen)']);

// ---------- model: price + one-hot ----------
function price() {
  const s = +$('pSize').value, a = +$('pAge').value, v = 150 * s - a + 20;
  $('pSizeO').textContent = s; $('pAgeO').textContent = a;
  $('pEq').innerHTML = `<span class="pill pp">150</span> × <span class="pill pi">${s}</span> + <span class="pill pp">(−1)</span> × <span class="pill pi">${a}</span> + <span class="pill pp">20</span> = ${fmt(150 * s, 1)} − ${a} + 20`;
  $('pOut').textContent = '$' + Math.round(v * 1000).toLocaleString('en-US');
}
$('pSize').oninput = $('pAge').oninput = price; price();
function oh(b) {
  document.querySelectorAll('#ohBtns button').forEach(x => x.classList.toggle('on', +x.dataset.b === b));
  $('ohNum').innerHTML = `Column "bus" = ${b}. The model adds w × ${b}, so bus 40's effect is forced to be exactly 2× bus 20's and 5.7× bus 7's, whatever the data says.`;
  $('ohHot').innerHTML = `Columns (is 7, is 20, is 40) = (${[7, 20, 40].map(x => x === b ? 1 : 0).join(', ')}). The model adds w<sub>${b}</sub>, a weight bus ${b} learns for itself.`;
}
document.querySelectorAll('#ohBtns button').forEach(x => x.onclick = () => oh(+x.dataset.b)); oh(20);

// ---------- loss: outlier ----------
function outl() {
  const X = +$('oX').value, v = [10, 11, 12, 13, X], mean = v.reduce((a, b) => a + b) / 5, med = 12;
  $('oXO').textContent = X; $('oMean').textContent = fmt(mean, 1); $('oMed').textContent = med;
  const ab = v.map(x => Math.abs(x - mean)), sq = v.map(x => (x - mean) ** 2);
  const sh = arr => arr[4] / arr.reduce((a, b) => a + b);
  $('oBars').innerHTML = [['Squared', sh(sq), 'c'], ['Absolute', sh(ab), '']].map(([n, s, c]) => `<div class="bar"><span>${n}</span><i class="${c}" style="width:${(s * 100).toFixed(1)}%"></i><em>${(s * 100).toFixed(0)}%</em></div>`).join('');
  const top = Math.max(40, X) + 8;
  plot($('oSvg'), { x: [0, top], y: [0, 1] }, g => {
    let s = `<line x1="${g.sx(0)}" x2="${g.sx(top)}" y1="${g.sy(0.45)}" y2="${g.sy(0.45)}" stroke="var(--mute)"/>`;
    v.forEach(x => s += `<circle cx="${g.sx(x)}" cy="${g.sy(0.45)}" r="6" fill="var(--ink)"/>`);
    s += `<line x1="${g.sx(mean)}" x2="${g.sx(mean)}" y1="${g.sy(0.95)}" y2="${g.sy(0.45)}" stroke="var(--coral)" stroke-width="2.5"/><text class="lab" x="${g.sx(mean) + 6}" y="${g.sy(0.85)}" style="fill:var(--coral)">mean ${fmt(mean, 1)}</text>`;
    s += `<line x1="${g.sx(med)}" x2="${g.sx(med)}" y1="${g.sy(0.45)}" y2="${g.sy(0.02)}" stroke="var(--teal)" stroke-width="2.5"/><text class="lab" x="${g.sx(med) + 6}" y="${g.sy(0.08)}" style="fill:var(--teal)">median 12</text>`;
    s += `<text x="${g.sx(X)}" y="${g.sy(0.45) - 12}" text-anchor="middle">${X}</text>`;
    return s;
  }, { b: 6, t: 6, l: 14 });
}
$('oX').oninput = outl; outl(); watch($('oSvg'), outl);

// ---------- gradient descent on (3w − 30)² ----------
let gPath = [6];
const gL = w => (3 * w - 30) ** 2, gGr = w => 6 * (3 * w - 30);
function gdDraw() {
  const lr = +$('gLr').value, w = gPath[gPath.length - 1], m = 1 - 18 * lr;
  $('gLrO').textContent = lr; $('gW').textContent = fmt(w, 3); $('gG').textContent = fmt(gGr(w), 2); $('gL').textContent = fmt(gL(w), 2); $('gM').textContent = fmt(m, 2);
  $('gNote').textContent = Math.abs(m) < 1 ? (m >= 0 ? `Each step keeps ${fmt(m * 100, 0)}% of the distance to 10, on the same side: converges${m > 0.7 ? ', slowly' : ''}.` : `Each step flips to the other side of 10 but lands closer (×${fmt(m, 2)}): converges while bouncing.`) : `Each step lands ${fmt(Math.abs(m), 2)}× farther from 10 than before: diverges. Needs lr < 1/9 ≈ 0.11.`;
  plot($('gSvg'), { x: [-6, 26], y: [0, 1300] }, g => {
    const curve = []; for (let x = -6; x <= 26; x += 0.25) curve.push([g.sx(x), clampY(g, g.sy(gL(x)))]);
    let s = `<path d="${path(curve)}" fill="none" stroke="var(--mute)" stroke-width="2"/>`;
    s += `<text class="lab" x="${g.sx(10)}" y="${g.sy(0) - 8}" text-anchor="middle">best w = 10</text>`;
    const pts = gPath.map(w => [g.sx(Math.max(-8, Math.min(28, w))), clampY(g, g.sy(gL(w)))]);
    if (pts.length > 1) s += `<path d="${path(pts)}" fill="none" stroke="var(--coral)" stroke-width="2" stroke-dasharray="5 4"/>`;
    pts.forEach((p, i) => s += `<circle cx="${p[0]}" cy="${p[1]}" r="${i === pts.length - 1 ? 7 : 4.5}" fill="${i === pts.length - 1 ? 'var(--coral)' : 'var(--bg)'}" stroke="var(--coral)" stroke-width="2"/>`);
    return s;
  }, { xt: [-5, 0, 5, 10, 15, 20, 25], yt: [0, 400, 800, 1200], xl: 'weight w', yl: 'loss' });
}
const gReset = () => { gPath = [6]; gdDraw(); };
$('gStep').onclick = () => { const w = gPath[gPath.length - 1]; if (Math.abs(w) < 1e6) gPath.push(w - +$('gLr').value * gGr(w)); gdDraw(); };
$('gReset').onclick = gReset;
$('gLr').oninput = gReset;
document.querySelectorAll('[data-lr]').forEach(b => b.onclick = () => { $('gLr').value = b.dataset.lr; gReset(); });
gReset(); watch($('gSvg'), gdDraw);

function batch() {
  const B = 2 ** +$('bB').value, N = Math.max(1, +$('eN').value || 1), E = Math.max(1, +$('eE').value || 1), noise = 1 / Math.sqrt(B);
  $('bBO').textContent = B; $('bNoise').style.width = (noise * 100) + '%'; $('bNoiseO').textContent = fmt(noise, 3);
  const per = Math.ceil(N / B), rem = N % B;
  $('eOut').innerHTML = `B = ${B}: <b>${per}</b> updates per epoch${rem ? ` (last batch has ${rem})` : ''}, <b>${(per * E).toLocaleString('en-US')}</b> in total.`;
}
$('bB').oninput = $('eN').oninput = $('eE').oninput = batch; batch();

// ---------- winner's curse ----------
const gauss = () => { let u = Math.random() || 1e-9, v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
let wcGaps = [], wcLast = null;
function wcDraw() {
  plot($('wcSvg'), { x: [0.78, 0.98], y: [0, 1] }, g => {
    if (!wcLast) return `<text x="${g.W / 2}" y="${g.H / 2}" text-anchor="middle">Press "Try 30 settings"</text>`;
    const { t, v, bi } = wcLast; let s = '';
    v.forEach((x, i) => s += `<circle cx="${g.sx(x)}" cy="${g.sy(0.2 + 0.6 * ((i * 7) % 30) / 30)}" r="${i === bi ? 8 : 5}" fill="${i === bi ? 'var(--coral)' : 'var(--mute)'}" opacity="${i === bi ? 1 : 0.55}"/>`);
    s += `<line x1="${g.sx(t[bi])}" x2="${g.sx(t[bi])}" y1="${g.sy(1)}" y2="${g.sy(0)}" stroke="var(--teal)" stroke-width="2.5"/><text class="lab" x="${g.sx(t[bi]) - 6}" y="${g.sy(0.92)}" text-anchor="end" style="fill:var(--teal)">true</text>`;
    return s;
  }, { xt: [0.8, 0.85, 0.9, 0.95], xf: v => Math.round(v * 100) + '%', xl: 'validation score', l: 14 });
}
$('wcRun').onclick = () => {
  const t = [...Array(30)].map(() => 0.86 + Math.random() * 0.02), v = t.map(x => x + gauss() * 0.027);
  let bi = 0; v.forEach((x, i) => { if (x > v[bi]) bi = i; });
  wcLast = { t, v, bi }; wcGaps.push(v[bi] - t[bi]);
  $('wcBest').textContent = (v[bi] * 100).toFixed(1) + '%'; $('wcTest').textContent = (t[bi] * 100).toFixed(1) + '%';
  $('wcGap').textContent = '+' + (wcGaps.reduce((a, b) => a + b) / wcGaps.length * 100).toFixed(1) + ' pts (' + wcGaps.length + ' runs)';
  wcDraw();
};
wcDraw(); watch($('wcSvg'), wcDraw);

// ---------- polynomial over/underfitting ----------
function rng(s) { return () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const R = rng(11), rg = () => { const u = R() || 1e-9, v = R(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const truth = x => Math.sin(2.6 * x) + 0.4 * x;
const TX = [...Array(10)].map((_, i) => -1 + 2 * i / 9), TY = TX.map(x => truth(x) + rg() * 0.2);
const VX = [...Array(12)].map((_, i) => -0.95 + 1.9 * i / 11 + (R() - 0.5) * 0.05), VY = VX.map(x => truth(x) + rg() * 0.2);
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) { if (r === c) continue; const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}
function polyfit(d, lam) {
  const n = d + 1, A = [...Array(n)].map(() => Array(n).fill(0)), b = Array(n).fill(0);
  TX.forEach((x, i) => { const p = [...Array(n)].map((_, j) => x ** j); for (let j = 0; j < n; j++) { b[j] += p[j] * TY[i]; for (let k = 0; k < n; k++) A[j][k] += p[j] * p[k]; } });
  for (let j = 1; j < n; j++) A[j][j] += Math.max(lam, 1e-12);
  return solve(A, b);
}
const pev = (c, x) => c.reduce((s, w, j) => s + w * x ** j, 0);
const mse = (c, X, Y) => X.reduce((s, x, i) => s + (pev(c, x) - Y[i]) ** 2, 0) / X.length;
const lamOf = v => v < 0 ? 0 : 10 ** (v - 8);
const lamTxt = v => v < 0 ? '0' : '1e' + mn(v - 8);
function fitDraw() {
  const d = +$('fD').value, lv = +$('fL').value, lam = lamOf(lv);
  $('fDO').textContent = d; $('fLO').textContent = lamTxt(lv);
  const all = [...Array(10)].map((_, k) => { const c = polyfit(k, lam); return { c, tr: mse(c, TX, TY), va: mse(c, VX, VY) }; });
  const cur = all[d], best = all.reduce((bi, r, k) => r.va < all[bi].va ? k : bi, 0), vb = all[best].va;
  $('fTr').textContent = fmt(cur.tr, 3); $('fVa').textContent = fmt(cur.va, 3);
  $('fW').textContent = Math.round(Math.max(...cur.c.map(Math.abs))).toLocaleString('en-US');
  const dx = d === best ? 'best' : cur.va < vb * 1.25 ? 'about right' : d < best ? 'underfit' : cur.tr < 1e-4 ? 'memorized' : 'overfit';
  const el = $('fDx'); el.textContent = dx; el.className = /best|right/.test(dx) ? 't' : 'c';
  plot($('fSvg'), { x: [-1.1, 1.1], y: [-2.4, 2.4] }, g => {
    const pts = []; for (let x = -1.08; x <= 1.08; x += 0.01) pts.push([g.sx(x), clampY(g, g.sy(pev(cur.c, x)))]);
    let s = `<path d="${path(pts)}" fill="none" stroke="var(--ink)" stroke-width="2.5"/>`;
    TX.forEach((x, i) => s += `<circle cx="${g.sx(x)}" cy="${g.sy(TY[i])}" r="6" fill="var(--teal)"/>`);
    VX.forEach((x, i) => s += `<circle cx="${g.sx(x)}" cy="${g.sy(VY[i])}" r="5.5" fill="var(--bg)" stroke="var(--coral)" stroke-width="2.5"/>`);
    return s;
  }, { yt: [-2, -1, 0, 1, 2], l: 30 });
  const ly = v => Math.max(-4, Math.min(1.5, Math.log10(Math.max(v, 1e-6))));
  plot($('fU'), { x: [-0.5, 9.5], y: [-4, 1.5] }, g => {
    const tr = all.map((r, k) => [g.sx(k), g.sy(ly(r.tr))]), va = all.map((r, k) => [g.sx(k), g.sy(ly(r.va))]);
    let s = `<rect x="${g.sx(d - 0.4)}" y="${g.p.t}" width="${g.sx(0.8) - g.sx(0)}" height="${g.H - g.p.t - g.p.b}" fill="var(--card)"/>`;
    s += `<path d="${path(tr)}" fill="none" stroke="var(--teal)" stroke-width="2.5"/><path d="${path(va)}" fill="none" stroke="var(--coral)" stroke-width="2.5"/>`;
    tr.forEach(p => s += `<circle cx="${p[0]}" cy="${p[1]}" r="3.5" fill="var(--teal)"/>`); va.forEach(p => s += `<circle cx="${p[0]}" cy="${p[1]}" r="3.5" fill="var(--coral)"/>`);
    s += `<text class="lab" x="${va[0][0] + 6}" y="${va[0][1] - 8}" style="fill:var(--coral)">validation</text><text class="lab" x="${tr[9][0] - 6}" y="${Math.min(g.H - g.p.b - 6, tr[9][1] - 8)}" text-anchor="end" style="fill:var(--teal)">train</text>`;
    return s;
  }, { xt: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], yt: [-4, -2, 0], yf: v => v === 0 ? '1' : '1e' + mn(v), xl: 'degree', yl: 'error (log)', l: 40 });
}
$('fD').oninput = $('fL').oninput = fitDraw; fitDraw(); watch($('fSvg'), fitDraw);
function ridge() { const l = +$('rL').value, w = 180 / (18 + 2 * l); $('rLO').textContent = l; $('rW').textContent = fmt(w, 3); $('rP').textContent = fmt(3 * w, 2); }
$('rL').oninput = ridge; ridge();

// ---------- K-fold ----------
let kMode = 'plain';
function kfold() {
  const N = Math.max(4, Math.min(40, +$('kN').value || 20)), S = Math.max(1, +$('kS').value || 1);
  $('kK').max = N; if (+$('kK').value > N) $('kK').value = N;
  const K = +$('kK').value; $('kKO').textContent = K;
  const sz = [...Array(K)].map((_, i) => Math.floor(N / K) + (i < N % K ? 1 : 0));
  const rows = kMode === 'time' ? K - 1 : K, lbl = K <= 12;
  let h = `<div class="grid-k" style="grid-template-columns:${lbl ? '5.5em ' : ''}repeat(${K},minmax(0,1fr))">`;
  for (let r = 0; r < rows; r++) {
    if (lbl) h += `<span style="justify-content:start;color:var(--mute);font-weight:400">Round ${r + 1}</span>`;
    for (let f = 0; f < K; f++) {
      const t = kMode === 'time' ? (f < r + 1 ? 'L' : f === r + 1 ? 'C' : '') : (f === r ? 'C' : 'L');
      h += `<span class="${t === 'C' ? 'cc' : t === 'L' ? 'cl' : 'cn'}">${lbl ? t || '·' : ''}</span>`;
    }
  }
  h += '</div>';
  $('kGrid').innerHTML = h;
  const even = N % K === 0;
  $('kOut').innerHTML = kMode === 'time'
    ? `${rows} rounds. Round r learns from folds 1…r and checks on the next one; the future never trains the past.`
    : `${K} rounds. Each learns from <b>${even ? N - N / K : `${N - sz[0]}–${N - sz[K - 1]}`}</b> and checks on <b>${even ? N / K : `${sz[K - 1]}–${sz[0]}`}</b>.${K === N ? ' This is leave-one-out.' : ''}<br>Fits: ${S} settings × ${K} folds + 1 final = <b>${S * K + 1}</b>.`;
  $('kPlain').classList.toggle('on', kMode === 'plain'); $('kTime').classList.toggle('on', kMode === 'time');
}
$('kK').oninput = $('kN').oninput = $('kS').oninput = kfold;
$('kPlain').onclick = () => { kMode = 'plain'; kfold(); };
$('kTime').onclick = () => { kMode = 'time'; kfold(); };
$('kLoo').onclick = () => { kMode = 'plain'; $('kK').max = $('kN').value; $('kK').value = $('kN').value; kfold(); };
kfold();

// ---------- extrapolation ----------
const AG = [2, 3, 4, 5, 6, 7, 8, 9, 10], HT = [86, 95, 102, 109, 115, 121, 127, 132, 138];
const am = 6, hm = HT.reduce((a, b) => a + b) / 9, sl = AG.reduce((s, a, i) => s + (a - am) * (HT[i] - hm), 0) / AG.reduce((s, a) => s + (a - am) ** 2, 0);
const lin = a => hm + sl * (a - am);
const knn3 = a => AG.map((x, i) => [Math.abs(x - a), HT[i], -x]).sort((p, q) => p[0] - q[0] || p[2] - q[2]).slice(0, 3).reduce((s, p) => s + p[1], 0) / 3;
function extra() {
  const q = +$('xA').value; $('xAO').textContent = q;
  $('xLin').textContent = fmt(lin(q), 1) + ' cm'; $('xKnn').textContent = fmt(knn3(q), 1) + ' cm';
  plot($('xSvg'), { x: [0, 18], y: [60, 220] }, g => {
    let s = `<line x1="${g.sx(2)}" y1="${g.sy(lin(2))}" x2="${g.sx(10)}" y2="${g.sy(lin(10))}" stroke="var(--teal)" stroke-width="2.5"/><line x1="${g.sx(10)}" y1="${g.sy(lin(10))}" x2="${g.sx(18)}" y2="${g.sy(lin(18))}" stroke="var(--teal)" stroke-width="2.5" stroke-dasharray="6 5"/><line x1="${g.sx(0)}" y1="${g.sy(lin(0))}" x2="${g.sx(2)}" y2="${g.sy(lin(2))}" stroke="var(--teal)" stroke-width="2.5" stroke-dasharray="6 5"/>`;
    const kp = []; for (let a = 0; a <= 18; a += 0.05) kp.push([g.sx(a), g.sy(knn3(a))]);
    s += `<path d="${path(kp)}" fill="none" stroke="var(--coral)" stroke-width="2.5"/>`;
    AG.forEach((a, i) => s += `<circle cx="${g.sx(a)}" cy="${g.sy(HT[i])}" r="5" fill="var(--ink)"/>`);
    s += `<line x1="${g.sx(q)}" x2="${g.sx(q)}" y1="${g.p.t}" y2="${g.H - g.p.b}" stroke="var(--mute)" stroke-dasharray="3 4"/>`;
    s += `<circle cx="${g.sx(q)}" cy="${g.sy(lin(q))}" r="7" fill="var(--teal)"/><circle cx="${g.sx(q)}" cy="${g.sy(knn3(q))}" r="7" fill="var(--coral)"/>`;
    s += `<text class="lab" x="${g.sx(17.8)}" y="${g.sy(lin(17.8)) + 20}" text-anchor="end" style="fill:var(--teal)">line</text><text class="lab" x="${g.sx(17.8)}" y="${g.sy(132.3) + 20}" text-anchor="end" style="fill:var(--coral)">3-NN</text>`;
    return s;
  }, { xt: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18], yt: [80, 120, 160, 200], xl: 'age', yl: 'height (cm)' });
}
$('xA').oninput = extra; extra(); watch($('xSvg'), extra);

// ---------- kNN ----------
const NP = [[6, 5, 12], [8, 4, 17], [3, 4, 10], [9, 8, 28], [1, 1, 1], [0, 4, 4]];
let star = [6, 4], nDrag = false;
function knn() {
  const k = +$('nK').value; $('nKO').textContent = k;
  const ds = NP.map(p => ({ p, d: Math.hypot(p[0] - star[0], p[1] - star[1]) })).sort((a, b) => a.d - b.d);
  const near = ds.slice(0, k), pred = near.reduce((s, x) => s + x.p[2], 0) / k;
  $('nPred').textContent = fmt(pred, 2) + ' min'; $('nStar').textContent = `(${star[0]}, ${star[1]})`;
  $('nTab').tBodies[0].innerHTML = ds.map((x, i) => `<tr style="${i < k ? 'font-weight:600;color:var(--teal)' : ''}"><td>(${x.p[0]}, ${x.p[1]})</td><td class="n">${x.p[2]}</td><td class="n">${fmt(x.d, 2)}</td></tr>`).join('');
  plot($('nSvg'), { x: [-0.5, 10.5], y: [-0.5, 10.5] }, g => {
    let s = near.map(x => `<line x1="${g.sx(star[0])}" y1="${g.sy(star[1])}" x2="${g.sx(x.p[0])}" y2="${g.sy(x.p[1])}" stroke="var(--teal)" stroke-width="2"/>`).join('');
    ds.forEach((x, i) => { const on = i < k; s += `<circle cx="${g.sx(x.p[0])}" cy="${g.sy(x.p[1])}" r="15" fill="${on ? 'var(--teal)' : 'var(--card)'}" stroke="${on ? 'var(--teal)' : 'var(--mute)'}" stroke-width="1.5"/><text x="${g.sx(x.p[0])}" y="${g.sy(x.p[1]) + 4.5}" text-anchor="middle" style="font-weight:700;fill:${on ? '#fff' : 'var(--ink)'}">${x.p[2]}</text>`; });
    const cx = g.sx(star[0]), cy = g.sy(star[1]), pts = [...Array(10)].map((_, i) => { const r = i % 2 ? 6 : 14, a = Math.PI / 5 * i - Math.PI / 2; return [cx + r * Math.cos(a), cy + r * Math.sin(a)]; });
    s += `<path d="${path(pts)}Z" fill="var(--coral)" stroke="var(--bg)" stroke-width="2"/><text class="lab" x="${cx + 16}" y="${cy - 12}" style="fill:var(--coral)">today</text>`;
    return s;
  }, { xt: [0, 2, 4, 6, 8, 10], yt: [0, 2, 4, 6, 8, 10], xl: 'traffic', yl: 'rain', l: 30 });
}
const nMove = e => { const g = $('nSvg')._g, [X, Y] = svgPt($('nSvg'), e); star = [Math.max(0, Math.min(10, Math.round(g.ix(X) * 2) / 2)), Math.max(0, Math.min(10, Math.round(g.iy(Y) * 2) / 2))]; knn(); };
$('nSvg').addEventListener('pointerdown', e => { nDrag = true; $('nSvg').setPointerCapture(e.pointerId); nMove(e); });
$('nSvg').addEventListener('pointermove', e => { if (nDrag) nMove(e); });
$('nSvg').addEventListener('pointerup', () => { nDrag = false; });
$('nK').oninput = knn; knn(); watch($('nSvg'), knn);

// ---------- k-means ----------
const MP = [[1, 1], [2, 1], [0, 4], [7, 8], [9, 8], [8, 5]];
let mC, mA, mPhase, mPass, mDone, mTrail;
const pt = p => `(${fmt(p[0], 2)}, ${fmt(p[1], 2)})`;
function mReset() { mC = [[1, 1], [2, 1]]; mA = null; mPhase = 'assign'; mPass = 0; mDone = false; mTrail = [[[1, 1]], [[2, 1]]]; $('mStatus').textContent = 'Start: centers at (1, 1) and (2, 1). Press Next move.'; $('mStep').disabled = false; mDraw(); }
function mStep() {
  if (mDone) return;
  if (mPhase === 'assign') {
    const A = MP.map(p => Math.hypot(p[0] - mC[0][0], p[1] - mC[0][1]) <= Math.hypot(p[0] - mC[1][0], p[1] - mC[1][1]) ? 0 : 1);
    if (mA && A.every((a, i) => a === mA[i])) { mDone = true; $('mStatus').textContent = `Pass ${mPass + 1} · assign: no point changed group. Stop. Final centers ${pt(mC[0])} and ${pt(mC[1])}.`; $('mStep').disabled = true; mDraw(); return; }
    mA = A; mPass++; mPhase = 'move';
    const grp = c => MP.filter((_, i) => mA[i] === c).map(p => `(${p})`).join(' ');
    $('mStatus').textContent = `Pass ${mPass} · assign each point to its nearest center. Group 1: ${grp(0)}. Group 2: ${grp(1)}.`;
  } else {
    mC = [0, 1].map(c => { const g = MP.filter((_, i) => mA[i] === c); return [g.reduce((s, p) => s + p[0], 0) / g.length, g.reduce((s, p) => s + p[1], 0) / g.length]; });
    mTrail[0].push(mC[0]); mTrail[1].push(mC[1]); mPhase = 'assign';
    $('mStatus').textContent = `Pass ${mPass} · move each center to the average of its points: ${pt(mC[0])} and ${pt(mC[1])}.`;
  }
  mDraw();
}
function mDraw() {
  const col = ['var(--teal)', 'var(--coral)'];
  plot($('mSvg'), { x: [-1, 10], y: [0, 9] }, g => {
    let s = '';
    if (mA) MP.forEach((p, i) => s += `<line x1="${g.sx(p[0])}" y1="${g.sy(p[1])}" x2="${g.sx(mC[mA[i]][0])}" y2="${g.sy(mC[mA[i]][1])}" stroke="${col[mA[i]]}" stroke-width="1.2" opacity=".5"/>`);
    mTrail.forEach((t, c) => { if (t.length > 1) s += `<path d="${path(t.map(p => [g.sx(p[0]), g.sy(p[1])]))}" fill="none" stroke="${col[c]}" stroke-width="2" stroke-dasharray="4 4"/>`; });
    MP.forEach((p, i) => s += `<circle cx="${g.sx(p[0])}" cy="${g.sy(p[1])}" r="9" fill="${mA ? col[mA[i]] : 'var(--mute)'}"/><text x="${g.sx(p[0]) + 12}" y="${g.sy(p[1]) - 10}">(${p})</text>`);
    mC.forEach((c, k) => { const x = g.sx(c[0]), y = g.sy(c[1]); s += `<path d="M${x - 10},${y - 10}L${x + 10},${y + 10}M${x + 10},${y - 10}L${x - 10},${y + 10}" stroke="var(--bg)" stroke-width="7" stroke-linecap="round"/><path d="M${x - 10},${y - 10}L${x + 10},${y + 10}M${x + 10},${y - 10}L${x - 10},${y + 10}" stroke="${col[k]}" stroke-width="4" stroke-linecap="round"/><text class="lab" x="${x + 13}" y="${y + 18}" style="fill:${col[k]}">center ${k + 1}</text>`; });
    return s;
  }, { xt: [0, 2, 4, 6, 8, 10], yt: [0, 2, 4, 6, 8], l: 30 });
}
$('mStep').onclick = mStep; $('mReset').onclick = mReset; mReset(); watch($('mSvg'), mDraw);

// ---------- KDE ----------
const KD = [5, 6, 8, 13]; let dMode = 'smooth';
const phi = z => Math.exp(-(z ** 2) / 2) / Math.sqrt(2 * Math.PI);
const dens = (x, h) => dMode === 'smooth' ? KD.reduce((s, d) => s + phi((x - d) / h) / h, 0) / KD.length : KD.filter(d => Math.abs(x - d) <= h).length / (KD.length * 2 * h);
function kde() {
  const h = +$('dH').value, x = +$('dX').value; $('dHO').textContent = h; $('dXO').textContent = x;
  const v = dens(x, h); $('dVal').textContent = fmt(v, 4);
  $('dExp').textContent = dMode === 'smooth'
    ? `Bump heights at x = ${x}: ${KD.map(d => (phi((x - d) / h) / h).toFixed(3)).join(', ')} → average ${v.toFixed(4)}.`
    : `Points within ${x} ± ${h}: ${KD.filter(d => Math.abs(x - d) <= h).length} → that ÷ (4 × ${fmt(2 * h, 2)}) = ${v.toFixed(4)}.`;
  const xs = []; for (let t = 0; t <= 18; t += 0.05) xs.push(t);
  const top = Math.max(0.2, ...xs.map(t => dens(t, h))) * 1.12;
  plot($('dSvg'), { x: [0, 18], y: [0, top] }, g => {
    let s = '';
    if (dMode === 'smooth') KD.forEach(d => s += `<path d="${path(xs.map(t => [g.sx(t), g.sy(phi((t - d) / h) / h / KD.length)]))}" fill="none" stroke="var(--mute)" stroke-width="1.2" stroke-dasharray="3 3"/>`);
    else KD.forEach(d => s += `<rect x="${g.sx(d - h)}" y="${g.sy(1 / (KD.length * 2 * h))}" width="${g.sx(2 * h) - g.sx(0)}" height="${g.sy(0) - g.sy(1 / (KD.length * 2 * h))}" fill="var(--teal)" opacity=".12"/>`);
    s += `<path d="${path(xs.map(t => [g.sx(t), g.sy(dens(t, h))]))}" fill="none" stroke="var(--teal)" stroke-width="2.8"/>`;
    KD.forEach(d => s += `<path d="M${g.sx(d)},${g.sy(0)}v-12" stroke="var(--ink)" stroke-width="3"/><text x="${g.sx(d)}" y="${g.sy(0) - 16}" text-anchor="middle" class="lab">${d}</text>`);
    s += `<line x1="${g.sx(x)}" x2="${g.sx(x)}" y1="${g.p.t}" y2="${g.sy(0)}" stroke="var(--coral)" stroke-dasharray="4 4"/><circle cx="${g.sx(x)}" cy="${g.sy(v)}" r="6" fill="var(--coral)"/>`;
    return s;
  }, { xt: [0, 3, 6, 9, 12, 15, 18], xl: 'minutes waited', l: 14 });
}
const dSet = m => { dMode = m; $('dHT').textContent = m === 'smooth' ? 'Bump width h' : 'Window half-width'; $('dH').value = m === 'smooth' ? 1 : 2; $('dSm').classList.toggle('on', m === 'smooth'); $('dWin').classList.toggle('on', m !== 'smooth'); kde(); };
$('dSm').onclick = () => dSet('smooth'); $('dWin').onclick = () => dSet('window');
$('dH').oninput = $('dX').oninput = kde; kde(); watch($('dSvg'), kde);

// ---------- curse ----------
function curse() {
  const d = +$('cD').value, box = 5 ** d, cov = Math.min(1, 2000 / box);
  $('cDO').textContent = d; $('cBox').textContent = box.toLocaleString('en-US');
  $('cCov').textContent = cov >= 1 ? '100%' : (cov * 100 < 0.1 ? (cov * 100).toFixed(4) : (cov * 100).toFixed(2)) + '%';
  $('cBar').style.width = (cov * 100) + '%'; $('cBarO').textContent = $('cCov').textContent;
}
$('cD').oninput = curse; curse();

// ---------- inductive bias ----------
const IB = [[x => 2 * x, 'var(--teal)', 'y = 2x'], [x => x * x - 2 * x + 3, 'var(--coral)', 'x² − 2x + 3'], [x => x < 2 ? 2 : 6, 'var(--ink)', '1-NN']];
function ib() {
  const q = +$('iX').value; $('iXO').textContent = q;
  ['iA', 'iB', 'iC'].forEach((id, i) => $(id).textContent = fmt(IB[i][0](q), 2));
  plot($('iSvg'), { x: [0, 10], y: [0, 90] }, g => {
    let s = '';
    IB.forEach(([f, c, n], i) => {
      const pts = []; for (let x = 0; x <= 10; x += 0.05) pts.push([g.sx(x), g.sy(f(x))]);
      s += `<path d="${path(pts)}" fill="none" stroke="${c}" stroke-width="2.5"/>`;
      const lx = i === 1 ? 9.2 : 9.9; s += `<text class="lab" x="${g.sx(lx)}" y="${g.sy(f(lx)) - 8}" text-anchor="end" style="fill:${c}">${n}</text>`;
      s += `<circle cx="${g.sx(q)}" cy="${g.sy(f(q))}" r="5.5" fill="${c}"/>`;
    });
    [[1, 2], [3, 6]].forEach(p => s += `<circle cx="${g.sx(p[0])}" cy="${g.sy(p[1])}" r="8" fill="var(--bg)" stroke="var(--ink)" stroke-width="3"/>`);
    s += `<line x1="${g.sx(q)}" x2="${g.sx(q)}" y1="${g.p.t}" y2="${g.sy(0)}" stroke="var(--mute)" stroke-dasharray="3 4"/>`;
    return s;
  }, { xt: [0, 2, 4, 6, 8, 10], yt: [0, 20, 40, 60, 80], xl: 'size', yl: 'price' });
}
$('iX').oninput = ib; ib(); watch($('iSvg'), ib);

// ---------- normal equation, draggable ----------
const LX = [0, 1, 2, 3], LY = [1, 3, 3, 5]; let lDrag = -1;
function lrFit() {
  const n = 4, Sx = 6, Sxx = 14, Sy = LY.reduce((a, b) => a + b), Sxy = LX.reduce((s, x, i) => s + x * LY[i], 0);
  const det = Sxx * n - Sx * Sx, w = (n * Sxy - Sx * Sy) / det, b = (Sxx * Sy - Sx * Sxy) / det;
  const r = LX.map((x, i) => w * x + b - LY[i]);
  $('lEq').textContent = `[${Sxx}  ${Sx}] [w]   [${fmt(Sxy, 2)}]\n[${Sx}   ${n}] [b] = [${fmt(Sy, 2)}]   →   ${Sxx}w + ${Sx}b = ${fmt(Sxy, 2)},  ${Sx}w + ${n}b = ${fmt(Sy, 2)}`;
  $('lW').textContent = fmt(w, 3); $('lB').textContent = fmt(b, 3); $('lR').textContent = fmt(r.reduce((a, c) => a + c) + 0, 6).replace('−0', '0');
  $('lC').textContent = fmt(r.reduce((s, v) => s + v * v / 2, 0) / n, 3); $('lM').textContent = fmt(r.reduce((s, v) => s + v * v, 0) / n, 3);
  plot($('lSvg'), { x: [-0.5, 3.5], y: [-1, 8] }, g => {
    let s = `<line x1="${g.sx(-0.5)}" y1="${g.sy(b - 0.5 * w)}" x2="${g.sx(3.5)}" y2="${g.sy(b + 3.5 * w)}" stroke="var(--teal)" stroke-width="2.5"/>`;
    LX.forEach((x, i) => s += `<line x1="${g.sx(x)}" x2="${g.sx(x)}" y1="${g.sy(LY[i])}" y2="${g.sy(w * x + b)}" stroke="var(--coral)" stroke-width="2.5"/>`);
    LX.forEach((x, i) => s += `<circle cx="${g.sx(x)}" cy="${g.sy(LY[i])}" r="10" fill="var(--ink)" stroke="var(--bg)" stroke-width="2" style="cursor:ns-resize"/><text x="${g.sx(x) + 14}" y="${g.sy(LY[i]) + 4}">${fmt(LY[i], 1)}</text>`);
    return s;
  }, { xt: [0, 1, 2, 3], yt: [0, 2, 4, 6, 8], l: 30 });
}
const lSvg = $('lSvg');
lSvg.addEventListener('pointerdown', e => { const g = lSvg._g, [X] = svgPt(lSvg, e); let bi = 0; LX.forEach((x, i) => { if (Math.abs(g.sx(x) - X) < Math.abs(g.sx(LX[bi]) - X)) bi = i; }); if (Math.abs(g.sx(LX[bi]) - X) < 40) { lDrag = bi; lSvg.setPointerCapture(e.pointerId); } });
lSvg.addEventListener('pointermove', e => { if (lDrag < 0) return; const [, Y] = svgPt(lSvg, e); LY[lDrag] = Math.max(-1, Math.min(8, Math.round(lSvg._g.iy(Y) * 2) / 2)); lrFit(); });
lSvg.addEventListener('pointerup', () => { lDrag = -1; });
lrFit(); watch(lSvg, lrFit);

// ---------- learned variance ----------
function vnll() {
  const m = +$('vM').value, m2 = m * m; $('vMO').textContent = m;
  const L = v => 0.5 * Math.log(v) + m2 / (2 * v), N = v => m2 / (2 * v);
  plot($('vSvg'), { x: [0.1, 100], y: [-1.5, 10] }, g => {
    const xs = []; for (let e = -1; e <= 2; e += 0.02) xs.push(10 ** e);
    let s = `<path d="${path(xs.map(v => [g.sx(v), clampY(g, g.sy(N(v)))]))}" fill="none" stroke="var(--mute)" stroke-width="2" stroke-dasharray="5 4"/>`;
    s += `<path d="${path(xs.map(v => [g.sx(v), clampY(g, g.sy(L(v)))]))}" fill="none" stroke="var(--teal)" stroke-width="2.8"/>`;
    [1, 100].forEach(v => s += `<circle cx="${g.sx(v)}" cy="${clampY(g, g.sy(L(v)))}" r="4.5" fill="var(--ink)"/><text x="${g.sx(v) + (v === 100 ? -8 : 8)}" y="${clampY(g, g.sy(L(v))) - 8}" text-anchor="${v === 100 ? 'end' : 'start'}">v=${v}: ${fmt(L(v), 3)}</text>`);
    if (m2 >= 0.1 && m2 <= 100) s += `<circle cx="${g.sx(m2)}" cy="${g.sy(L(m2))}" r="7" fill="var(--coral)"/><text class="lab" x="${g.sx(m2)}" y="${g.sy(L(m2)) + 22}" text-anchor="middle" style="fill:var(--coral)">best v = ${fmt(m2, 2)}: ${fmt(L(m2), 3)}</text>`;
    return s;
  }, { logx: true, xt: [0.1, 1, 10, 100], yt: [0, 4, 8], xl: 'variance v (log scale)', yl: 'loss', l: 30 });
}
$('vM').oninput = vnll; vnll(); watch($('vSvg'), vnll);

// ---------- softmax ----------
let sT = 0; const SN = ['cat', 'chicken', 'dog'];
function soft() {
  const sc = +$('sS').value, c = +$('sC').value;
  const raw = [0, 1, 2].map(i => +$('s' + i).value); raw.forEach((v, i) => $('s' + i + 'O').textContent = mn(v));
  $('sSO').textContent = sc; $('sCO').textContent = c;
  const z = raw.map(v => v * sc + c), mx = Math.max(...z), e = z.map(v => Math.exp(v - mx)), S = e.reduce((a, b) => a + b), p = e.map(v => v / S);
  const ne = z.map(Math.exp), nS = ne.reduce((a, b) => a + b), np = ne.map(v => v / nS);
  $('sBars').innerHTML = p.map((v, i) => `<div class="bar"><span>${SN[i]}${i === sT ? ' (true)' : ''}</span><i class="${i === sT ? 'c' : ''}" style="width:${(v * 100).toFixed(1)}%"></i><em>${v.toFixed(3)}</em></div>`).join('');
  $('sCE').textContent = fmt(-Math.log(p[sT]), 3);
  const bad = np.some(v => !isFinite(v));
  $('sNaive').textContent = bad ? 'NaN (overflow)' : 'same answer'; $('sNaive').className = bad ? 'c' : 't';
  document.querySelectorAll('#sTrue button').forEach(b => b.classList.toggle('on', +b.dataset.t === sT));
}
['s0', 's1', 's2', 'sS', 'sC'].forEach(id => $(id).oninput = soft);
document.querySelectorAll('#sTrue button').forEach(b => b.onclick = () => { sT = +b.dataset.t; soft(); });
soft();

// ---------- copy ----------
document.querySelectorAll('[data-copy]').forEach(b => b.onclick = async () => {
  try { await navigator.clipboard.writeText($(b.dataset.copy).textContent); b.textContent = 'Copied'; } catch { b.textContent = 'Select and copy'; }
  setTimeout(() => b.textContent = 'Copy', 1600);
});

// ---------- practice exam ----------
const EX = [
  ['1a', 'AI / ML / DL', 'A* = AI only; decision tree = ML; speech network = DL.'],
  ['1b', 'The four ingredients', 'Data, model, loss (objective), algorithm.'],
  ['1c', 'Parameter vs hyperparameter', 'A weight is a parameter (learned); the learning rate is a hyperparameter (chosen).'],
  ['2', 'Types of learning', 'Self-supervised, semi-supervised, reinforcement, supervised regression.'],
  ['3', 'One step (w = 7, x = 4, truth = 12)', 'Gradient 128. lr .02 → w 4.44, loss 256 → 33.2. lr .1 → w −5.8, loss 1239.'],
  ['4', 'Fixes', 'CNN, attention, residual connections, momentum/Adam.'],
  ['5', 'Polynomial degrees', 'Pick degree 3. For degree 15, only more training data helps.'],
  ['6', 'Test misuse', 'Split three ways; touch the test set once.'],
  ['7', 'Ridge', 'w = 6 (pred 18); w = 1 (pred 3); huge λ underfits.'],
  ['8', '6-fold', '100 per fit; 19 fits; leave-one-out 361; shuffle first; repeat with reshuffles.'],
  ['9', 'Fruit kNN', 'k = 1 ripe, 3 unripe, 5 ripe; k = 6 ties; k = 1 "wins" on stored data meaninglessly.'],
  ['10', 'Rent code', 'See kNN with 4-fold in the code section.'],
  ['11', 'Parametric', 'Polynomial and network yes; kNN and KDE no. The line keeps rising; 3-NN stays flat.'],
  ['12', 'Dimensions', '390,625 boxes; at most about 0.5% filled.'],
  ['13', 'k-means', 'Centers (1, 2) and (8, 7).'],
  ['14', 'Density', '.1875, 0, .0625; KDE at 7 = .134.'],
  ['15', 'No free lunch', 'Bias is required; no learner is best everywhere.'],
  ['16', 'Normal equation', 'w = b = 1.2; course loss .1, nn.MSELoss .2.'],
  ['17', 'One update', 'Gradients −5, −3; w = 3, b = 0.6; loss 5 → 2.08; 80 updates.'],
  ['18', 'SGD code', 'See minibatch SGD in the code section.'],
  ['19', 'L = 2w²', '3 → −4.2 → 5.88 (multiplier −1.4, so lr = 0.6); stable only for 0 < lr < 0.5.'],
  ['20', 'Gaussian, median', 'Maximum likelihood; no; 30 and 12; 4.5, 1.6, 2.35; v → ∞ without the log term.'],
  ['21', 'Softmax', 'NaN; (.1, .3, .6); loss 2.303.'],
  ['22', 'CE vs accuracy', 'A wins accuracy, B wins cross-entropy; scaling logits keeps accuracy.'],
  ['23', 'One-hot, ring', 'Numbers imply a false order; a ring needs a nonlinearity; 1,204; logistic regression.'],
  ['24', 'Code bugs', 'See the bug table in the code section.']
];
$('exList').innerHTML = EX.map(([q, t, a]) => `<details><summary><span class="qn">Q${q}</span>${t}</summary><p>${a}</p></details>`).join('');
let exOpen = false;
$('exAll').onclick = () => { exOpen = !exOpen; document.querySelectorAll('#exList details').forEach(d => d.open = exOpen); $('exAll').textContent = exOpen ? 'Close all answers' : 'Open all answers'; };

// ---------- how things differ ----------
const DF = [
  ['Input vs parameter vs hyperparameter', 'measured / learned / chosen', 'Who sets it: the world, training, or me?'],
  ['Model vs algorithm', 'the guessing recipe / how its dials get set', 'Does swapping it change the form of the guess? Then it is the model.'],
  ['Linear regression vs gradient descent', 'a model / one algorithm for it (normal equation is another)', 'Same model, two algorithms.'],
  ['Type of learning vs algorithm', 'where the answer comes from / how weights move', 'Gradient descent appears in every type.'],
  ['b vs inductive bias', 'one number in wx + b / every built-in preference', 'Can you write it as one number? Then it is b.'],
  ['k (kNN) vs K (k-means) vs K (K-fold)', 'neighbours / clusters / folds', 'What is being counted?'],
  ['kNN vs k-means', 'supervised prediction / unsupervised grouping', 'Are there right answers?'],
  ['kNN vs KDE', 'predicts an answer for an input / describes how data is spread', 'Is there a y?'],
  ['Validation vs test', 'chooses settings, many times / honest score, once', 'Did it influence any choice? Then it is validation.'],
  ['Squared vs absolute error', 'mean, outliers dominate / median, outliers ignored', 'What does one huge miss do?'],
  ['Accuracy vs cross-entropy', 'right or wrong / how confident and right', 'Does confidence change the score?'],
  ['Normal equation vs gradient descent', 'one exact step / many steps with a learning rate', 'Does it need a learning rate?'],
  ['Parametric vs nonparametric', 'fixed count of numbers / stores the data', 'More data → more numbers to keep?'],
  ['Underfit vs overfit', 'both errors high / train low, validation high', 'Compare the two errors.'],
  ['K-fold vs training algorithm', 'evaluation procedure / weight-setting procedure', 'Does it change the weights?'],
  ['Backprop vs SGD', 'computes gradients / uses them to move weights', 'Which one moves the weights? SGD.'],
  ['Course loss vs nn.MSELoss', 'has ½ / no ½', 'PyTorch prints 2× the course number.']
];
$('dfBody').innerHTML = DF.map(r => `<tr><td><b>${r[0]}</b></td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join('');
const DI = [
  ['Polynomial degree', 'low: straight line through a curve (underfit)', 'high: wiggles through noise (overfit)'],
  ['Ridge λ', 'low: no penalty (overfit)', 'high: weights forced to 0 (underfit)'],
  ['kNN k', 'k = 1: jumpy (overfit)', 'k = n: predicts the overall average (underfit)'],
  ['KDE h', 'small: spikes (overfit)', 'big: one blob (underfit)'],
  ['Learning rate: a speed dial, not a fit dial', 'small: slow', 'big: overshoots, diverges']
];
$('dials').innerHTML = DI.map(d => `<div class="dial"><b>${d[0]}</b><div class="track"><span class="u">${d[1]}</span><span class="s">about right</span><span class="o">${d[2]}</span></div></div>`).join('');
}
