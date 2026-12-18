// Closed API bars only. Viewport and drawings survive quote refreshes.
const instances = new WeakMap();
const colors = { up: '#54cfac', down: '#f08b99', grid: '#26354a', text: '#a9b8ca' };
const format = v => Number.isFinite(v) ? v.toLocaleString(undefined, { maximumFractionDigits: Math.abs(v) < 1 ? 6 : 2 }) : '—';
const date = t => new Date(t * 1000).toISOString().slice(0, 16).replace('T', ' ');
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export function candleChart(canvas, bars = [], proba = [], onHover, key = '', evidence = null) {
  let c = instances.get(canvas);
  if (!c) { c = createChart(canvas); instances.set(canvas, c); }
  c.update(bars, proba, onHover, key, evidence);
  return c.draw;
}
function createChart(canvas) {
  let bars = [], probabilities = new Map(), averages = {}, callback, key, start = 0, count = 120;
  let evidence = null;
  let hover = null, ruler = false, points = [], draft = null, drag = null, pinch = null, geometry;
  const pointers = new Map(), enabled = { ema20: true, ema50: true, volume: true, evidence: true };
  const root = canvas.closest('.chart-card'), status = root?.querySelector('#chartStatus');
  const announce = text => { if (status) status.textContent = text; };
  const constrain = () => { count = clamp(count, Math.min(12, bars.length), Math.max(1, bars.length)); start = clamp(start, 0, Math.max(0, bars.length - count)); };
  const reset = () => { count = Math.min(120, bars.length); start = Math.max(0, bars.length - count); hover = null; constrain(); draw(); };
  const position = e => { const r = canvas.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
  const dataPoint = p => ({ t: bars[clamp(Math.floor(start + p.x / geometry.width * count), 0, bars.length - 1)]?.t,
    value: geometry.hi - (p.y - 12) / (geometry.priceBottom - 12) * (geometry.hi - geometry.lo) });
  function draw() {
    const rect = canvas.getBoundingClientRect(), w = rect.width, h = rect.height;
    if (!w || !h) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = '11px ui-monospace, monospace'; ctx.fillStyle = colors.text;
    if (!bars.length) { canvas.dataset.annotationCount = '0'; ctx.fillText('No valid closed OHLC bars available.', 12, 30); announce('No chart data'); return; }
    constrain();
    const width = Math.max(60, w - 78), priceBottom = h * (enabled.volume ? .65 : .79), volumeBottom = h * .81, probabilityTop = h * .84, bottom = h - 30;
    const first = Math.floor(start), end = Math.min(bars.length, Math.ceil(start + count));
    const visible = bars.slice(first, end);
    let lo = Math.min(...visible.map(b => b.l)), hi = Math.max(...visible.map(b => b.h));
    const margin = (hi - lo || Math.abs(hi) * .02 || 1) * .07; lo -= margin; hi += margin;
    geometry = { width, priceBottom, lo, hi };
    const x = i => (i - start + .5) / count * width, y = v => 12 + (hi - v) / (hi - lo) * (priceBottom - 12);
    ctx.lineWidth = 1; ctx.strokeStyle = colors.grid;
    for (let k = 0; k <= 4; k++) {
      const v = lo + (hi - lo) * k / 4, yy = y(v);
      ctx.beginPath(); ctx.moveTo(0, yy); ctx.lineTo(width, yy); ctx.stroke(); ctx.fillText(format(v), width + 7, yy + 4);
    }
    const step = Math.max(1, Math.ceil(count / Math.max(2, Math.floor(width / 115))));
    for (let i = Math.ceil(start / step) * step; i < end; i += step) {
      const label = date(bars[i].t).slice(bars[end - 1].t - bars[first].t < 172800 ? 5 : 0, bars[end - 1].t - bars[first].t < 172800 ? 16 : 10);
      ctx.fillText(label, clamp(x(i) - 30, 0, width - 95), h - 8);
    }
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, width, bottom); ctx.clip();
    const bw = Math.max(1, width / count * .65), maxVolume = Math.max(1, ...visible.map(b => Number.isFinite(b.v) ? b.v : 0));
    visible.forEach((b, n) => {
      const xx = x(first + n); ctx.fillStyle = ctx.strokeStyle = b.c >= b.o ? colors.up : colors.down;
      ctx.beginPath(); ctx.moveTo(xx, y(b.h)); ctx.lineTo(xx, y(b.l)); ctx.stroke();
      ctx.fillRect(xx - bw / 2, y(Math.max(b.o, b.c)), bw, Math.max(1, Math.abs(y(b.o) - y(b.c))));
      if (enabled.volume && Number.isFinite(b.v)) { ctx.globalAlpha = .45; const height = b.v / maxVolume * (volumeBottom - priceBottom - 24); ctx.fillRect(xx - bw / 2, volumeBottom - height, bw, height); ctx.globalAlpha = 1; }
      const p = probabilities.get(b.t);
      if (Number.isFinite(p)) { const mid = (bottom + probabilityTop) / 2, height = (clamp(p, 0, 1) - .5) * (bottom - probabilityTop); ctx.globalAlpha = .65; ctx.fillStyle = p >= .5 ? colors.up : colors.down; ctx.fillRect(xx - bw / 2, mid - Math.max(0, height), bw, Math.abs(height)); ctx.globalAlpha = 1; }
    });
    [20, 50].forEach(n => {
      if (!enabled[`ema${n}`]) return;
      ctx.strokeStyle = n === 20 ? '#91aaff' : '#e9bd78'; ctx.lineWidth = 1.5; ctx.beginPath();
      visible.forEach((b, j) => j ? ctx.lineTo(x(first + j), y(averages[n][first + j])) : ctx.moveTo(x(first), y(averages[n][first]))); ctx.stroke();
    });
    ctx.fillStyle = colors.text;
    if (enabled.volume) ctx.fillText(visible.some(b => Number.isFinite(b.v)) ? 'Volume' : 'Volume unavailable', 6, priceBottom + 17);
    ctx.fillText('Model P(up) · OOS', 6, probabilityTop - 3);
    let annotationCount = 0;
    const eventIndex = evidence ? bars.findIndex(b => b.t === evidence.candle_time) : -1;
    // Current research context is shown only with its observed candle in view.
    if (enabled.evidence && eventIndex >= first && eventIndex < end) {
      const levels = [['Prior high', evidence.levels?.prior_high, '#91aaff'],
        ['Prior low', evidence.levels?.prior_low, '#91aaff'],
        ['Invalidation', evidence.invalidation, '#f0cc85']];
      const referenceIndex = bars.findIndex(b => b.t >= evidence.reference_start);
      for (const [label, value, color] of levels) {
        if (!Number.isFinite(value) || value < lo || value > hi) continue;
        const yy = y(value), left = x(Math.max(first, referenceIndex));
        ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1;
        ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(left, yy); ctx.lineTo(width, yy); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillText(`${label} ${format(value)}`, Math.max(6, width - 185), clamp(yy - 5, 22, priceBottom - 4)); annotationCount++;
      }
      if (evidence.direction && Number.isFinite(evidence.invalidation)) {
        const xx = x(eventIndex), yy = y(bars[eventIndex].c);
        ctx.fillStyle = '#f0cc85'; ctx.beginPath(); ctx.arc(xx, yy, 5, 0, Math.PI * 2); ctx.fill();
        ctx.fillText(`${evidence.status} · sweep hypothesis`, clamp(xx - 180, 6, width - 200), clamp(yy - 18, 40, priceBottom - 20)); annotationCount++;
      }
    }
    canvas.dataset.annotationCount = String(annotationCount);
    const linePoints = points.length === 1 && draft ? [...points, draft] : points;
    if (linePoints.length) {
      const coords = linePoints.map(p => ({ x: x(bars.findIndex(b => b.t === p.t)), y: y(p.value) }));
      ctx.strokeStyle = '#f0cc85'; ctx.fillStyle = '#f0cc85'; ctx.lineWidth = 2; ctx.beginPath();
      coords.forEach((p, i) => { i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y); }); ctx.stroke();
      coords.forEach(p => { ctx.beginPath(); ctx.arc(p.x, p.y, 4, 0, Math.PI * 2); ctx.fill(); });
      if (linePoints.length === 2) { const delta = linePoints[1].value - linePoints[0].value; ctx.fillText(`${format(delta)} (${format(delta / linePoints[0].value * 100)}%)`, clamp(coords[0].x, 8, width - 155), clamp(coords[0].y - 12, 25, priceBottom)); }
    }
    ctx.restore();
    if (hover) {
      const i = clamp(Math.floor(start + hover.x / width * count), first, end - 1), b = bars[i], xx = x(i), yy = clamp(hover.y, 12, priceBottom);
      ctx.strokeStyle = '#b7c6dd'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(xx, 0); ctx.lineTo(xx, bottom); ctx.moveTo(0, yy); ctx.lineTo(width, yy); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = '#24374e'; ctx.fillRect(width, yy - 10, 78, 20); ctx.fillStyle = '#fff'; ctx.fillText(format(hi - (yy - 12) / (priceBottom - 12) * (hi - lo)), width + 5, yy + 4);
      callback?.(b, probabilities.get(b.t));
    } else callback?.(null);
    canvas.dataset.visibleStart = String(first); canvas.dataset.visibleCount = String(Math.round(count));
    announce(`${visible.length} bars · ${date(visible[0].t)} to ${date(visible.at(-1).t)} UTC${ruler ? ' · Ruler: select two price points' : ''}`);
  }
  function zoom(factor, fraction = .5) { if (!bars.length) return; const anchor = start + count * fraction; count *= factor; constrain(); start = anchor - count * fraction; constrain(); draw(); }
  const pan = fraction => { start += count * fraction; constrain(); draw(); };
  canvas.addEventListener('wheel', e => { if (!geometry || !bars.length) return; e.preventDefault(); zoom(Math.exp(clamp(e.deltaY, -100, 100) * .004), clamp(position(e).x / geometry.width, 0, 1)); }, { passive: false });
  canvas.addEventListener('pointerdown', e => {
    if (!geometry || !bars.length || e.button > 0) return;
    const p = position(e); if (p.x > geometry.width) return;
    canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, p); canvas.focus({ preventScroll: true });
    if (pointers.size === 2) { const ps = [...pointers.values()]; pinch = Math.hypot(ps[0].x - ps[1].x, ps[0].y - ps[1].y); drag = null; return; }
    if (ruler && e.pointerType !== 'touch') { if (points.length === 2) points = []; points.push(dataPoint(p)); draft = null; draw(); return; }
    drag = { x: p.x, start, moved: false };
  });
  canvas.addEventListener('pointermove', e => {
    if (!geometry || !bars.length) return;
    const p = position(e); hover = p;
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, p);
    if (pointers.size === 2) { const ps = [...pointers.values()], distance = Math.hypot(ps[0].x - ps[1].x, ps[0].y - ps[1].y); if (pinch > 0 && distance > 0) zoom(pinch / distance, clamp((ps[0].x + ps[1].x) / 2 / geometry.width, 0, 1)); pinch = distance; return; }
    if (drag && pointers.has(e.pointerId)) { drag.moved ||= Math.abs(p.x - drag.x) > 5; if (!ruler) { start = drag.start - (p.x - drag.x) / geometry.width * count; constrain(); } }
    if (ruler && points.length === 1) draft = dataPoint(p);
    draw();
  });
  function release(e) {
    if (e.type === 'pointerup' && ruler && e.pointerType === 'touch' && drag && !drag.moved && pointers.size === 1) { if (points.length === 2) points = []; points.push(dataPoint(position(e))); draft = null; }
    pointers.delete(e.pointerId); drag = null; pinch = null; draw();
  }
  canvas.addEventListener('pointerup', release); canvas.addEventListener('pointercancel', release);
  canvas.addEventListener('pointerleave', () => { if (!pointers.size) { hover = null; draft = null; draw(); } });
  canvas.addEventListener('keydown', e => {
    if (!geometry || !bars.length) return;
    if (!['+', '=', '-', 'ArrowLeft', 'ArrowRight', 'Home', 'Escape'].includes(e.key)) return;
    e.preventDefault(); if (e.key === '+' || e.key === '=') zoom(.8); else if (e.key === '-') zoom(1.25); else if (e.key === 'Home') reset(); else if (e.key === 'Escape') { points = []; draft = null; draw(); } else { pan(e.key === 'ArrowLeft' ? -.15 : .15); hover = { x: geometry.width / 2, y: geometry.priceBottom / 2 }; draw(); }
  });
  root?.querySelectorAll('[data-chart-action]').forEach(button => button.addEventListener('click', () => {
    const action = button.dataset.chartAction;
    if (action === 'in') zoom(.8); else if (action === 'out') zoom(1.25); else if (action === 'left') pan(-.25); else if (action === 'right') pan(.25); else if (action === 'reset') reset();
    else if (action === 'ruler') { ruler = !ruler; button.setAttribute('aria-pressed', String(ruler)); canvas.classList.toggle('drawing', ruler); draw(); }
    else if (action === 'clear') { points = []; draft = null; draw(); }
    else if (action in enabled) { enabled[action] = !enabled[action]; button.setAttribute('aria-pressed', String(enabled[action])); draw(); }
  }));
  new ResizeObserver(() => draw()).observe(canvas);
  return { draw, update(input, proba, cb, nextKey, nextEvidence) {
    callback = cb; evidence = nextEvidence || null;
    const changed = input !== bars;
    // Reject invalid observations instead of synthesizing OHLC or volume.
    const clean = input.filter(b => ['t', 'o', 'h', 'l', 'c'].every(k => Number.isFinite(b[k])) && b.h >= Math.max(b.o, b.c) && b.l <= Math.min(b.o, b.c));
    const atEnd = start + count >= bars.length - 1, previousLength = bars.length;
    bars = clean; probabilities = new Map((proba || []).map(p => [p.t, p.p]));
    if (changed) [20, 50].forEach(n => { let last = bars[0]?.c; averages[n] = bars.map(b => (last += (b.c - last) * 2 / (n + 1))); });
    if (key !== nextKey) { key = nextKey; points = []; draft = null; reset(); }
    else { if (atEnd && bars.length !== previousLength) start = Math.max(0, bars.length - count); draw(); }
  } };
}
