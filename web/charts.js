// Small dependency-free canvas charts.
const C = { up: '#34C79A', down: '#E5677A', accent: '#6E8BFF', amber: '#D9A75B', grid: 'rgba(255,255,255,0.06)', text: '#7E88A8' };

function setup(canvas) {
  const r = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio, 2);
  canvas.width = r.width * dpr; canvas.height = r.height * dpr;
  const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = '11px "JetBrains Mono", ui-monospace, monospace';
  return { ctx, w: r.width, h: r.height };
}
const fmt = v => Math.abs(v) >= 1000 ? v.toLocaleString(undefined, { maximumFractionDigits: 0 })
  : Math.abs(v) >= 1 ? v.toFixed(2) : v.toPrecision(4);
const ema = (xs, n) => { const k = 2 / (n + 1); let e = xs[0]; return xs.map(x => (e = x * k + e * (1 - k))); };

// Stateful interaction is isolated from the smaller diagnostic charts.
export { candleChart } from './chart-tools.js?v=1';

export function equityChart(canvas, eq) {
  const { ctx, w, h } = setup(canvas);
  if (!eq.length) return;
  const vals = eq.flatMap(e => [e.s, e.b]).map(Math.log);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const y = v => 10 + (1 - (Math.log(v) - lo) / (hi - lo || 1)) * (h - 30), x = i => i / (eq.length - 1) * (w - 50);
  ctx.strokeStyle = C.grid; ctx.fillStyle = C.text;
  [0.5, 1, 2, 4, 8, 16, 32].forEach(v => {
    if (Math.log(v) < lo || Math.log(v) > hi) return;
    ctx.beginPath(); ctx.moveTo(0, y(v)); ctx.lineTo(w - 50, y(v)); ctx.stroke(); ctx.fillText(`${v}x`, w - 44, y(v) + 4);
  });
  const line = (key, col, fill) => {
    ctx.beginPath(); eq.forEach((e, i) => i ? ctx.lineTo(x(i), y(e[key])) : ctx.moveTo(x(i), y(e[key])));
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke();
    if (fill) {
      ctx.lineTo(x(eq.length - 1), h - 20); ctx.lineTo(0, h - 20); ctx.closePath();
      const g = ctx.createLinearGradient(0, 0, 0, h); g.addColorStop(0, 'rgba(108,140,255,0.35)'); g.addColorStop(1, 'rgba(108,140,255,0)');
      ctx.fillStyle = g; ctx.fill();
    }
  };
  line('b', 'rgba(139,149,201,0.7)'); line('s', C.accent, true);
  const yr = t => new Date(t * 1000).getFullYear();
  ctx.fillStyle = C.text; ctx.fillText(yr(eq[0].t), 0, h - 4); ctx.fillText(yr(eq[eq.length - 1].t), w - 90, h - 4);
}

export function calibrationChart(canvas, cal) {
  const { ctx, w, h } = setup(canvas);
  const p = 24, x = v => p + v * (w - 2 * p), y = v => h - p - v * (h - 2 * p);
  ctx.strokeStyle = C.grid; ctx.strokeRect(p, p, w - 2 * p, h - 2 * p);
  ctx.setLineDash([4, 4]); ctx.strokeStyle = 'rgba(139,149,201,0.5)';
  ctx.beginPath(); ctx.moveTo(x(0), y(0)); ctx.lineTo(x(1), y(1)); ctx.stroke(); ctx.setLineDash([]);
  const maxN = Math.max(...cal.map(c => c.n), 1);
  cal.forEach(c => {
    ctx.fillStyle = C.accent; ctx.globalAlpha = 0.85;
    ctx.beginPath(); ctx.arc(x(c.p_mean), y(c.up_rate), 3 + 7 * Math.sqrt(c.n / maxN), 0, 7); ctx.fill();
  });
  ctx.globalAlpha = 1; ctx.fillStyle = C.text;
  ctx.fillText('predicted →', w - p - 70, h - 6); ctx.save(); ctx.translate(10, p + 60); ctx.rotate(-Math.PI / 2); ctx.fillText('realised ↑', 0, 0); ctx.restore();
}
