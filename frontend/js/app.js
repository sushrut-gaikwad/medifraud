// Shared helpers for every page.
const PAGES = [['index.html', 'Overview'], ['queue.html', 'Risk queue'], ['network.html', 'Fraud network'], ['feedback.html', 'Decisions']];
const COLORS = { High: '#c62828', Medium: '#b26a00', Low: '#2e7d32', blue: '#257de0', red: '#ec4647', grey: '#94a3b8', ink: '#334155' };
const TIER_BG = { High: '#fde8e8', Medium: '#fff3dc', Low: '#e6f4ea' };
const LAYER = { Rules: ['#e8f0fe', '#1a56b0'], ML: ['#efeafd', '#5036b8'], Graph: ['#dff5ef', '#00695c'] };
const $ = id => document.getElementById(id);
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (v, d = 0) => v == null ? '–' : Number(v).toLocaleString('en-US', { maximumFractionDigits: d });
const money = v => v == null ? '–' : v >= 1e6 ? '$' + num(v / 1e6, 1) + 'M' : '$' + num(v);
const pct = (v, d = 0) => v == null ? '–' : num(100 * v, d) + '%';
const badge = (text, bg, fg) => `<span class="badge" style="background:${bg};color:${fg}">${esc(text)}</span>`;
const tierBadge = t => badge(t, TIER_BG[t], COLORS[t]);
const layerBadge = l => badge(l, ...LAYER[l]);
const BADGES = { rule: ['Rule violation', '#fde8e8', '#b3261e'], ring: ['Ring', '#dff5ef', '#00695c'], unusual: ['Unusual billing', '#efeafd', '#5036b8'] };
const badgeList = list => list.map(b => badge(...BADGES[b])).join(' ') || '–';
// Never show a rounded 100: the score is a ranking, not certainty.
const riskText = v => v > 99.9 ? '>99.9' : num(v, 1);
const providerUrl = id => 'provider.html?id=' + encodeURIComponent(id);
const riskBar = (risk, tier) => `<div style="display:flex;align-items:center;gap:8px;min-width:130px">
  <div style="flex:1;height:8px;border-radius:4px;background:#eef2f7"><div style="width:${risk}%;height:8px;border-radius:4px;background:${COLORS[tier]}"></div></div>
  <b style="width:44px">${riskText(risk)}</b></div>`;

async function getJSON(path) {
  const r = await fetch(path, { cache: 'no-cache' });
  if (!r.ok) throw Object.assign(new Error(`${path} → ${r.status}`), { status: r.status });
  return r.json();
}
function toast(text) {
  document.querySelector('.toast')?.remove();
  const t = document.createElement('div');
  t.className = 'toast';
  t.setAttribute('role', 'status');
  t.textContent = text;
  document.body.append(t);
  setTimeout(() => t.remove(), 3500);
}
function showError(e) {
  console.error(e);
  $('main').insertAdjacentHTML('afterbegin', `<div class="card" role="alert" style="border-color:#f5b5b5;margin-bottom:20px">
    <b>Could not load this page.</b> <span class="muted">${esc(e.message)}. Start the site with: uvicorn app:app</span></div>`);
}

(function nav() {
  const here = location.pathname.split('/').pop() || 'index.html';
  const active = here === 'provider.html' ? 'queue.html' : here;
  const links = PAGES.map(([u, n]) => `<a href="${u}" class="text-sm ${u === active ? 'font-semibold text-blue-700' : 'text-slate-600 hover:text-slate-900'}" ${u === active ? 'aria-current="page"' : ''}>${n}</a>`).join('');
  document.body.insertAdjacentHTML('afterbegin', `<nav class="bg-white border-b border-slate-200 sticky top-0 z-40">
    <div class="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center gap-x-6 gap-y-2"><a href="index.html" class="font-bold">🛡️ MediFraud</a>${links}</div></nav><div id="banner"></div>`);
  getJSON('data/summary.json').then(s => {
    if (s.sample) $('banner').innerHTML = '<div style="background:#fff3dc;color:#7a4a00" class="text-sm text-center py-1 px-4">Test data: a 10% sample. These numbers are not final results.</div>';
  }).catch(() => {});
})();

// Chart.js defaults, plus a small plugin that prints the value next to each bar.
if (window.Chart) {
  Chart.defaults.font.family = 'system-ui, "Segoe UI", sans-serif';
  Chart.defaults.color = '#64748b';
  Chart.defaults.animation = false;
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.plugins.legend.display = false;
}
const barLabels = format => ({ id: 'barLabels', afterDatasetsDraw(c) {
  const ctx = c.ctx;
  ctx.save();
  ctx.fillStyle = COLORS.ink; ctx.font = '600 12px system-ui'; ctx.textBaseline = 'middle';
  c.getDatasetMeta(0).data.forEach((b, i) => {
    const v = c.data.datasets[0].data[i];
    if (v == null) return;
    ctx.textAlign = v < 0 ? 'right' : 'left';
    ctx.fillText(format(v, i), b.x + (v < 0 ? -6 : 6), b.y);
  });
  ctx.restore();
} });
function hbar(id, labels, data, colors, { format, tooltip, x = {}, plugins = [] }) {
  return new Chart($(id), {
    type: 'bar',
    data: { labels, datasets: [{ data, backgroundColor: colors, borderRadius: 4, maxBarThickness: 22 }] },
    options: {
      indexAxis: 'y', layout: { padding: { right: 52, left: 4 } },
      scales: { x: { grid: { color: '#eef2f7' }, border: { display: false }, ...x },
                y: { grid: { display: false }, ticks: { color: COLORS.ink, autoSkip: false } } },
      plugins: { tooltip: { displayColors: false, callbacks: { label: c => tooltip(c.dataIndex) } } } },
    plugins: [barLabels(format), ...plugins] });
}
