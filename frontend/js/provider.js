function gauge(risk, tier) {
  const a = Math.PI * (1 - risk / 100), x = 100 + 80 * Math.cos(a), y = 100 - 80 * Math.sin(a);
  const arc = (to, colour) => `<path d="M20 100 A80 80 0 0 1 ${to}" fill="none" stroke="${colour}" stroke-width="16" stroke-linecap="round"/>`;
  return `<svg viewBox="0 0 200 120" class="w-48 mx-auto" role="img" aria-label="Risk ${risk} out of 100">
    ${arc('180 100', '#eef2f7')}${risk > 0 ? arc(`${x} ${y}`, COLORS[tier]) : ''}
    <text x="100" y="92" text-anchor="middle" font-size="36" font-weight="700" fill="#0f172a">${riskText(risk)}</text>
    <text x="100" y="112" text-anchor="middle" font-size="12" fill="#64748b">risk out of 100</text></svg>`;
}

const header = (p, extra) => `<a href="queue.html" class="text-sm text-blue-700">← Risk queue</a>
  <div class="card mt-3 grid md:grid-cols-[220px_1fr_auto] gap-6 items-center">${gauge(p.risk, p.tier)}
  <div><h1 class="text-2xl font-bold">${esc(p.id)}</h1><p class="mt-2">${tierBadge(p.tier)} <b class="mx-2">${esc(p.status)}</b> ${p.badges.map(b => badge(...BADGES[b])).join(' ')}</p>${extra}</div>
  <div class="flex md:flex-col gap-2"><button class="btn danger" data-d="confirm_fraud">Confirm fraud</button><button class="btn" data-d="clear">Clear</button></div></div>`;

function wire(p) {
  document.querySelectorAll('[data-d]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    try {
      const r = await fetch('/api/feedback', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider: p.id, decision: b.dataset.d, risk: p.risk }) });
      if (!r.ok) throw new Error(r.status);
      toast(`${p.id}: ${b.dataset.d === 'clear' ? 'cleared' : 'fraud confirmed'}. Decision saved.`);
    } catch { toast('Could not save. Is the server running?'); }
    b.disabled = false;
  });
}

const reasons = (name, layer, items) => `<div><p class="mb-2">${layerBadge(layer)}</p>${items.length
  ? `<ul class="space-y-1 text-sm">${items.map(r => `<li>${/^R\d/.test(r.code) ? `<b>${r.code}</b> ` : ''}${esc(r.text)}</li>`).join('')}</ul>`
  : `<p class="muted">Nothing found by ${name}.</p>`}</div>`;

const ruleHit = h => `<div class="mt-4"><p><b>${h.rule_id}</b> ${esc(h.name)} <span class="muted">${esc(h.severity)} severity · ${num(h.count)} claim${h.count === 1 ? '' : 's'}${h.count > h.claims.length ? `, showing ${h.claims.length}` : ''}</span></p>
  <div class="scroll"><table class="grid-table"><tr><th>Claim</th><th>Type</th><th>Patient</th><th>Start</th><th>Amount</th><th>Why</th></tr>
  ${h.claims.map(c => `<tr><td>${esc(c.ClaimID)}</td><td>${esc(c.claim_type)}</td><td>${esc(c.BeneID)}</td><td class="whitespace-nowrap">${esc(c.start)}</td><td>${money(c.amount)}</td><td>${esc(c.detail)}</td></tr>`).join('')}</table></div></div>`;

function page(p) {
  document.title = `${p.id} · MediFraud`;
  const g = p.graph;
  $('content').innerHTML = header(p, `<p class="muted mt-2">State code ${esc(p.state)} · ${num(p.n_claims)} claims · ${money(p.total_reimb)} reimbursed · Schemes: ${p.schemes.join(', ') || 'none'}</p>
    <p class="muted mt-1">Risk is the calibrated XGBoost probability × 100. Badges add no points. Billing is more unusual than ${num(100 * p.anomaly_pct)}% of providers.</p>`) + `
  <div class="card mt-6"><h2 class="mb-4">Why this score</h2><div class="grid md:grid-cols-3 gap-6">
    ${reasons('the rules', 'Rules', p.reasons.rules)}${reasons('the model', 'ML', p.reasons.ml)}${reasons('the graph', 'Graph', p.reasons.graph)}</div></div>
  <div class="grid lg:grid-cols-2 gap-6 mt-6">
    <div class="card min-w-0"><h2>What moved the model</h2><p class="muted mb-2">Red pushes the XGBoost score up, blue pushes it down.</p>
      <div class="chart" style="height:320px"><canvas id="shap" role="img" aria-label="SHAP values for the strongest features"></canvas></div></div>
    <div class="card min-w-0"><h2>Compared with state peers</h2><p class="muted mb-2">1× is a typical provider in the same state.</p>
      <div class="chart" style="height:320px"><canvas id="peers" role="img" aria-label="Ratio to peer median by feature"></canvas></div></div>
  </div>
  <div class="card mt-6"><h2>Rule hits</h2>${p.rule_hits.map(ruleHit).join('') || '<p class="muted mt-2">No rule hits.</p>'}</div>
  <div class="grid lg:grid-cols-2 gap-6 mt-6">
    <div class="card min-w-0"><h2>Closest connections</h2><p class="muted">Group ${g.community} (${num(g.community_size)} providers) · ${num(g.degree)} connections · ${pct(g.shared_patient_ratio)} of patients also seen elsewhere</p><div id="mini" style="height:340px"></div></div>
    <div class="card min-w-0"><h2 class="mb-2">Connected providers</h2><div class="scroll" style="max-height:370px;overflow-y:auto"><table class="grid-table"><tr><th>Provider</th><th>Shared patients</th><th>Shared physicians</th><th>Risk</th></tr>
      ${p.neighbours.map(n => `<tr><td><a class="text-blue-700" href="${providerUrl(n.id)}">${esc(n.id)}</a></td><td>${num(n.shared_patients)}</td><td>${num(n.shared_physicians)}</td><td>${riskBar(n.risk, n.tier)}</td></tr>`).join('') || '<tr><td colspan="4">No connections.</td></tr>'}</table></div></div>
  </div>`;

  const short = s => s.length > 34 ? s.slice(0, 33) + '…' : s;
  // Room for the number beside the longest bar on each side.
  const room = v => { const lo = Math.min(0, ...v), hi = Math.max(0, ...v), pad = 0.22 * (hi - lo || 1); return { min: lo < 0 ? lo - pad : 0, max: hi > 0 ? hi + pad / 2 : pad }; };
  hbar('shap', p.shap.map(s => short(s.label)), p.shap.map(s => s.shap), p.shap.map(s => s.shap > 0 ? COLORS.red : COLORS.blue), {
    format: v => (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2), tooltip: i => p.shap[i].text, x: { ...room(p.shap.map(s => s.shap)), ticks: { callback: v => num(v, 1) } } });

  // Ratios are drawn on a doubling scale, so half and double look equally far from 1x.
  const peers = p.peers.filter(x => x.value > 0 && x.peer_median > 0);
  const times = v => num(2 ** v, 2 ** v < 10 ? 1 : 0) + '×';
  hbar('peers', peers.map(x => short(x.label)), peers.map(x => Math.log2(x.value / x.peer_median)), COLORS.blue, {
    format: times, tooltip: i => `${num(peers[i].value, 2)} vs peer median ${num(peers[i].peer_median, 2)}`,
    x: { grace: '18%', ticks: { callback: v => Number.isInteger(v) ? (v < 0 ? `1/${2 ** -v}` : 2 ** v) + '×' : '' } } });

  if (!p.neighbours.length) { $('mini').innerHTML = '<p class="muted mt-4">No connections to draw.</p>'; return; }
  const node = (id, risk, tier, self) => ({ id, label: id, shape: 'dot', size: self ? 22 : 12, color: COLORS[tier], title: `${id}: risk ${riskText(risk)}`, font: { size: 12, color: '#0f172a' } });
  const net = new vis.Network($('mini'), {
    nodes: [node(p.id, p.risk, p.tier, true), ...p.neighbours.map(n => node(n.id, n.risk, n.tier))],
    edges: p.neighbour_edges.map(e => ({ from: e.from, to: e.to, value: Math.max(e.weight, 1), title: `${e.weight} shared patients` })) },
    { layout: { randomSeed: 7 }, edges: { color: { color: '#cbd5e1' }, scaling: { min: 1, max: 6 }, smooth: false },
      physics: { stabilization: { iterations: 150 }, barnesHut: { springLength: 130 } }, interaction: { hover: true, zoomView: false } });
  net.once('stabilizationIterationsDone', () => { net.setOptions({ physics: false }); net.fit(); });
  net.on('click', e => { if (e.nodes[0] && e.nodes[0] !== p.id) location.href = providerUrl(e.nodes[0]); });
}

(async () => {
  const id = new URLSearchParams(location.search).get('id') || '';
  if (!/^PRV[A-Z0-9_]+$/.test(id)) throw new Error('No valid provider in the address');
  const row = (await getJSON('data/providers.json')).find(r => r.id === id);
  if (!row) throw new Error(`Unknown provider ${id}`);
  let p;
  try { p = await getJSON(`data/providers/${id}.json`); }
  catch (e) {
    if (e.status !== 404) throw e;
    $('content').innerHTML = header(row, `<p class="mt-2">${esc(row.top_reason)}</p><p class="muted mt-1">Full details are prepared for the 500 riskiest providers and everyone in the other two lanes.</p>`);
    return wire(row);
  }
  page(p);
  wire(p);
})().catch(e => { $('content').innerHTML = ''; showError(e); });
