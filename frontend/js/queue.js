(async () => {
  const [all, rings] = await Promise.all([getJSON('data/providers.json'), getJSON('data/rings.json')]), SIZE = 50;
  const overlap = {};
  rings.forEach((g, i) => g.members.forEach((m, j) => { overlap[m.id] = { ...m, ring: g, order: i * 1000 + j }; }));
  const tierRank = { High: 3, Medium: 2, Low: 1 };
  const base = { id: ['Provider', r => `<a class="font-semibold text-blue-700" href="${providerUrl(r.id)}">${esc(r.id)}</a>`, r => r.id],
    risk: ['Risk', r => riskBar(r.risk, r.tier), r => r.risk],
    tier: ['Tier', r => tierBadge(r.tier), r => tierRank[r.tier]],
    status: ['Status', r => esc(r.status), r => r.status],
    badges: ['Badges', r => `<span style="display:inline-flex;flex-wrap:wrap;gap:4px">${badgeList(r.badges)}</span>`, r => r.badges.length],
    top_reason: ['Main reason', r => esc(r.top_reason), r => r.top_reason],
    violations: ['Violations', r => esc(r.violations), r => r.violations],
    high_hits: ['Serious hits', r => num(r.high_hits), r => r.high_hits],
    rule_hits: ['All rule hits', r => num(r.rule_hits), r => r.rule_hits],
    schemes: ['Schemes', r => r.schemes.join(', ') || '–', r => r.schemes.length],
    overlap: ['Overlap', r => num(overlap[r.id].overlap, 2), r => overlap[r.id].overlap],
    shared: ['Avg shared patients', r => num(overlap[r.id].shared_patients, 0), r => overlap[r.id].shared_patients] };
  const TABS = {
    risk: { name: 'Risk ranking', rows: all, sort: 'risk', cols: ['id', 'risk', 'tier', 'status', 'badges', 'top_reason', 'schemes', 'rule_hits'],
      note: 'Every provider, sorted by risk score (calibrated XGBoost probability × 100). Badges add no points.' },
    rules: { name: 'Rule violations', rows: all.filter(r => r.badges.includes('rule')), sort: 'high_hits', cols: ['id', 'high_hits', 'rule_hits', 'violations', 'badges', 'risk', 'tier'],
      note: 'Providers with at least one high-severity rule hit, most serious hits first. In a real insurer, these claims would normally be denied automatically, one claim at a time.' },
    rings: { name: 'Rings', rows: all.filter(r => overlap[r.id]), sort: null, cols: ['id', 'overlap', 'shared', 'badges', 'risk', 'tier', 'schemes'],
      note: 'Members of suspected rings, tightest ring first. Overlap combines the share of patients and physicians in common with the rest of the ring.' } };
  const params = new URLSearchParams(location.search);
  const st = { tab: TABS[params.get('tab')] ? params.get('tab') : 'risk', tiers: new Set(), schemes: new Set(), q: '', sort: 'risk', desc: true, page: 0 };
  if (/^S[1-5]$/.test(params.get('scheme'))) st.schemes.add(params.get('scheme'));

  $('tabs').innerHTML = Object.entries(TABS).map(([k, t]) => `<button class="tab" role="tab" id="tab-${k}" data-tab="${k}" aria-controls="panel">${t.name} <span class="muted">${num(t.rows.length)}</span></button>`).join('');
  $('chips').innerHTML = [...['High', 'Medium', 'Low'].map(t => ['tiers', t]), ...['S1', 'S2', 'S3', 'S4', 'S5'].map(s => ['schemes', s])]
    .map(([g, v]) => `<button class="chip" data-g="${g}" data-v="${v}">${v}</button>`).join('');

  function openTab(k) {
    const t = TABS[k];
    Object.assign(st, { tab: k, sort: t.sort, desc: true, page: 0 });
    document.querySelectorAll('.tab').forEach(b => { const on = b.dataset.tab === k; b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1; });
    $('panel').setAttribute('aria-labelledby', `tab-${k}`);
    $('note').textContent = t.note;
    $('head').innerHTML = '<tr>' + t.cols.map(c => `<th data-c="${c}">${k === 'rings' ? base[c][0] : `<button data-k="${c}">${base[c][0]} <span></span></button>`}</th>`).join('') + '</tr>';
    draw();
  }
  function draw() {
    const t = TABS[st.tab], q = st.q.toLowerCase();
    const rows = t.rows.filter(r => (!st.tiers.size || st.tiers.has(r.tier))
      && (!st.schemes.size || r.schemes.some(s => st.schemes.has(s)))
      && (!q || [r.id, r.top_reason, r.violations].some(x => x.toLowerCase().includes(q))));
    if (st.tab === 'rings') rows.sort((a, b) => overlap[a.id].order - overlap[b.id].order);
    else rows.sort((a, b) => {
      const key = base[st.sort][2], x = key(a), y = key(b);
      return (x < y ? -1 : x > y ? 1 : 0) * (st.desc ? -1 : 1) || (st.tab === 'rules' ? b.rule_hits - a.rule_hits : 0) || b.risk - a.risk;
    });
    const pages = Math.max(1, Math.ceil(rows.length / SIZE));
    st.page = Math.min(st.page, pages - 1);
    document.querySelectorAll('.chip').forEach(b => b.setAttribute('aria-pressed', st[b.dataset.g].has(b.dataset.v)));
    document.querySelectorAll('[data-c]').forEach(th => {
      const on = th.dataset.c === st.sort, arrow = th.querySelector('span');
      if (!arrow) return;
      th.setAttribute('aria-sort', on ? (st.desc ? 'descending' : 'ascending') : 'none');
      arrow.textContent = on ? (st.desc ? '▼' : '▲') : '';
    });
    let last = null;
    $('rows').innerHTML = rows.slice(st.page * SIZE, (st.page + 1) * SIZE).map(r => {
      const g = st.tab === 'rings' ? overlap[r.id].ring : null;
      const title = g && g !== last ? `<tr><th colspan="${t.cols.length}" scope="colgroup" style="background:#f1f5f9;color:#0f172a">Ring ${g.ring + 1}: ${num(g.size)} providers, ${num(g.mean_shared)} shared patients per link on average</th></tr>` : '';
      last = g;
      return `${title}<tr class="link" data-id="${esc(r.id)}">${t.cols.map(c => `<td${['id', 'status', 'schemes'].includes(c) ? ' class="whitespace-nowrap"' : ''}>${base[c][1](r)}</td>`).join('')}</tr>`;
    }).join('') || `<tr><td colspan="${t.cols.length}">No providers match.</td></tr>`;
    $('count').textContent = `${num(rows.length)} of ${num(t.rows.length)} providers`;
    $('page').textContent = `Page ${st.page + 1} of ${pages}`;
    $('prev').disabled = !st.page;
    $('next').disabled = st.page >= pages - 1;
  }
  $('tabs').onclick = e => { const k = e.target.closest('button')?.dataset.tab; if (k) openTab(k); };
  $('tabs').onkeydown = e => {
    const keys = Object.keys(TABS), step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const k = keys[(keys.indexOf(st.tab) + step + keys.length) % keys.length];
    openTab(k);
    $(`tab-${k}`).focus();
  };
  $('chips').onclick = e => {
    const b = e.target.closest('button');
    if (!b) return;
    const s = st[b.dataset.g];
    s.has(b.dataset.v) ? s.delete(b.dataset.v) : s.add(b.dataset.v);
    st.page = 0;
    draw();
  };
  $('head').onclick = e => {
    const k = e.target.closest('button')?.dataset.k;
    if (!k) return;
    st.desc = st.sort === k ? !st.desc : !['id', 'status', 'top_reason', 'violations'].includes(k);
    st.sort = k;
    st.page = 0;
    draw();
  };
  $('rows').onclick = e => {
    const id = e.target.closest('tr')?.dataset.id;
    if (id && !e.target.closest('a')) location.href = providerUrl(id);
  };
  $('search').oninput = e => { st.q = e.target.value.trim(); st.page = 0; draw(); };
  $('prev').onclick = () => { st.page--; draw(); };
  $('next').onclick = () => { st.page++; draw(); };
  openTab(st.tab);
})().catch(showError);
