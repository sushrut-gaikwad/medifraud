(async () => {
  const [s, schemes, ab, h] = await Promise.all(['summary', 'schemes', 'ablation', 'results'].map(n => getJSON(`data/${n}.json`)));

  const kpi = (label, value, sub) => `<div class="card"><p class="muted">${label}</p><p class="text-3xl font-bold mt-1">${value}</p><p class="muted mt-1">${sub}</p></div>`;
  $('kpis').innerHTML = kpi('Providers scanned', num(s.providers_scanned), 'Original data plus planted test cases')
    + kpi('Claims scanned', num(s.claims_scanned), 'Inpatient and outpatient')
    + kpi('High-risk providers', num(s.tiers.High), `${num(s.tiers.Medium)} medium · ${num(s.tiers.Low)} low`)
    + kpi('Dollars at risk', money(s.dollars_at_risk), 'Paid to high-risk providers');
  const lane = (tab, name, n, text) => `<a class="card block hover:border-slate-400" href="queue.html?tab=${tab}"><p class="font-semibold">${name}</p><p class="text-2xl font-bold mt-1">${num(n)}</p><p class="muted mt-1">${text}</p></a>`;
  $('lanes').innerHTML = lane('risk', 'Risk ranking', s.providers_scanned, 'Every provider, sorted by calibrated risk score')
    + lane('rules', 'Rule violations', s.lanes.rule_violation, 'Providers with a serious rule hit, such as a duplicate claim')
    + lane('rings', 'Rings', s.lanes.suspected_ring, 'Members of suspected rings, tightest first');

  const f3 = v => v.toFixed(3), fraudLow = pct(h.low_fraud / h.labelled_fraud);
  $('honest').innerHTML = [
    `<b>Ranking by money paid does about as well.</b> On the test providers, our model's PR-AUC is ${f3(h.test_pr_auc.model)}; ranking by total money paid gets ${f3(h.test_pr_auc.money_only)}. Across all providers it is ${f3(h.all_pr_auc.model)} against ${f3(h.all_pr_auc.money_only)}.`,
    `<b>We miss fraud.</b> ${num(h.low_fraud)} of ${num(h.labelled_fraud)} labelled fraud providers (${fraudLow}) are in our Low level.`,
    `<b>Our top 100 is mostly right.</b> ${num(h.top100.model)} of our 100 highest-risk providers are labelled fraud. Ranking by money gets ${num(h.top100.money_only)}.`,
    '<b>Scores are calibrated.</b> We adjusted them to match how often similar providers are labelled fraud. The order of providers did not change.',
    '<b>Rules and graph do not clearly improve fraud prediction.</b> We use them for what they are good at: clear violations and rings.',
    h.ring_benchmark ? `<b>The ring finder was tested on harder planted rings.</b> It found ${h.ring_benchmark.new.found} of ${h.ring_benchmark.new.total}; our first version found ${h.ring_benchmark.current.found}. Real data has more background noise, so real results would be lower.` : '',
    '<b>We designed the planted cases ourselves.</b> The ring members’ risk scores also get help, because the model trains on other ring members. The graph finds the ring without fraud labels.',
  ].filter(Boolean).map(x => `<li>${x}</li>`).join('');
  $('tiers').innerHTML = '<tr><th>Level</th><th>Providers</th><th>Labelled fraud</th></tr>' + h.tiers.map(t => `<tr><td>${tierBadge(t.tier)}</td><td>${num(t.providers)}</td><td>${num(t.labelled_fraud)} (${pct(t.labelled_fraud / Math.max(1, t.providers))})</td></tr>`).join('');
  $('bands').innerHTML = '<tr><th>Risk score</th><th>Providers</th><th>Average score</th><th>Really fraud</th></tr>' + h.bands.map(b => `<tr><td>${b.band.replace('-', ' to ')}</td><td>${num(b.providers)}</td><td>${num(b.average_risk)}%</td><td>${pct(b.labelled_fraud / b.providers)}</td></tr>`).join('');
  $('money-note').textContent = `Dollars at risk: ${s.dollars_at_risk_note}.`;

  $('schemes').innerHTML = schemes.map(x => `<a class="card block hover:border-slate-400" href="queue.html?scheme=${x.id}">
    <div class="flex justify-between items-center"><b>${x.id}</b>${layerBadge(x.layer)}</div>
    <p class="font-semibold mt-2">${esc(x.name)}</p><p class="muted mt-1">${esc(x.description)}</p>
    <p class="mt-3 text-sm"><b>${num(s.scheme_provider_counts[x.id])}</b> providers</p></a>`).join('');

  const names = { 'xgb a_billing': 'Billing', 'xgb b_billing_rules': '+ Rules', 'xgb c_billing_rules_graph': '+ Rules + Graph', 'isolation forest (no labels)': 'Isolation Forest' };
  const xgb = ab.models.filter(m => m.model.startsWith('xgb'));
  const baseline = { id: 'baseline', afterDatasetsDraw(c) {
    const x = c.scales.x.getPixelForValue(ab.base_rate), a = c.chartArea;
    c.ctx.save();
    c.ctx.setLineDash([4, 4]); c.ctx.strokeStyle = '#64748b';
    c.ctx.beginPath(); c.ctx.moveTo(x, a.top); c.ctx.lineTo(x, a.bottom); c.ctx.stroke();
    c.ctx.restore();
  } };
  hbar('ablation', xgb.map(m => names[m.model]), xgb.map(m => m.pr_auc), COLORS.blue, {
    format: v => v.toFixed(3),
    tooltip: i => `PR-AUC ${xgb[i].pr_auc.toFixed(3)}, 5-fold average ${xgb[i].cv_pr_auc_mean.toFixed(3)}`,
    x: { min: 0, max: 1 }, plugins: [baseline] });

  const f = v => v == null ? '–' : v.toFixed(3);
  $('ablation-table').innerHTML = '<tr><th>Model</th><th>PR-AUC</th><th>5-fold avg</th><th>ROC-AUC</th><th>Recall</th><th>P@50</th><th>P@100</th></tr>'
    + ab.models.map(m => `<tr><td>${names[m.model]}</td>${['pr_auc', 'cv_pr_auc_mean', 'roc_auc', 'recall', 'precision@50', 'precision@100'].map(k => `<td>${f(m[k])}</td>`).join('')}</tr>`).join('');
  $('ablation-note').textContent = `Test set: ${num(ab.n_test)} providers, ${num(ab.n_test_fraud)} labelled fraud. Random guessing: ${f(ab.base_rate)}.`;

  const d = s.detection;
  hbar('detection', d.map(x => `${x.scheme} ${schemes.find(y => y.id === x.scheme).name}`), d.map(x => x.rate),
    d.map(x => x.scheme === 'S4' ? COLORS.grey : COLORS.blue), {
      format: (v, i) => `${d[i].found}/${d[i].planted}`,
      tooltip: i => `${d[i].found} of ${d[i].planted} (${pct(d[i].rate)}): ${d[i].scheme === 'S4' ? 'labelled fraud, original data' : 'planted cases'}`,
      x: { min: 0, max: 1, ticks: { callback: v => pct(v) } } });
})().catch(showError);
