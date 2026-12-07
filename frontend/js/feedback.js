(async () => {
  const rows = await getJSON('/api/feedback'), n = d => rows.filter(r => r.decision === d).length;
  const box = (t, v) => `<div class="card" style="min-width:150px"><p class="muted">${t}</p><p class="text-2xl font-bold">${v}</p></div>`;
  $('totals').innerHTML = box('Decisions', rows.length) + box('Fraud confirmed', n('confirm_fraud')) + box('Cleared', n('clear'));
  $('rows').innerHTML = rows.map(r => `<tr><td>${esc(r.timestamp.replace('T', ' '))}</td>
    <td><a class="text-blue-700" href="${providerUrl(r.provider)}">${esc(r.provider)}</a></td>
    <td>${r.decision === 'clear' ? badge('Cleared', TIER_BG.Low, COLORS.Low) : badge('Fraud confirmed', TIER_BG.High, COLORS.High)}</td>
    <td>${riskText(+r.risk)}</td></tr>`).join('') || '<tr><td colspan="4">No decisions yet. Open a provider and choose Confirm fraud or Clear.</td></tr>';
})().catch(showError);
