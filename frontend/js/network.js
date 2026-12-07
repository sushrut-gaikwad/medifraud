(async () => {
  const d = await getJSON('data/network.json'), RED = '#d32f2f', OTHER = '#94a3b8';
  // Only the 6 biggest groups get a colour: more colours could not be told apart.
  const hues = ['#257de0', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2', '#008a17'];
  const size = {};
  d.nodes.forEach(n => size[n.community] = (size[n.community] || 0) + 1);
  const top = Object.keys(size).sort((a, b) => size[b] - size[a] || a - b).slice(0, hues.length);
  const hue = c => hues[top.indexOf(String(c))] || OTHER;

  // Readability: keep each provider's 3 strongest links, and every link inside the demo ring.
  const ring = new Set(d.nodes.filter(n => n.id.startsWith('PRV_RING_')).map(n => n.id)), by = {};
  const inRing = e => ring.has(e.from) && ring.has(e.to);
  d.edges.forEach((e, i) => { (by[e.from] ??= []).push(i); (by[e.to] ??= []).push(i); });
  const keep = new Set();
  Object.values(by).forEach(l => l.sort((a, b) => d.edges[b].weight - d.edges[a].weight).slice(0, 3).forEach(i => keep.add(i)));
  const edges = d.edges.filter((e, i) => keep.has(i) || inRing(e));

  const look = n => {
    const bg = n.flagged ? RED : hue(n.community);
    return { background: bg, border: hue(n.community), highlight: { background: bg, border: '#0f172a' } };
  };
  const nodes = new vis.DataSet(d.nodes.map(n => ({
    id: n.id, shape: 'dot', size: n.flagged ? 12 + n.risk / 6 : 8 + n.risk / 15, color: look(n), borderWidth: n.flagged ? 4 : 1,
    label: ring.has(n.id) ? n.id : undefined, font: { size: 20, color: '#0f172a', strokeWidth: 4, strokeColor: '#fff' },
    title: `${n.id}: risk ${riskText(n.risk)}, group ${n.community}${n.suspected_ring ? ', suspected ring' : ''}` })));
  const links = new vis.DataSet(edges.map((e, i) => ({
    id: i, from: e.from, to: e.to, width: Math.min(8, 2 + e.weight / 15), color: { color: '#b6c2d1' },
    title: `${e.weight} shared patients, ${e.physicians} shared physicians` })));
  const net = new vis.Network($('net'), { nodes, edges: links }, {
    layout: { randomSeed: 42, improvedLayout: false }, edges: { smooth: false },
    physics: { barnesHut: { gravitationalConstant: -3500, centralGravity: 0.8, springLength: 70 }, stabilization: { iterations: 200, fit: true } },
    interaction: { hover: true, tooltipDelay: 100 } });
  net.once('stabilizationIterationsDone', () => {
    net.setOptions({ physics: false });
    // Spread the ring into a square so its links and labels stay readable.
    const ids = [...ring].sort(), pos = net.getPositions(ids);
    const cx = ids.reduce((s, i) => s + pos[i].x, 0) / ids.length, cy = ids.reduce((s, i) => s + pos[i].y, 0) / ids.length;
    ids.forEach((id, i) => net.moveNode(id, cx + [-85, 85, 85, -85][i % 4], cy + [-85, -85, 85, 85][i % 4]));
    $('wait').remove();
    net.fit();
  });
  net.on('click', e => { if (e.nodes[0]) location.href = providerUrl(e.nodes[0]); });

  const dim = on => {
    nodes.update(d.nodes.map(n => ({ id: n.id, color: on && !ring.has(n.id) ? { background: '#e8edf3', border: '#e8edf3' } : look(n) })));
    links.update(edges.map((e, i) => ({ id: i, color: { color: !on ? '#b6c2d1' : inRing(e) ? RED : '#f1f5f9' } })));
  };
  $('ring').disabled = !ring.size;
  $('ring').onclick = () => { dim(true); net.fit({ nodes: [...ring], animation: { duration: 700 }, maxZoomLevel: 1.6 }); };
  $('reset').onclick = () => { dim(false); net.fit({ animation: { duration: 500 } }); };

  const item = (c, t) => `<span class="inline-flex items-center gap-2"><span style="width:12px;height:12px;border-radius:50%;background:${c}"></span>${t}</span>`;
  $('legend').innerHTML = item(RED, 'High risk or suspected ring (bigger = riskier)') + top.map(c => item(hue(c), `Group ${c}`)).join('')
    + (Object.keys(size).length > top.length ? item(OTHER, 'Smaller groups') : '');
  $('note').textContent = `${num(d.nodes.length)} providers and ${num(edges.length)} of ${num(d.edges.length)} links shown: each provider's 3 strongest links, plus every link inside the planted ring. A red dot's outline shows its group.`;
})().catch(showError);
