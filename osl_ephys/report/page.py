"""The report's page: its style, its script and its layout. The data comes
from :mod:`osl_ephys.report.build`."""

from __future__ import annotations

import json

CSS = """
:root { --line: #ddd; --text: #333; --muted: #777; --bad: #c62828; }
* { box-sizing: border-box; }
body {
    margin: 0; height: 100vh; display: flex; flex-direction: column;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px; color: var(--text); background: #f4f4f4;
}
header { display: flex; align-items: baseline; gap: 16px; padding: 10px 16px; background: #fff; border-bottom: 1px solid var(--line); }
header h1 { font-size: 18px; margin: 0; }
header .meta, header .info { color: var(--muted); }
header .info { margin-left: auto; font-size: 12px; }

/* The pipeline: a lane per grouping, a column per stage */
#pipeline { position: relative; background: #fff; border-bottom: 1px solid var(--line); padding: 8px 16px; }
#pipeline.home { padding: 18px 16px 12px 16px; }
#lanes { display: grid; column-gap: 26px; row-gap: 6px; position: relative; z-index: 1; }
.lane-label { align-self: center; font-weight: 600; font-size: 12px; padding: 4px 8px; border-radius: 4px; color: var(--c); background: var(--l); }
.lane-label small { display: block; font-weight: normal; color: var(--muted); }
.box { border: 2px solid var(--c); background: var(--l); border-radius: 7px; padding: 4px 8px; cursor: pointer; text-align: left;
       font: inherit; color: inherit; min-height: 30px; align-self: center; min-width: 0; overflow-wrap: anywhere; }
.box b { display: block; font-size: 13px; }
.box .steps { display: none; font-size: 10.5px; color: #555; font-family: monospace; line-height: 1.35; margin-top: 3px; }
#pipeline.home .box .steps { display: block; }
.box .issues { color: var(--bad); font-size: 11px; font-weight: 600; }
.box.active { background: var(--c); color: #fff; }
.box.active .steps, .box.active .issues { color: #fff; }
#arrows { position: absolute; left: 0; top: 0; width: 100%; height: 100%; pointer-events: none; z-index: 2; overflow: visible; }
#key { display: none; margin-top: 12px; color: var(--muted); font-size: 11.5px; }
#pipeline.home #key { display: block; }
#key .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 3px 0 10px; vertical-align: -1px; background: var(--c); }

#home { padding: 14px 16px; overflow: auto; flex: 1; }
#home h2 { font-size: 15px; margin: 4px 0 10px 0; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 10px; }
.card { background: #fff; border: 1px solid var(--line); border-left: 5px solid var(--c); border-radius: 6px; padding: 10px 12px; cursor: pointer; }
.card h3 { margin: 0 0 4px 0; font-size: 14px; }
.card p { margin: 3px 0; color: #555; }
.card .attention { color: var(--bad); font-weight: 600; }

#stage { flex: 1; display: none; flex-direction: column; min-height: 0; }
#stage-head { background: #fff; border-left: 6px solid var(--c); padding: 8px 14px; border-bottom: 1px solid var(--line); }
#stage-head h2 { margin: 0; font-size: 15px; }
#stage-head h2 small { font-weight: normal; color: var(--muted); }
#stage-head p { margin: 3px 0; color: #444; }
details summary { cursor: pointer; color: var(--muted); font-size: 12px; }
details pre { background: #f7f7f7; border-radius: 4px; padding: 6px 8px; margin: 4px 0; white-space: pre-wrap; font-size: 11px; max-height: 24vh; overflow: auto; }
#stage-body { flex: 1; display: flex; min-height: 0; }
#table-pane { width: 46%; min-width: 160px; max-width: calc(100% - 260px); display: flex; flex-direction: column; background: #fff; }
#divider { flex: 0 0 6px; cursor: col-resize; background: #e4e4e4; }
#divider:hover, body.dragging #divider { background: #9bb8e0; }
body.dragging { user-select: none; cursor: col-resize; }
#controls { display: flex; gap: 10px; align-items: center; padding: 6px 8px; border-bottom: 1px solid var(--line); }
#controls input[type=text] { padding: 4px 7px; border: 1px solid #ccc; border-radius: 4px; width: 160px; font-family: monospace; }
#controls .count { color: var(--muted); margin-left: auto; }
.toggle { border: 1px solid #ccc; background: #fff; border-radius: 12px; padding: 3px 10px; cursor: pointer; }
.toggle.on { background: #fdecea; border-color: #e57373; color: var(--bad); font-weight: 600; }
#table-scroll { flex: 1; overflow: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { padding: 3px 8px; text-align: right; white-space: nowrap; }
th { position: sticky; top: 0; background: #eee; cursor: pointer; user-select: none; font-weight: 600; }
th:first-child, td:first-child { text-align: left; font-family: monospace; }
th:last-child, td:last-child { padding-right: 18px; }
th.issues, td.issues { text-align: left; max-width: 220px; overflow: hidden; text-overflow: ellipsis; color: var(--bad); }
tbody tr { cursor: pointer; border-bottom: 1px solid #f0f0f0; }
tbody tr:hover { background: #f5f9ff; }
tbody tr.selected { background: #dbe9ff; }
td.flag { color: var(--bad); font-weight: 700; text-decoration: underline dotted; }
td.missing { color: #ccc; }
#detail { flex: 1; display: flex; flex-direction: column; min-width: 0; background: #fff; }
#tabs { display: flex; gap: 4px; padding: 8px 12px 0 12px; border-bottom: 1px solid var(--line); background: #fafafa; flex-wrap: wrap; }
#tabs button { border: 1px solid #ccc; border-bottom: none; border-radius: 6px 6px 0 0; background: #e8e8e8; padding: 4px 12px; cursor: pointer; font: inherit; }
#tabs button.active { background: #fff; font-weight: 600; border-top: 3px solid var(--c); }
#tabs button .n { color: var(--bad); font-weight: 700; margin-left: 4px; }
#plots { flex: 1; overflow: auto; padding: 12px 16px; }
#plots h2 { font-size: 14px; margin: 0 0 10px 0; font-family: monospace; }
#plots h2 small { font-family: sans-serif; font-weight: normal; color: var(--muted); }
.plot { margin: 0 0 22px 0; }
.plot h3 { margin: 0 0 4px 0; font-size: 13.5px; }
.plot img { max-width: 100%; display: block; margin: 6px auto; border: 1px solid #eee; }
.explain { display: grid; grid-template-columns: 90px 1fr; gap: 2px 8px; color: #555; font-size: 12px; }
.explain b { color: #333; font-weight: 600; }
.panel { background: #fafafa; border: 1px solid var(--line); border-radius: 6px; padding: 10px 12px; margin: 0 0 16px 0; }
.panel.issues { background: #fdecea; border-color: #f1b0ab; }
.panel h4 { margin: 0 0 6px 0; font-size: 13px; }
.panel.issues li { margin: 3px 0; }
.panel.issues button { border: 1px solid #e57373; background: #fff; color: var(--bad); border-radius: 10px; padding: 0 8px; cursor: pointer; font-size: 11.5px; margin-left: 6px; }
.kv { display: grid; grid-template-columns: max-content 1fr; gap: 3px 14px; }
.kv > span:nth-child(odd) { color: var(--muted); }
.chips span { display: inline-block; background: #eee; border-radius: 10px; padding: 1px 8px; margin: 2px 3px 2px 0; font-family: monospace; font-size: 11.5px; }
.panels { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 12px; }
.log { font-family: monospace; font-size: 11px; white-space: pre-wrap; overflow-wrap: anywhere; color: #444; }
.note { color: var(--muted); font-style: italic; }
.full { flex: 1; overflow: auto; padding: 14px 18px; background: #fff; }
.full-stage { background: #fff; border: 1px solid var(--line); border-left: 5px solid var(--c); border-radius: 6px; padding: 8px 12px; margin: 0 0 10px 0; }
.full-stage h3 { margin: 0 0 6px 0; font-size: 14px; }
.full-stage h3 small { font-weight: normal; color: var(--muted); }
.steps-table { width: auto; }
.steps-table td { text-align: left; white-space: normal; vertical-align: top; padding: 2px 8px; font-size: 12px; }
.steps-table td.n { color: var(--muted); }
.steps-table td.name { font-family: monospace; font-weight: 600; white-space: nowrap; }
"""

JS = r"""
const VIEWS = DATA.stages, LANES = DATA.lanes;
const K = DATA.threshold;
let current = null, selected = 0, tab = 0, sortKey = null, ascending = true, attention = false, order = [];

function fmt(v) {
    if (v === null || v === undefined) return '-';
    if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(parseFloat(v.toPrecision(3)));
    return String(v);
}
function esc(t) { return String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
function quantile(x, q) { const s = [...x].sort((a, b) => a - b), i = (s.length - 1) * q, lo = Math.floor(i); return s[lo] + (s[Math.ceil(i)] - s[lo]) * (i - lo); }
function view(id) { return VIEWS.find(v => v.id === id); }
function lane(key) { return LANES.find(l => l.key === key); }
function color(key) { const l = lane(key) || {color: '#888', light: '#eee'}; return `--c: ${l.color}; --l: ${l.light}`; }
function tabIndex(v, name) { const i = v.tabs.findIndex(t => t.name === name); return i < 0 ? 0 : i; }

// ---- What needs attention -----------------------------------------------------
// A value is flagged only on the side that is a problem, when it is past a
// limit that is a problem whatever the others do, or (for numbers without
// such a limit) unusual among the others by enough to matter
function spread(x, m) {
    let s = 1.4826 * quantile(x.map(v => Math.abs(v - m)), 0.5);
    if (!s) s = 1.2533 * x.reduce((a, v) => a + Math.abs(v - m), 0) / x.length;
    return s;
}
function columnStats(v) {
    const out = {};
    (v.columns || []).forEach(c => {
        if (!c.dir) return;
        const x = v.rows.map(r => r.values[c.key]).filter(x => typeof x === 'number');
        if (!x.length) return;
        const m = quantile(x, 0.5);
        out[c.key] = {median: m, spread: spread(x, m), lo: quantile(x, 0.1), hi: quantile(x, 0.9)};
    });
    return out;
}
function flagOf(c, x, st) {
    if (!c.dir || typeof x !== 'number' || !st[c.key]) return null;
    const {median, spread, lo, hi} = st[c.key];
    const usual = lo === hi ? `most are ${fmt(lo)}${c.unit}` : `most are ${fmt(lo)}-${fmt(hi)}${c.unit}`;
    if (Array.isArray(c.abs)) {
        if (x < c.abs[0] || x > c.abs[1]) return `${c.what} ${fmt(x)}${c.unit}, outside ${c.abs[0]}-${c.abs[1]}${c.unit}`;
    } else if (c.abs !== null) {
        if (c.dir === 'high' && x > c.abs) return `${c.what}: ${fmt(x)}${c.unit} (limit ${c.abs}${c.unit})`;
        if (c.dir === 'low' && x < c.abs) return `${c.what}: ${fmt(x)}${c.unit} (limit ${c.abs}${c.unit})`;
    }
    if (!c.rel || !spread || Math.abs(x - median) < c.min_diff) return null;
    if ((c.dir === 'high' || c.dir === 'both') && x > median + K * spread) return `${c.what} high: ${fmt(x)}${c.unit} (${usual})`;
    if ((c.dir === 'low' || c.dir === 'both') && x < median - K * spread) return `${c.what} low: ${fmt(x)}${c.unit} (${usual})`;
    return null;
}
// A row's issues: a run that failed or warned, and each flagged value
function issuesOf(v, r, st) {
    const out = [], log = tabIndex(v, 'Log');
    if (r.status === 'failed') out.push({text: 'failed: ' + (r.message || ''), tab: log});
    if (r.status === 'partial') out.push({text: 'warnings: ' + (r.message || ''), tab: log});
    (v.columns || []).forEach(c => {
        const f = flagOf(c, r.values[c.key], st);
        if (f) out.push({text: f, tab: tabIndex(v, c.tab)});
    });
    return out;
}
function nIssues(v) {
    if (!v.table) return 0;
    const st = columnStats(v);
    return v.rows.filter(r => issuesOf(v, r, st).length).length;
}

// ---- The pipeline -----------------------------------------------------------------
function stepName(x) { return x.name + (x.custom ? ' (custom)' : ''); }
function foldSteps(steps) {
    const out = [];
    steps.forEach(x => { const n = stepName(x), l = out[out.length - 1]; if (l && l[0] === n) l[1]++; else out.push([n, 1]); });
    return out.map(([n, k]) => k > 1 ? `${n} ×${k}` : n);
}
function renderPipeline() {
    const nCols = Math.max(...VIEWS.map(v => v.col), 1);
    const grid = document.getElementById('lanes');
    grid.style.gridTemplateColumns = `110px repeat(${nCols}, minmax(90px, 1fr))`;
    let html = '';
    LANES.forEach((l, r) => {
        html += `<div class="lane-label" style="${color(l.key)}; grid-row: ${r + 1}; grid-column: 1">${l.label}<small>${l.sub}</small></div>`;
    });
    VIEWS.forEach(v => {
        const r = LANES.findIndex(l => l.key === v.lane) + 1, n = nIssues(v);
        html += `<button class="box ${current === v.id ? 'active' : ''}" id="box-${v.id}" style="${color(v.lane)}; grid-row: ${r}; grid-column: ${v.col + 1}" onclick="openStage('${v.id}')" title="${esc(v.what)}">`
            + `<b>${esc(v.name)}</b>${n ? `<div class="issues">${n} to check</div>` : ''}<div class="steps">${foldSteps(v.steps).map(esc).join('<br>')}</div></button>`;
    });
    grid.innerHTML = html;
    document.getElementById('key').innerHTML = 'Fixed colors:' + DATA.key.map(([k, label, c]) => `<span class="sw" style="--c: ${c}"></span>${label}`).join('')
        + '. Any other grouping (<code>by:</code> a column) gets a lane and color of its own. Custom steps are marked <i>(custom)</i>.';
    requestAnimationFrame(drawArrows);
}
function drawArrows() {
    const nav = document.getElementById('pipeline').getBoundingClientRect();
    let svg = '<defs><marker id="head" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#999"/></marker></defs>';
    DATA.flow.forEach(([a, b]) => {
        const ea = document.getElementById('box-' + a), eb = document.getElementById('box-' + b);
        if (!ea || !eb) return;
        const A = ea.getBoundingClientRect(), B = eb.getBoundingClientRect();
        let d;
        if (Math.abs(A.left - B.left) < 5) {
            const x = A.left + A.width / 2 - nav.left;
            d = A.top < B.top ? `M${x},${A.bottom - nav.top} L${x},${B.top - nav.top}` : `M${x},${A.top - nav.top} L${x},${B.bottom - nav.top}`;
        } else {
            const x1 = A.right - nav.left, y1 = A.top + A.height / 2 - nav.top, x2 = B.left - nav.left, y2 = B.top + B.height / 2 - nav.top, mx = (x1 + x2) / 2;
            d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2 - 2},${y2}`;
        }
        svg += `<path d="${d}" stroke="#999" stroke-width="1.5" fill="none" marker-end="url(#head)"/>`;
    });
    document.getElementById('arrows').innerHTML = svg;
}
window.addEventListener('resize', () => requestAnimationFrame(drawArrows));

// ---- Overview ------------------------------------------------------------------------
function renderHome() {
    current = null;
    history.replaceState(null, '', location.pathname);
    document.getElementById('pipeline').className = 'home';
    document.getElementById('home').style.display = 'block';
    document.getElementById('stage').style.display = 'none';
    renderPipeline();
    let html = '<h2>What each stage did</h2><div class="cards">';
    VIEWS.forEach(v => {
        const n = nIssues(v);
        const line = v.table ? `${v.rows.length} ${v.table}` : 'Group results';
        html += `<div class="card" style="${color(v.lane)}" onclick="openStage('${v.id}')"><h3>${esc(v.name)}</h3><p>${esc(v.what)}</p><p>${line}</p>`
            + (v.table ? (n ? `<p class="attention">${n} ${v.table} to check</p>` : '<p>Nothing to check</p>') : '') + '</div>';
    });
    html += '</div><p class="note" style="margin-top:12px">Click a stage to see its QC; hover over it to see what it does.</p>';
    // Every stage with its steps, their settings and the code of custom steps
    html += '<h2 style="margin-top:22px">The pipeline in full</h2>';
    VIEWS.forEach(v => {
        html += `<div class="full-stage" style="${color(v.lane)}"><h3>${esc(v.name)} <small>${esc(lane(v.lane).label.toLowerCase())}, ${esc(v.section)} section</small></h3>`;
        html += v.steps.length ? '<table class="steps-table"><tbody>' + v.steps.map((x, i) =>
            `<tr><td class="n">${i + 1}</td><td class="name">${esc(stepName(x))}</td><td>${esc(options(x.options))}</td></tr>`
            + (x.code ? `<tr><td></td><td colspan="2"><details><summary>Code of ${esc(x.name)}</summary><pre>${esc(x.code)}</pre></details></td></tr>` : '')
        ).join('') + '</tbody></table>' : '<p class="note">Its steps are not recorded.</p>';
        html += '</div>';
    });
    document.getElementById('home').innerHTML = html;
}

function options(o) {
    return Object.entries(o || {}).map(([k, x]) => `${k}: ${typeof x === 'string' ? x : JSON.stringify(x)}`).join(', ');
}

function codeHtml(steps) {
    return steps.filter(x => x.code).map(x =>
        `<details><summary>Code of ${esc(x.name)} (custom)</summary><pre>${esc(x.code)}</pre></details>`).join('');
}

// ---- A stage -----------------------------------------------------------------------------
function openStage(id) {
    const v = view(id);
    if (!v) return renderHome();
    current = id; tab = 0; selected = 0; sortKey = null; attention = false;
    history.replaceState(null, '', '#' + id);
    document.getElementById('pipeline').className = '';
    document.getElementById('home').style.display = 'none';
    document.getElementById('stage').setAttribute('style', `display: flex; ${color(v.lane)}`);
    renderPipeline();
    const settings = v.steps.map(x => stepName(x) + (Object.keys(x.options).length ? ': ' + JSON.stringify(x.options) : '')).join('\n');
    document.getElementById('stage-head').innerHTML =
        `<h2>${esc(v.name)} <small>· ${esc(lane(v.lane).label.toLowerCase())} · <a href="#" onclick="renderHome(); return false">back to the overview</a></small></h2>`
        + `<p>${esc(v.what)}</p>` + (v.steps.length ? `<details><summary>Steps and settings: ${foldSteps(v.steps).map(esc).join(' → ')}</summary><pre>${esc(settings)}</pre></details>` : '')
        + codeHtml(v.steps);
    if (v.table) {
        document.getElementById('stage-body').innerHTML =
            '<div id="table-pane"><div id="controls"><input type="text" id="filter" placeholder="Filter..." oninput="update()">'
            + '<button class="toggle" id="attention" onclick="attention = !attention; update()">Needs attention</button>'
            + '<span class="count" id="count"></span></div><div id="table-scroll"><table id="table"></table></div></div>'
            + '<div id="divider" title="Drag to resize"></div><div id="detail"><div id="tabs"></div><div id="plots"></div></div>';
        setUpDivider();
        update();
    } else renderResults(v);
}

function update() {
    const v = view(current), st = columnStats(v);
    const text = (document.getElementById('filter').value || '').toLowerCase();
    v.rows.forEach(r => { r.issues = issuesOf(v, r, st); r.values.n_issues = r.issues.length; });
    order = v.rows.map((r, i) => i).filter(i => (!text || v.rows[i].id.toLowerCase().includes(text)) && (!attention || v.rows[i].issues.length));
    if (sortKey) order.sort((a, b) => {
        const x = sortKey === 'id' ? v.rows[a].id : v.rows[a].values[sortKey], y = sortKey === 'id' ? v.rows[b].id : v.rows[b].values[sortKey];
        if (x === y) return a - b;
        if (x === null || x === undefined) return 1;
        if (y === null || y === undefined) return -1;
        return (x < y ? -1 : 1) * (ascending ? 1 : -1);
    });
    const button = document.getElementById('attention');
    button.className = 'toggle' + (attention ? ' on' : '');
    button.title = `The ${v.table} with an issue: a run that failed or warned, or a value that points to a problem (hover over a red value for the reason)`;
    selected = Math.min(selected, Math.max(order.length - 1, 0));
    renderTable(); renderDetail();
}
function sortBy(key) { ascending = sortKey === key ? !ascending : key !== 'n_issues'; sortKey = key; update(); }
function choose(n, t) { selected = n; if (t !== undefined) tab = t; renderTable(); renderDetail(); }

function renderTable() {
    const v = view(current), st = columnStats(v);
    const arrow = k => sortKey === k ? (ascending ? ' ▲' : ' ▼') : '';
    const first = v.unit_label || (v.table === 'subjects' ? 'Subject' : 'Session');
    let html = `<thead><tr><th onclick="sortBy('id')">${esc(first)}${arrow('id')}</th>`
        + `<th class="issues" onclick="sortBy('n_issues')">Issues${arrow('n_issues')}</th>`
        + v.columns.map(c => `<th onclick="sortBy('${c.key}')">${esc(c.label)}${arrow(c.key)}</th>`).join('') + '</tr></thead><tbody>';
    order.forEach((i, n) => {
        const r = v.rows[i];
        html += `<tr id="row-${n}" class="${n === selected ? 'selected' : ''}" onclick="choose(${n})"><td>${esc(r.id)}</td>`
            + `<td class="issues" title="${esc(r.issues.map(x => x.text).join('\n'))}">${esc(r.issues.map(x => x.text.split(':')[0].split(' (')[0]).join('; '))}</td>`;
        v.columns.forEach(c => {
            const x = r.values[c.key], f = flagOf(c, x, st);
            // A flagged value opens the tab with the evidence
            const click = f ? ` onclick="event.stopPropagation(); choose(${n}, ${tabIndex(v, c.tab)})"` : '';
            html += `<td class="${x === null || x === undefined ? 'missing' : (f ? 'flag' : '')}"${f ? ` title="${esc(f)} - click for the plots"` : ''}${click}>${esc(fmt(x))}</td>`;
        });
        html += '</tr>';
    });
    document.getElementById('table').innerHTML = html + '</tbody>';
    document.getElementById('count').textContent = `${order.length} / ${v.rows.length} ${v.table}`;
    const tr = document.getElementById('row-' + selected);
    if (tr) tr.scrollIntoView({block: 'nearest'});
}

function plotHtml(p, row, unit) {
    let path = p.path;
    if (row) path = path.replace('{id}', row.id).replace('{subject}', row.subject).replace('{head_model}', row.head_model);
    if (unit !== undefined) path = path.replace('{unit}', unit);
    const explain = p.shows ? `<div class="explain"><b>Shows</b><span>${esc(p.shows)}</span>${p.look ? `<b>Look for</b><span>${esc(p.look)}</span>` : ''}</div>` : '';
    return `<div class="plot"><h3>${esc(p.title)}</h3>${explain}<img src="${path}" onerror="this.outerHTML='<p class=note>Not saved for this one</p>'"></div>`;
}

function renderDetail() {
    const v = view(current);
    const row = order.length ? v.rows[order[selected]] : null;
    // A tab with evidence of an issue of the selected row shows how many
    document.getElementById('tabs').innerHTML = v.tabs.map((t, i) => {
        const n = row ? row.issues.filter(x => x.tab === i).length : 0;
        return `<button class="${i === tab ? 'active' : ''}" onclick="tab = ${i}; renderDetail()">${esc(t.name)}${n ? `<span class="n">${n}</span>` : ''}</button>`;
    }).join('');
    const plots = document.getElementById('plots');
    if (!row) { plots.innerHTML = '<p class="note">Nothing to show</p>'; return; }
    if (!v.tabs.length) { plots.innerHTML = `<h2>${esc(row.id)}</h2><p class="note">This stage saves no plots.</p>`; return; }
    const t = v.tabs[tab];
    let head = `<h2>${esc(row.id)}</h2>`;
    if (v.table === 'subjects') head = `<h2>Subject ${esc(row.id)} <small>(${row.values.sessions} sessions share it)</small></h2>`;
    else if ((v.head_model_tabs || []).includes(t.name) && row.head_model !== row.id)
        head = `<h2>Head model ${esc(row.head_model)} <small>(shared by its sessions; selected: ${esc(row.id)})</small></h2>`;
    // The first tab lists every issue, the others their own
    const relevant = row.issues.filter(x => x.tab === tab || tab === 0);
    const issues = relevant.length ? '<div class="panel issues"><h4>To check</h4><ul style="margin:0;padding-left:18px">'
        + relevant.map(x => `<li>${esc(x.text)}${x.tab !== tab ? `<button onclick="tab = ${x.tab}; renderDetail()">see ${esc(v.tabs[x.tab].name)}</button>` : ''}</li>`).join('')
        + '</ul></div>' : '';
    const unit = v.table === 'units' ? row.id : undefined;
    plots.innerHTML = head + issues + (t.card ? cardHtml(t.card, row, v) : '') + t.plots.map(p => plotHtml(p, row, unit)).join('');
}

function kv(pairs) {
    return '<div class="kv">' + pairs.filter(([, x]) => x !== null && x !== undefined && x !== '').map(([k, x]) => `<span>${k}</span><span>${x}</span>`).join('') + '</div>';
}

function cardHtml(kind, r, v) {
    const d = r.details || {};
    if (kind === 'preproc') {
        const channels = Object.entries(d.channel_types || {}).map(([k, n]) => `${n} ${k}`).join(', ');
        const digitized = Object.entries(d.digitization || {}).map(([k, n]) => `${n} ${k}`).join(', ');
        const names = d.event_names || {};
        const events = Object.entries(d.events || {}).map(([code, n]) => [names[code] ? `${esc(names[code])} (${code})` : `code ${code}`, n]);
        const conditions = Object.entries(d.epochs_per_condition || {}).map(([k, n]) => [esc(k), n]);
        const kinds = {};
        (d.ica_rejected || []).forEach(c => { const k = (c.reasons[0] || '').split(' ')[0]; kinds[k] = (kinds[k] || 0) + 1; });
        return '<div class="panels">'
            + `<div class="panel"><h4>Recording</h4>${kv([['Duration', d.total_duration_s !== undefined ? fmt(d.total_duration_s) + ' s' : null],
                ['Sampling rate', d.sfreq !== undefined ? fmt(d.sfreq) + ' Hz' : null], ['Channels', channels],
                ['HPI coils', d.n_hpi_coils], ['Digitized', digitized]])}</div>`
            + `<div class="panel"><h4>Bad data</h4>${kv([['Bad segments', d.bad_percent !== undefined ? fmt(d.bad_percent) + '%' : null],
                ['Bad channels', (d.bad_channels || []).length ? '<span class="chips">' + d.bad_channels.map(c => `<span>${esc(c)}</span>`).join('') + '</span>' : (d.bad_channels ? 'none' : null)]])}</div>`
            + (d.ica_rejected || d.n_ecg_events !== undefined ? `<div class="panel"><h4>Artifacts</h4>${kv([
                ['ICA', d.ica_rejected ? `${d.ica_rejected.length} of ${(d.ica_n_components || ['?'])[0]} components rejected` : null],
                ['Heartbeats', r.values.heart_rate !== undefined ? `${fmt(r.values.heart_rate)} per minute (${d.n_ecg_events})` : null],
                ['Blinks', r.values.blink_rate !== undefined ? `${fmt(r.values.blink_rate)} per minute (${d.n_eog_events})` : null]])}</div>` : '')
            + (events.length ? `<div class="panel"><h4>Events</h4>${kv(events)}</div>` : '')
            + (conditions.length ? `<div class="panel"><h4>Epochs</h4>${kv(conditions.concat([['dropped', d.n_epochs_dropped]]))}</div>` : '')
            + '</div>';
    }
    if (kind === 'ica') {
        const review = d.ica_review ? '<div class="panel"><h4>Review pages</h4>'
            + `<p><a href="${esc(d.ica_review)}" target="_blank">Open this session's ICA review pages</a>: every component, `
            + 'with its topography, spectrum and time course. To label components or mark bad segments, serve the pages with '
            + '<code>osl-ephys ica review &lt;outdir&gt; --browser</code>, which saves what you change; opened from here they only show the components.</p></div>' : '';
        if (!d.ica_rejected) return review;
        return review + '<div class="panel"><h4>Why each component was rejected</h4>'
            + kv(d.ica_rejected.map(c => [esc(c.component), esc(c.reasons.join('; '))])) + '</div>';
    }
    if (kind === 'log') {
        if (!r.log) return '<p class="note">No log for this session and stage.</p>';
        return `<div class="panel"><h4>Log <small>(the end of ${esc(r.log.path)})</small></h4><div class="log">${esc(r.log.lines.join('\n'))}</div></div>`;
    }
    if (kind === 'parc') {
        const p = v.parcellation || {};
        return `<div class="panel"><h4>Parcellation</h4>${kv([['Atlas', p.atlas ? esc(p.atlas) : null], ['Method', p.method],
            ['Orthogonalization', p.orthogonalization], ['Fewest dipoles in a parcel', r.values.min_dipoles],
            ['File', d.file ? esc(d.file) : null]])}</div>`;
    }
    if (kind === 'flip') {
        return `<div class="panel"><h4>Sign flipping</h4>${kv([['Template', v.template ? esc(v.template) : null],
            ['This session', r.values.flip_after !== undefined ? `match ${fmt(r.values.flip_before)} before, ${fmt(r.values.flip_after)} after flipping` : 'left out']])}</div>`;
    }
    return '';
}

// A group stage without a table: its results, and the GLM's design checks
function renderResults(v) {
    let html = '<div class="full">';
    html += v.results.length ? '<h3 style="margin:0 0 10px 0">Results</h3>' + v.results.map(p => plotHtml(p)).join('')
        : '<p class="note">This stage saves no plots.</p>';
    if (v.checks.length) html += '<details><summary style="font-size:13px">Design checks: is the GLM set up as intended?</summary><div style="margin-top:10px">'
        + v.checks.map(p => plotHtml(p)).join('') + '</div></details>';
    document.getElementById('stage-body').innerHTML = html + '</div>';
}

// The divider between the table and the plots: dragged to resize the
// table; the width is remembered by the browser
const WIDTH_KEY = 'osl-qc-report-table-width';
function setUpDivider() {
    const pane = document.getElementById('table-pane'), divider = document.getElementById('divider');
    try { const w = localStorage.getItem(WIDTH_KEY); if (w) pane.style.width = w; } catch (e) {}
    divider.addEventListener('pointerdown', e => {
        divider.setPointerCapture(e.pointerId);
        document.body.classList.add('dragging');
        const bounds = document.getElementById('stage-body').getBoundingClientRect();
        const move = ev => { pane.style.width = Math.min(Math.max(ev.clientX - bounds.left, 160), bounds.width - 260) + 'px'; };
        const up = () => {
            divider.removeEventListener('pointermove', move);
            divider.removeEventListener('pointerup', up);
            document.body.classList.remove('dragging');
            try { localStorage.setItem(WIDTH_KEY, pane.style.width); } catch (e) {}
        };
        divider.addEventListener('pointermove', move);
        divider.addEventListener('pointerup', up);
    });
}

document.addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT') return;
    const i = VIEWS.findIndex(v => v.id === current);
    if (e.shiftKey && e.key === 'ArrowRight') { openStage(VIEWS[(i + 1) % VIEWS.length].id); e.preventDefault(); return; }
    if (e.shiftKey && e.key === 'ArrowLeft') { openStage(VIEWS[(i - 1 + VIEWS.length) % VIEWS.length].id); e.preventDefault(); return; }
    if (!current) return;
    const v = view(current);
    if (!v.table) return;
    if (e.key === 'ArrowDown' && selected < order.length - 1) selected++;
    else if (e.key === 'ArrowUp' && selected > 0) selected--;
    else if (e.key === 'ArrowRight' && v.tabs.length) tab = (tab + 1) % v.tabs.length;
    else if (e.key === 'ArrowLeft' && v.tabs.length) tab = (tab - 1 + v.tabs.length) % v.tabs.length;
    else return;
    e.preventDefault(); renderTable(); renderDetail();
});

document.getElementById('meta').textContent = DATA.meta;
if (location.hash.length > 1) openStage(decodeURIComponent(location.hash.slice(1))); else renderHome();
"""


def render(data: dict, timestamp: str) -> str:
    """The report's page, with its data."""
    data_json = json.dumps(data).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>QC report</title>
<style>{CSS}</style>
</head>
<body>
<header>
<h1>QC report</h1>
<span class="meta" id="meta"></span>
<span class="info">&#8593;&#8595; sessions &nbsp; &#8592;&#8594; tabs &nbsp; shift+&#8592;&#8594; stages &nbsp; | &nbsp; Generated: {timestamp}</span>
</header>
<nav id="pipeline" class="home"><svg id="arrows"></svg><div id="lanes"></div><div id="key"></div></nav>
<div id="home"></div>
<div id="stage"><div id="stage-head"></div><div id="stage-body"></div></div>
<script>const DATA = {data_json};{JS}</script>
</body>
</html>"""
