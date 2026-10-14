"""Phase 21: build eval/review/review.html — an offline, single-file review
page for the team (open it straight from disk; nothing is sent anywhere).

It embeds the current questions_review.csv and sections_review.csv. Reviewers
accept / edit / reject each candidate question (and correct its gold sentence),
accept / fix / reject / add section headings, then click "Export" to download
the reviewed CSVs and save them over eval/review/*.csv before running
eval/review/import_review.py. Work is kept in the browser's localStorage, and
an exported CSV can be loaded back ("Load CSV") to continue on another machine
or to merge work split between teammates.

Usage (from backend/):  python eval/review/build_review_page.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    questions = read(HERE / "questions_review.csv")
    sections = read(HERE / "sections_review.csv")
    data = json.dumps({"questions": questions, "sections": sections}, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", data)
    (HERE / "review.html").write_text(html, encoding="utf-8")
    print(f"review.html: {len(questions)} questions, {len(sections)} heading candidates")
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Benchmark Review</title>
<style>
  :root { --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --accent:#4f46e5; --ok:#059669; --bad:#e11d48; --warn:#b45309; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.5 system-ui, sans-serif; }
  header { position:sticky; top:0; z-index:5; background:#fff; border-bottom:1px solid var(--line); padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  header h1 { font-size:16px; margin:0 12px 0 0; }
  input, select, textarea { font:inherit; border:1px solid var(--line); border-radius:8px; padding:6px 8px; background:#fff; color:var(--ink); }
  textarea { width:100%; resize:vertical; }
  button { font:inherit; border:1px solid var(--line); border-radius:999px; padding:5px 12px; background:#fff; cursor:pointer; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  button.on-accept { background:var(--ok); color:#fff; border-color:var(--ok); }
  button.on-reject { background:var(--bad); color:#fff; border-color:var(--bad); }
  .tabs button.active { background:var(--ink); color:#fff; }
  main { max-width:1100px; margin:0 auto; padding:16px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; margin-bottom:12px; }
  .card.accept { border-left:4px solid var(--ok); } .card.edit { border-left:4px solid var(--accent); } .card.reject { border-left:4px solid var(--bad); opacity:.7; }
  .meta { display:flex; flex-wrap:wrap; gap:6px; align-items:center; color:var(--muted); font-size:12px; margin-bottom:8px; }
  .pill { border:1px solid var(--line); border-radius:999px; padding:1px 8px; }
  .flag { color:var(--warn); border-color:#fcd34d; background:#fffbeb; }
  label { display:block; font-size:12px; color:var(--muted); margin:8px 0 2px; }
  .row { display:grid; grid-template-columns:1fr 120px; gap:10px; }
  .context { font-size:12px; color:var(--muted); background:#f1f5f9; border-radius:8px; padding:8px; }
  .actions { display:flex; gap:8px; margin-top:10px; flex-wrap:wrap; }
  table { width:100%; border-collapse:collapse; background:#fff; }
  td, th { border-bottom:1px solid var(--line); padding:5px 6px; text-align:left; vertical-align:top; font-size:13px; }
  .help { background:#eef2ff; border:1px solid #c7d2fe; border-radius:12px; padding:12px 14px; margin-bottom:14px; }
  .help li { margin:2px 0; }
  .counts { color:var(--muted); font-size:12px; }
  @media (max-width:700px) { .row { grid-template-columns:1fr; } header { position:static; } }
</style>
</head>
<body>
<header>
  <h1>Benchmark Review</h1>
  <label style="margin:0">Reviewer <input id="reviewer" placeholder="your name" size="14"></label>
  <span class="tabs"><button data-tab="questions" class="active">Questions</button> <button data-tab="sections">Section headings</button></span>
  <select id="filter-doc"></select>
  <select id="filter-state"><option value="">all</option><option value="todo">undecided</option><option value="done">decided</option></select>
  <span class="counts" id="counts"></span>
  <span style="flex:1"></span>
  <label style="margin:0" class="pill">Load CSV <input type="file" id="load" accept=".csv" style="display:none"></label>
  <button class="primary" id="export">Export reviewed CSV</button>
</header>
<main id="app"></main>
<script>
const DATA = __DATA__;
const KEY = 'phase21-review';
const QCOLS = ["qid","doc","split","type","question","answer","key_facts","gold_page","gold_section","gold_sentence","gold_page_2","gold_section_2","gold_sentence_2","context","generator_flags","decision","edited_question","edited_answer","edited_key_facts","edited_gold_sentence","edited_gold_page","reviewer","notes"];
const SCOLS = ["doc","page","line","level","heading","draft_source","decision","edited_heading","edited_level","reviewer","notes"];
let state = {questions: {}, sections: {}, added: [], reviewer: ''};
try { state = Object.assign(state, JSON.parse(localStorage.getItem(KEY) || '{}')); } catch (e) {}
let tab = 'questions';
const $ = (s) => document.querySelector(s);
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} renderCounts(); }
function esc(s) { return String(s ?? '').replace(/[&<>"]/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
const sKey = (r) => `${r.doc}|${r.page}|${r.line}|${r.heading}`;
$('#reviewer').value = state.reviewer || '';
$('#reviewer').addEventListener('input', (e) => { state.reviewer = e.target.value; save(); });

function docs() { const list = tab === 'questions' ? DATA.questions : DATA.sections; return [...new Set(list.map((r) => r.doc))]; }
function renderFilter() {
  const f = $('#filter-doc'); const current = f.value;
  f.innerHTML = '<option value="">all documents</option>' + docs().map((d) => `<option ${d === current ? 'selected' : ''}>${esc(d)}</option>`).join('');
}
function renderCounts() {
  const q = DATA.questions.length, qd = Object.values(state.questions).filter((s) => s.decision).length;
  const s = DATA.sections.length, sd = Object.values(state.sections).filter((x) => x.decision).length;
  $('#counts').textContent = `questions ${qd}/${q} decided · headings ${sd}/${s} decided · ${state.added.length} added`;
}
function pdfLink(doc, page) { return page ? `<a href="../corpus/pdfs/${encodeURIComponent(doc)}.pdf#page=${page}" target="_blank">open PDF p. ${esc(page)}</a>` : ''; }

function renderQuestions() {
  const fd = $('#filter-doc').value, fs = $('#filter-state').value;
  const rows = DATA.questions.filter((r) => (!fd || r.doc === fd) && (!fs || (fs === 'todo') === !(state.questions[r.qid] || {}).decision));
  $('#app').innerHTML = `<div class="help"><b>How to review a question</b><ul>
    <li><b>Accept</b> if the question is natural, answerable from the paper, and the <b>gold sentence</b> is the exact sentence that answers it. Fix any field first — then it is saved as an <i>edit</i>.</li>
    <li>The gold sentence must be copied <b>exactly from the paper</b> (open the PDF link). For multi-hop questions both sentences are needed.</li>
    <li><b>not_in_paper</b>: accept only if you checked that the paper really does <b>not</b> answer it.</li>
    <li><b>Reject</b> vague, trivial, broken, or duplicate questions. Do not make questions easier or drop hard ones because a system might fail them.</li></ul></div>` +
    rows.map((r) => {
      const s = state.questions[r.qid] || {};
      const v = (f) => s[f] ?? r[f] ?? '';
      const flags = (r.generator_flags || '').split(' ').filter(Boolean).map((f) => `<span class="pill flag">${esc(f)}</span>`).join(' ');
      return `<div class="card ${s.decision || ''}" data-qid="${esc(r.qid)}">
        <div class="meta"><b>${esc(r.qid)}</b><span class="pill">${esc(r.doc)}</span><span class="pill">${esc(r.split)}</span><span class="pill">${esc(r.type)}</span>${flags} ${pdfLink(r.doc, v('gold_page'))}</div>
        <label>Question</label><textarea rows="2" data-f="question">${esc(v('question'))}</textarea>
        <div class="row"><div><label>Short answer</label><input style="width:100%" data-f="answer" value="${esc(v('answer'))}"></div>
        <div><label>Gold page</label><input style="width:100%" data-f="gold_page" value="${esc(v('gold_page'))}"></div></div>
        <label>Key facts a correct answer must contain (separate with |)</label><input style="width:100%" data-f="key_facts" value="${esc(v('key_facts'))}">
        ${r.type === 'not_in_paper' ? '' : `<label>Gold sentence — exact text from the paper (section: ${esc(r.gold_section)})</label><textarea rows="3" data-f="gold_sentence">${esc(v('gold_sentence'))}</textarea>`}
        ${r.gold_sentence_2 ? `<label>Second gold sentence (p. ${esc(r.gold_page_2)}, ${esc(r.gold_section_2)})</label><div class="context">${esc(r.gold_sentence_2)}</div>` : ''}
        ${r.context ? `<label>Context</label><div class="context">${esc(r.context)}</div>` : ''}
        <label>Notes</label><input style="width:100%" data-f="notes" value="${esc(s.notes || '')}">
        <div class="actions"><button data-act="accept" class="${s.decision === 'accept' || s.decision === 'edit' ? 'on-accept' : ''}">Accept${s.decision === 'edit' ? ' (edited)' : ''}</button>
        <button data-act="reject" class="${s.decision === 'reject' ? 'on-reject' : ''}">Reject</button>
        <button data-act="undo">Clear</button></div></div>`;
    }).join('');
}
function qChanged(r, s) { return ['question', 'answer', 'key_facts', 'gold_sentence', 'gold_page'].some((f) => s[f] !== undefined && s[f] !== (r[f] ?? '')); }

function renderSections() {
  const fd = $('#filter-doc').value, fs = $('#filter-state').value;
  const byDoc = {};
  DATA.sections.forEach((r) => { (byDoc[r.doc] ||= []).push(r); });
  let html = `<div class="help"><b>How to review headings</b><ul>
    <li>Scope: headings of the <b>main text</b>, from the first heading (Abstract counts) up to, not including, References / Bibliography / Appendix.</li>
    <li>Set <b>level 1</b> for a section/chapter, <b>level 2</b> for a subsection; reject anything else (titles, authors, figure labels, table cells, running headers).</li>
    <li>Slide decks: a heading is the title of a slide where a <b>new topic</b> starts.</li>
    <li>If a real heading is missing from the list, use <b>Add heading</b> under that document.</li></ul></div>`;
  for (const doc of Object.keys(byDoc)) {
    if (fd && doc !== fd) continue;
    const rows = byDoc[doc].filter((r) => !fs || (fs === 'todo') === !(state.sections[sKey(r)] || {}).decision);
    html += `<div class="card"><div class="meta"><b>${esc(doc)}</b> ${pdfLink(doc, 1)} <span class="pill">${esc(byDoc[doc][0].draft_source)}</span></div><table><tr><th>page:line</th><th>heading</th><th>level</th><th>decision</th></tr>` +
      rows.map((r) => {
        const s = state.sections[sKey(r)] || {};
        return `<tr data-skey="${esc(sKey(r))}"><td>${esc(r.page)}:${esc(r.line)}</td>
          <td><input style="width:100%" data-f="heading" value="${esc(s.heading ?? r.heading)}"></td>
          <td><select data-f="level"><option value=""></option><option ${String(s.level ?? r.level) === '1' ? 'selected' : ''}>1</option><option ${String(s.level ?? r.level) === '2' ? 'selected' : ''}>2</option></select></td>
          <td><button data-sact="accept" class="${s.decision === 'accept' || s.decision === 'edit' ? 'on-accept' : ''}">✓</button> <button data-sact="reject" class="${s.decision === 'reject' ? 'on-reject' : ''}">✗</button></td></tr>`;
      }).join('') +
      state.added.filter((a) => a.doc === doc).map((a, i) => `<tr><td>${esc(a.page)} (added)</td><td>${esc(a.heading)}</td><td>${esc(a.level)}</td><td><button data-remove="${state.added.indexOf(a)}">remove</button></td></tr>`).join('') +
      `</table><div class="actions"><input placeholder="page" size="4" data-add-page="${esc(doc)}"><select data-add-level="${esc(doc)}"><option>1</option><option>2</option></select><input placeholder="heading text, exactly as in the PDF" size="40" data-add-heading="${esc(doc)}"><button data-add="${esc(doc)}">Add heading</button></div></div>`;
  }
  $('#app').innerHTML = html;
}
function render() { renderFilter(); (tab === 'questions' ? renderQuestions : renderSections)(); renderCounts(); }

document.addEventListener('input', (e) => {
  const card = e.target.closest('[data-qid]');
  if (card && e.target.dataset.f) { const s = (state.questions[card.dataset.qid] ||= {}); s[e.target.dataset.f] = e.target.value; save(); return; }
  const tr = e.target.closest('[data-skey]');
  if (tr && e.target.dataset.f) { const s = (state.sections[tr.dataset.skey] ||= {}); s[e.target.dataset.f] = e.target.value; save(); }
});
document.addEventListener('click', (e) => {
  const t = e.target;
  if (t.dataset.tab) { tab = t.dataset.tab; document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('active', b === t)); $('#filter-doc').value = ''; render(); return; }
  const card = t.closest('[data-qid]');
  if (card && t.dataset.act) {
    if (!state.reviewer && t.dataset.act !== 'undo') { alert('Enter your name as reviewer first.'); return; }
    const r = DATA.questions.find((x) => x.qid === card.dataset.qid); const s = (state.questions[r.qid] ||= {});
    if (t.dataset.act === 'undo') { delete state.questions[r.qid]; }
    else { s.decision = t.dataset.act === 'reject' ? 'reject' : (qChanged(r, s) ? 'edit' : 'accept'); s.reviewer = state.reviewer; }
    save(); render(); return;
  }
  const tr = t.closest('[data-skey]');
  if (tr && t.dataset.sact) {
    if (!state.reviewer) { alert('Enter your name as reviewer first.'); return; }
    const r = DATA.sections.find((x) => sKey(x) === tr.dataset.skey); const s = (state.sections[tr.dataset.skey] ||= {});
    const changed = (s.heading !== undefined && s.heading !== r.heading) || (s.level !== undefined && String(s.level) !== String(r.level));
    if (t.dataset.sact === 'accept' && !(s.level ?? r.level)) { alert('Choose level 1 or 2 first.'); return; }
    s.decision = t.dataset.sact === 'reject' ? 'reject' : (changed ? 'edit' : 'accept'); s.reviewer = state.reviewer; save(); render(); return;
  }
  if (t.dataset.add) {
    if (!state.reviewer) { alert('Enter your name as reviewer first.'); return; }
    const doc = t.dataset.add; const page = document.querySelector(`[data-add-page="${doc}"]`).value.trim(); const heading = document.querySelector(`[data-add-heading="${doc}"]`).value.trim();
    if (!/^\d+$/.test(page) || !heading) { alert('Page number and heading text are needed.'); return; }
    state.added.push({doc, page, line: '', level: document.querySelector(`[data-add-level="${doc}"]`).value, heading, draft_source: 'added_by_reviewer', decision: 'add', reviewer: state.reviewer}); save(); render(); return;
  }
  if (t.dataset.remove !== undefined) { state.added.splice(Number(t.dataset.remove), 1); save(); render(); }
});
$('#filter-doc').addEventListener('change', render); $('#filter-state').addEventListener('change', render);

function csvText(cols, rows) {
  const q = (v) => '"' + String(v ?? '').replace(/"/g, '""') + '"';
  return '﻿' + [cols.join(','), ...rows.map((r) => cols.map((c) => q(r[c])).join(','))].join('\r\n');
}
function download(name, text) { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], {type: 'text/csv'})); a.download = name; a.click(); }
$('#export').addEventListener('click', () => {
  if (tab === 'questions') {
    download('questions_review.csv', csvText(QCOLS, DATA.questions.map((r) => {
      const s = state.questions[r.qid] || {}; const out = {...r, decision: s.decision || '', reviewer: s.reviewer || '', notes: s.notes || ''};
      for (const f of ['question', 'answer', 'key_facts', 'gold_sentence', 'gold_page']) if (s[f] !== undefined && s[f] !== (r[f] ?? '')) out['edited_' + f] = s[f];
      return out;
    })));
  } else {
    download('sections_review.csv', csvText(SCOLS, [...DATA.sections.map((r) => {
      const s = state.sections[sKey(r)] || {}; const out = {...r, decision: s.decision || '', reviewer: s.reviewer || ''};
      if (s.heading !== undefined && s.heading !== r.heading) out.edited_heading = s.heading;
      if (s.level !== undefined && String(s.level) !== String(r.level)) out.edited_level = s.level;
      return out;
    }), ...state.added]));
  }
});
$('#load').addEventListener('change', async (e) => {
  const text = await e.target.files[0].text(); const rows = parseCsv(text.replace(/^﻿/, ''));
  if (!rows.length) return;
  if ('qid' in rows[0]) rows.forEach((r) => { if (!r.decision) return; const s = (state.questions[r.qid] ||= {}); s.decision = r.decision; s.reviewer = r.reviewer; s.notes = r.notes;
    for (const f of ['question', 'answer', 'key_facts', 'gold_sentence', 'gold_page']) if (r['edited_' + f]) s[f] = r['edited_' + f]; });
  else rows.forEach((r) => { if (r.decision === 'add') { if (!state.added.some((a) => sKey(a) === sKey(r))) state.added.push(r); return; } if (!r.decision) return;
    const s = (state.sections[sKey(r)] ||= {}); s.decision = r.decision; s.reviewer = r.reviewer; if (r.edited_heading) s.heading = r.edited_heading; if (r.edited_level) s.level = r.edited_level; });
  save(); render(); e.target.value = '';
});
function parseCsv(text) {
  const rows = []; let row = [], field = '', quoted = false;
  for (let i = 0; i < text.length; i++) { const c = text[i];
    if (quoted) { if (c === '"' && text[i + 1] === '"') { field += '"'; i++; } else if (c === '"') quoted = false; else field += c; }
    else if (c === '"') quoted = true; else if (c === ',') { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(field); rows.push(row); row = []; field = ''; } else field += c; }
  if (field || row.length) { row.push(field); rows.push(row); }
  const [head, ...body] = rows; return body.filter((r) => r.length > 1).map((r) => Object.fromEntries(head.map((h, i) => [h, r[i] ?? ''])));
}
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
