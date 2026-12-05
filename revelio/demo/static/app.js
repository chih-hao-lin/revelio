'use strict';
/* Revelio interactive demo. One session = a chain of turns (multi-turn: "Continue from result");
   each turn keeps its input, its map (binary, on the h x w token grid), the predicted map and its latest edit. */

const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const MAP_RGB = [255, 140, 0], MAP_A = 0.65, DIM = 0.45;     // the map overlay of the paper's figures
const KEYS = 'abc';
// backend: the local server (NDJSON /api/run) or the Hugging Face Space (the edit runs through
// @gradio/client, so ZeroGPU charges the visitor's own quota); data-store="0": uploads and edits are not kept
const GRADIO = document.body.dataset.backend === 'gradio';
const STORE = document.body.dataset.store !== '0';
const GRADIO_CLIENT = 'https://cdn.jsdelivr.net/npm/@gradio/client@2.9.0/dist/browser.js';

const S = {
  gallery: [], galId: null, sugg: [], suggOpen: false,
  turns: [], ti: -1,
  tool: 'brush', mode: 'add', bsize: 2, showMap: true,
  undo: [], redo: [], ctrl: null, predicting: false,
};
const cur = () => S.turns[S.ti] || null;
const isMulti = () => !!S.gallery.find(g => g.id === S.galId && g.group === 'Multi-turn');

// ------------------------------------------------------------------ utilities
let toastT = null;
function toast(msg, err = false) {
  const t = $('#toast');
  t.textContent = msg; t.className = 'on' + (err ? ' err' : '');
  clearTimeout(toastT); toastT = setTimeout(() => { t.className = ''; }, err ? 5000 : 2500);
}
async function errText(r) {
  let d = r.statusText;
  try { const j = await r.json(); d = j.detail || d; } catch (e) { /* not json */ }
  return typeof d === 'string' ? d : JSON.stringify(d);
}
async function api(path, body) {
  const opt = body instanceof FormData ? {method: 'POST', body}
    : body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {};
  const r = await fetch(path, opt);
  if (!r.ok) throw new Error(await errText(r));
  return r.json();
}
const mapStr = m => Array.from(m, v => (v ? '1' : '0')).join('');
const parseMap = s => Uint8Array.from(s, c => (c === '1' ? 1 : 0));
const support = m => { let n = 0; for (const v of m) n += v; return m.length ? n / m.length : 0; };
const pct = x => (x < 0.1 && x > 0 ? (100 * x).toFixed(1) : Math.round(100 * x)) + '%';

// ------------------------------------------------------------------ gallery / images
async function loadGallery() {
  const g = await api('/api/gallery');
  S.gallery = g.items;
  const groups = [];
  for (const it of g.items) {
    let gr = groups.find(x => x.name === it.group);
    if (!gr) groups.push(gr = {name: it.group, items: []});
    gr.items.push(it);
  }
  $('#gallery').innerHTML = groups.map(gr => `<div class="gal-g"><span class="gl">${esc(gr.name)}</span><div class="row">` +
    gr.items.map(it => `<button class="th" data-id="${esc(it.id)}" title="${esc(it.title + (it.credit ? '\n' + it.credit.text + ', ' + it.credit.license : ''))}"><img src="/gallery/${esc(it.thumb)}" alt="${esc(it.title)}"></button>`).join('') +
    `</div></div>`).join('') +
    `<div class="gal-g"><span class="gl">Yours</span><div class="row"><button class="th up" id="upbtn" title="Upload an image (or drop / paste one anywhere).${STORE ? ' Uploads are stored on our server for research.' : ''}">＋ Upload</button></div></div>` +
    `<input type="file" id="upfile" accept="image/*" hidden>`;
  $('#gallery').onclick = e => {
    const b = e.target.closest('.th');
    if (!b) return;
    if (b.id === 'upbtn') return $('#upfile').click();
    pickGallery(b.dataset.id);
  };
  $('#upfile').onchange = e => { if (e.target.files[0]) upload(e.target.files[0]); e.target.value = ''; };
}

function markGallery() {
  document.querySelectorAll('#gallery .th[data-id]').forEach(b => b.classList.toggle('on', b.dataset.id === S.galId));
}

async function pickGallery(id) {
  const it = S.gallery.find(x => x.id === id);
  S.galId = id; markGallery();
  setLoading(true);
  try {
    const info = await api('/api/image', {gallery: id});
    newSession(info, it.suggestions || []);
    const s0 = S.sugg[0];
    if (s0) { $('#prompt').value = s0.prompt; $('#seed').value = s0.seed; }
    autosize(); renderAll();
    $('#prompt').focus();
  } catch (e) { toast(e.message, true); } finally { setLoading(false); }
}

async function upload(file) {
  if (!file || !file.type.startsWith('image/')) return toast('Not an image', true);
  S.galId = null; markGallery();
  setLoading(true);
  const fd = new FormData(); fd.append('file', file);
  try {
    const info = await api('/api/image', fd);
    newSession(info, []);
    $('#prompt').value = ''; autosize(); renderAll(); $('#prompt').focus();
    toast(`Uploaded: ${info.W} × ${info.H} px as the model sees it.${STORE ? ' Uploads are stored for research.' : ''}`);
  } catch (e) { toast(e.message, true); } finally { setLoading(false); }
}

function setLoading(on) { S.loading = on; $('#stageL').classList.toggle('running', on); $('#busyL .bt').textContent = on ? 'Loading the image…' : 'Predicting the edit map…'; }

function mkTurn(info) {
  return {...info, map: new Uint8Array(info.w * info.h), origin: 'none', predMap: null, result: null,
    prompt: '', seed: +$('#seed').value || 0};
}
function newSession(info, sugg) {
  if (S.ctrl) S.ctrl.abort();
  S.turns = [mkTurn(info)]; S.ti = 0; S.sugg = sugg; S.suggOpen = false;
  S.undo = []; S.redo = [];
}

// ------------------------------------------------------------------ rendering
function renderAll() { layout(); renderImages(); renderCredit(); drawMap(); renderBadge(); renderSugg(); renderHist(); renderStale(); }

function layout() {
  const T = cur();
  const ar = T ? T.W / T.H : 1;
  // images as large as fit with the gallery above and the prompt bar below on one screen
  const chrome = 48 + $('#gallery').offsetHeight + 300;
  const maxH = Math.max(240, window.innerHeight - chrome);
  for (const id of ['#stageL', '#stageR']) {
    const st = $(id), box = st.parentElement;
    const w = Math.min(box.clientWidth, maxH * ar);
    st.style.width = w + 'px'; st.style.aspectRatio = `${ar}`;
  }
  const cv = $('#cvCur'), r = $('#stageL').getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
}

function renderImages() {
  const T = cur();
  const L = $('#stageL'), R = $('#stageR');
  L.classList.toggle('has', !!T); L.classList.toggle('noimg', !T);
  if (T) { if ($('#imgIn').getAttribute('src') !== T.view) $('#imgIn').src = T.view; } else $('#imgIn').removeAttribute('src');
  const res = T && T.result;
  R.classList.toggle('has', !!res);
  if (res) { if ($('#imgOut').getAttribute('src') !== res.url) $('#imgOut').src = res.url; } else $('#imgOut').removeAttribute('src');
  $('#dl').href = res ? res.url : '#'; $('#dl').setAttribute('aria-disabled', !res);
  $('#cont').disabled = !res;
  $('#tinfo').textContent = res ? timing(res) : '';
  $('#tools').classList.toggle('off', !T || S.predicting);
}

// source and license of the gallery image the session started from (uploads have none)
function creditHTML(c) {
  const lic = c.license_url ? `<a href="${esc(c.license_url)}" target="_blank" rel="noopener">${esc(c.license)}</a>` : esc(c.license);
  return `<a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.text)}</a> · ${lic}` +
    (c.note ? ` · ${esc(c.note)}` : '');
}
function renderCredit() {
  const it = S.galId && S.gallery.find(g => g.id === S.galId);
  const c = it && it.credit;
  $('#credit').innerHTML = c ? `Image: ${creditHTML(c)}. Edits shown here are modified versions.` : '';
}

function timing(r) {
  const t = r.times || {};
  const parts = [];
  if (t.predict != null) parts.push(`map ${t.predict.toFixed(2)} s`);
  if (t.execute != null) parts.push(`edit ${(t.execute + (t.decode || 0)).toFixed(2)} s`);
  parts.push(`${pct(r.support)} of tokens`);
  return parts.join(' · ');
}

function drawMap() {
  const T = cur(), cv = $('#cvMap');
  const on = T && S.showMap && T.origin !== 'none';
  $('#imgIn').classList.toggle('dim', !!on);
  if (!T) { cv.width = 1; cv.height = 1; cv.getContext('2d').clearRect(0, 0, 1, 1); return; }
  cv.width = T.w; cv.height = T.h;
  const ctx = cv.getContext('2d'), im = ctx.createImageData(T.w, T.h);
  if (on) for (let i = 0; i < T.map.length; i++) if (T.map[i]) {
    im.data[4 * i] = MAP_RGB[0]; im.data[4 * i + 1] = MAP_RGB[1]; im.data[4 * i + 2] = MAP_RGB[2]; im.data[4 * i + 3] = Math.round(MAP_A * 255);
  }
  ctx.putImageData(im, 0, 0);
  $('#viewtog').classList.toggle('on', !S.showMap);
}

function renderBadge() {
  const T = cur(), b = $('#badge');
  const o = T ? T.origin : 'none';
  b.className = 'badge ' + o;
  b.textContent = o === 'none' ? 'no map' : `${{pred: 'predicted', edited: 'edited', drawn: 'drawn'}[o]} · ${pct(support(T.map))}`;
  $('#reset').disabled = !T || !(T.predMap && o === 'edited');
  $('#undo').disabled = !S.undo.length; $('#redo').disabled = !S.redo.length;
  $('#repred').disabled = !T;
  const n = $('#mapnote');
  if (!T) n.innerHTML = '';
  else if (o === 'edited' || o === 'drawn') n.innerHTML = '<b>Your map is used:</b> Edit re-runs only the editor on it, also for a new seed or instruction. Predict map discards it.';
  else if (o === 'pred') n.textContent = 'Predicted map. Change it with the tools to control where the edit happens; a new instruction or seed predicts a new map.';
  else n.textContent = 'Edit predicts the map first. Or draw your own map on the input.';
}

function renderSugg() {
  const el = $('#sugg');
  if (!S.sugg.length) { el.innerHTML = ''; return; }
  const multi = isMulti();
  const lim = S.suggOpen ? S.sugg.length : 5;
  const p = $('#prompt').value.trim(), sd = +$('#seed').value;
  el.innerHTML = `<span class="sl">${multi ? 'Paper turns' : (S.gallery.find(g => g.id === S.galId) || {}).group === 'Landmarks' ? 'Examples' : 'Paper examples'}</span>` + S.sugg.slice(0, lim).map((s, i) =>
    `<button class="chip${s.prompt === p && s.seed === sd ? ' on' : ''}" data-i="${i}" title="${esc(s.prompt)} (seed ${s.seed})">${multi ? `${i + 1}. ` : ''}${esc(s.prompt)}<span class="s">seed ${s.seed}</span></button>`).join('') +
    (S.sugg.length > 5 ? `<button class="chip more" data-more="1">${S.suggOpen ? 'fewer' : `+${S.sugg.length - 5} more`}</button>` : '');
}
$('#sugg').onclick = e => {
  const b = e.target.closest('.chip');
  if (!b) return;
  if (b.dataset.more) { S.suggOpen = !S.suggOpen; return renderSugg(); }
  const s = S.sugg[+b.dataset.i];
  $('#prompt').value = s.prompt; $('#seed').value = s.seed; autosize(); renderSugg(); renderStale(); $('#prompt').focus();
};

function renderHist() {
  const el = $('#hist');
  if (S.turns.length < 2 && !(cur() && cur().result)) { el.innerHTML = ''; return; }
  el.innerHTML = S.turns.map((t, i) => `<button class="ht${i === S.ti ? ' on' : ''}" data-i="${i}" title="${esc(t.result ? t.result.prompt : 'not edited yet')}">` +
    `<img src="${esc(t.result ? t.result.url : t.view)}" alt=""><div class="n">Turn ${i + 1}${t.result ? '' : ' · input'}</div>` +
    `<div class="p">${t.result ? esc(t.result.prompt) : '&nbsp;'}</div></button>`).join('');
}
$('#hist').onclick = e => {
  const b = e.target.closest('.ht');
  if (!b) return;
  switchTurn(+b.dataset.i);
};
function switchTurn(i) {
  if (i === S.ti) return;
  saveFields();
  S.ti = i; S.undo = []; S.redo = [];
  const T = cur();
  if (T.result) { $('#prompt').value = T.result.prompt; $('#seed').value = T.result.seed; }
  else { $('#prompt').value = T.prompt; $('#seed').value = T.seed; }
  autosize(); renderAll();
}
function saveFields() { const T = cur(); if (T) { T.prompt = $('#prompt').value; T.seed = +$('#seed').value || 0; } }

function renderStale() {
  const T = cur(), r = T && T.result, el = $('#stale');
  if (!r) { el.textContent = ''; return; }
  const why = [];
  if ($('#prompt').value.trim() !== r.prompt) why.push('instruction');
  if ((+$('#seed').value || 0) !== r.seed) why.push('seed');
  if (mapStr(T.map) !== r.map) why.push('map');
  el.textContent = why.length ? `${why.join(', ')} changed: press Enter` : '';
}

// ------------------------------------------------------------------ run
function setRunning(on, predicting) {
  S.predicting = on && predicting;
  $('#stageL').classList.toggle('running', S.predicting);
  $('#stageR').classList.toggle('running', on);
  $('#busyR .bt').textContent = predicting ? 'Waiting for the map…' : 'Editing…';
  $('#busyL .bt').textContent = 'Predicting the edit map…';
  $('#tools').classList.toggle('off', !cur() || S.predicting);
}

async function run({forcePredict = false} = {}) {
  const T = cur();
  if (S.loading) return toast('Still loading the image…');
  if (!T) return toast('Pick an image first');
  const prompt = $('#prompt').value.trim();
  if (!prompt) { const p = $('#prompt'); p.classList.remove('shake'); void p.offsetWidth; p.classList.add('shake'); p.focus(); return; }
  let seed = parseInt($('#seed').value, 10);
  if (!(seed >= 0)) seed = 0;
  $('#seed').value = seed;
  const useMap = !forcePredict && (T.origin === 'edited' || T.origin === 'drawn');
  if (useMap && !T.map.some(v => v)) return toast('The map is empty: draw where to edit, or press Predict map', true);
  if (S.ctrl) S.ctrl.abort();
  const ctrl = S.ctrl = new AbortController();
  T.prompt = prompt; T.seed = seed;
  setRunning(true, !useMap);
  try {
    const body = {image: T.image, prompt, seed, map: useMap ? mapStr(T.map) : null};
    if (GRADIO) { await runGradio(T, body, ctrl); return; }
    const r = await fetch('/api/run', {method: 'POST', headers: {'Content-Type': 'application/json'}, signal: ctrl.signal,
      body: JSON.stringify(body)});
    if (!r.ok) throw new Error(await errText(r));
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const {done, value} = await rd.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 1);
        if (line.trim() && S.ctrl === ctrl) onEvent(T, JSON.parse(line));
      }
    }
  } catch (e) {
    if (e.name !== 'AbortError') toast(e.message, true);
  } finally {
    if (S.ctrl === ctrl) { S.ctrl = null; setRunning(false); }
  }
}

let gradioApp = null;
async function runGradio(T, body, ctrl) {
  if (!gradioApp) {
    const {Client} = await import(GRADIO_CLIENT);
    gradioApp = await Client.connect(location.origin, {events: ['status', 'data']});
  }
  const app = gradioApp;
  const job = app.submit('/run', {image: body.image, prompt: body.prompt, seed: body.seed, map: body.map || ''});
  // The client's cancel also closes its session's shared event stream, which leaves every later job of that
  // session without results: the next run connects with a fresh client (and session).
  ctrl.signal.addEventListener('abort', () => {
    if (gradioApp === app) gradioApp = null;
    Promise.resolve().then(() => job.cancel()).catch(() => {});
  });
  for await (const m of job) {
    if (S.ctrl !== ctrl) break;
    if (m.type === 'data') onEvent(T, m.data[0]);
    else if (m.type === 'status') {
      const st = m.stage || m.status;
      if (st === 'pending' && m.position != null) onEvent(T, {type: 'queue', position: m.position});
      else if (st === 'error') throw new Error(m.message || 'Something went wrong on the server. Please try again.');
    }
  }
}

function onEvent(T, ev) {
  if (ev.type === 'map') {
    $('#busyL .bt').textContent = 'Predicting the edit map…';
    const m = parseMap(ev.map);
    if (T === cur() && T.origin !== 'none') pushUndo();
    T.predMap = m; T.map = m.slice(); T.origin = 'pred';
    S.predicting = false;
    $('#stageL').classList.remove('running'); $('#busyR .bt').textContent = 'Editing…';
    $('#tools').classList.remove('off');
    if (T === cur()) { drawMap(); renderBadge(); }
  } else if (ev.type === 'edit') {
    T.result = {result: ev.result, url: ev.url, prompt: ev.prompt, seed: ev.seed, map: ev.map, support: ev.support,
      times: ev.times, user: ev.user_map};
    const img = new Image();
    img.onload = () => { if (T === cur()) { renderImages(); renderHist(); renderStale(); renderBadge(); } };
    img.onerror = () => toast('Could not load the edit image', true);
    img.src = ev.url;
  } else if (ev.type === 'queue') {
    const msg = ev.position > 0 ? `In the queue: ${ev.position} edit${ev.position > 1 ? 's' : ''} ahead of you…` : 'Starting…';
    $('#busyR .bt').textContent = msg;
    if (S.predicting) $('#busyL .bt').textContent = msg;
  } else if (ev.type === 'error') {
    toast(ev.error, true);
  }
}

async function cont() {
  const T = cur();
  if (!T || !T.result) return;
  saveFields();
  try {
    const info = await api('/api/image', {result: T.result.result});
    S.turns = S.turns.slice(0, S.ti + 1);
    S.turns.push(mkTurn(info)); S.ti++;
    S.undo = []; S.redo = [];
    const s = S.sugg[S.ti];
    if (isMulti() && s) { $('#prompt').value = s.prompt; $('#seed').value = s.seed; } else $('#prompt').value = '';
    autosize(); renderAll(); $('#prompt').focus();
  } catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ map editing
function pushUndo() {
  const T = cur();
  S.undo.push({map: T.map.slice(), origin: T.origin});
  if (S.undo.length > 100) S.undo.shift();
  S.redo = [];
}
function touched() {
  const T = cur();
  T.origin = (T.origin === 'pred' || T.origin === 'edited') ? 'edited' : 'drawn';
  drawMap(); renderBadge(); renderStale();
}
function undo(redo = false) {
  const T = cur(), a = redo ? S.redo : S.undo, b = redo ? S.undo : S.redo;
  if (!T || !a.length) return;
  b.push({map: T.map.slice(), origin: T.origin});
  const s = a.pop();
  T.map = s.map; T.origin = s.origin;
  drawMap(); renderBadge(); renderStale();
}
function morph(grow) {
  const T = cur();
  if (!T) return;
  pushUndo();
  const {w, h} = T, src = T.map, out = new Uint8Array(src.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = grow ? 0 : 1;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx;
      const s = (yy < 0 || yy >= h || xx < 0 || xx >= w) ? (grow ? 0 : 1) : src[yy * w + xx];
      v = grow ? Math.max(v, s) : Math.min(v, s);
    }
    out[y * w + x] = v;
  }
  T.map = out; touched();
}
$('#grow').onclick = () => morph(true);
$('#shrink').onclick = () => morph(false);
$('#invert').onclick = () => { const T = cur(); if (!T) return; pushUndo(); T.map = T.map.map(v => 1 - v); touched(); };
$('#clear').onclick = () => { const T = cur(); if (!T) return; pushUndo(); T.map = new Uint8Array(T.map.length); T.origin = 'drawn'; drawMap(); renderBadge(); renderStale(); };
$('#reset').onclick = () => { const T = cur(); if (!T || !T.predMap) return; pushUndo(); T.map = T.predMap.slice(); T.origin = 'pred'; drawMap(); renderBadge(); renderStale(); };
$('#undo').onclick = () => undo(false);
$('#redo').onclick = () => undo(true);

function setTool(t) {
  S.tool = t;
  document.querySelectorAll('#toolseg button').forEach(b => b.classList.toggle('on', b.dataset.tool === t));
  $('#stageL').classList.toggle('t-move', t === 'move'); $('#stageL').classList.toggle('t-scale', t === 'scale');
  $('#modeseg').style.visibility = (t === 'move' || t === 'scale') ? 'hidden' : '';
  drawCursor(null);
}
function setMode(m) { S.mode = m; document.querySelectorAll('#modeseg button').forEach(b => b.classList.toggle('on', b.dataset.mode === m)); }
function setSize(v) { S.bsize = Math.min(12, Math.max(0.5, v)); $('#bsize').value = S.bsize; $('#bsizev').textContent = S.bsize; drawCursor(lastPt); }
$('#toolseg').onclick = e => { const b = e.target.closest('button'); if (b) setTool(b.dataset.tool); };
$('#modeseg').onclick = e => { const b = e.target.closest('button'); if (b) setMode(b.dataset.mode); };
$('#bsize').oninput = e => setSize(+e.target.value);

function tokPt(e) {
  const T = cur(), r = $('#stageL').getBoundingClientRect();
  return {x: (e.clientX - r.left) / r.width * T.w, y: (e.clientY - r.top) / r.height * T.h, cx: e.clientX, cy: e.clientY, alt: e.altKey, shift: e.shiftKey};
}
function stamp(m, T, px, py, r, val) {
  const {w, h} = T;
  for (let y = Math.max(0, Math.floor(py - r - 1)); y <= Math.min(h - 1, Math.ceil(py + r + 1)); y++)
    for (let x = Math.max(0, Math.floor(px - r - 1)); x <= Math.min(w - 1, Math.ceil(px + r + 1)); x++) {
      const dx = x + 0.5 - px, dy = y + 0.5 - py;
      if (dx * dx + dy * dy <= r * r) m[y * w + x] = val;
    }
  const fx = Math.floor(px), fy = Math.floor(py);
  if (fx >= 0 && fx < w && fy >= 0 && fy < h) m[fy * w + fx] = val;     // at least the token under the cursor
}
function shapeBox(a, b) {
  let x0 = Math.min(a.x, b.x), x1 = Math.max(a.x, b.x), y0 = Math.min(a.y, b.y), y1 = Math.max(a.y, b.y);
  if (b.shift) {      // square / circle
    const s = Math.max(x1 - x0, y1 - y0);
    x0 = b.x < a.x ? a.x - s : a.x; x1 = x0 + s; y0 = b.y < a.y ? a.y - s : a.y; y1 = y0 + s;
  }
  return {x0, x1, y0, y1};
}
function fillShape(m, T, a, b, kind, val) {
  const {x0, x1, y0, y1} = shapeBox(a, b), {w, h} = T;
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, rx = Math.max((x1 - x0) / 2, 1e-6), ry = Math.max((y1 - y0) / 2, 1e-6);
  let any = false;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const px = x + 0.5, py = y + 0.5;
    const inside = kind === 'rect' ? (px >= x0 && px <= x1 && py >= y0 && py <= y1)
      : (((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1);
    if (inside) { m[y * w + x] = val; any = true; }
  }
  if (!any) stamp(m, T, cx, cy, 0, val);
}
function moved(base, T, dx, dy) {
  const {w, h} = T, out = new Uint8Array(base.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const sx = x - dx, sy = y - dy;
    if (sx >= 0 && sx < w && sy >= 0 && sy < h) out[y * w + x] = base[sy * w + sx];
  }
  return out;
}
function scaled(base, T, s) {
  const {w, h} = T;
  let n = 0, cx = 0, cy = 0;
  for (let i = 0; i < base.length; i++) if (base[i]) { n++; cx += i % w; cy += Math.floor(i / w); }
  if (!n) return base.slice();
  cx /= n; cy /= n;
  const out = new Uint8Array(base.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const sx = Math.round(cx + (x - cx) / s), sy = Math.round(cy + (y - cy) / s);
    if (sx >= 0 && sx < w && sy >= 0 && sy < h) out[y * w + x] = base[sy * w + sx];
  }
  return out;
}

let drag = null, lastPt = null;
const stL = $('#stageL');
stL.addEventListener('contextmenu', e => e.preventDefault());
stL.addEventListener('pointerdown', e => {
  const T = cur();
  if (!T || S.predicting || (e.button !== 0 && e.button !== 2)) return;
  e.preventDefault();
  stL.setPointerCapture(e.pointerId);
  const p = tokPt(e);
  const val = ((S.mode === 'add') !== (e.altKey || e.button === 2)) ? 1 : 0;
  pushUndo();
  S.showMap = true;
  drag = {p0: p, last: p, val, base: T.map.slice()};
  if (S.tool === 'brush') { stamp(T.map, T, p.x, p.y, S.bsize / 2, val); touched(); }
});
stL.addEventListener('pointermove', e => {
  const T = cur();
  if (!T) return;
  const p = tokPt(e);
  lastPt = p;
  if (drag) {
    if (S.tool === 'brush') {
      const d = Math.hypot(p.x - drag.last.x, p.y - drag.last.y), r = S.bsize / 2, n = Math.max(1, Math.ceil(d / Math.max(0.25, r / 2)));
      for (let i = 1; i <= n; i++) stamp(T.map, T, drag.last.x + (p.x - drag.last.x) * i / n, drag.last.y + (p.y - drag.last.y) * i / n, r, drag.val);
      drag.last = p; touched();
    } else if (S.tool === 'move') {
      T.map = moved(drag.base, T, Math.round(p.x - drag.p0.x), Math.round(p.y - drag.p0.y)); touched();
    } else if (S.tool === 'scale') {
      T.map = scaled(drag.base, T, Math.exp((p.cx - drag.p0.cx) / 160)); touched();
    } else drag.last = p;
  }
  drawCursor(p);
});
function endDrag() {
  const T = cur();
  if (!drag || !T) { drag = null; return; }
  if (S.tool === 'rect' || S.tool === 'ellipse') { fillShape(T.map, T, drag.p0, drag.last, S.tool, drag.val); touched(); }
  if (mapStr(drag.base) === mapStr(T.map)) S.undo.pop();      // nothing changed: no undo step
  drag = null; drawCursor(lastPt); renderBadge();
}
stL.addEventListener('pointerup', endDrag);
stL.addEventListener('pointercancel', endDrag);
stL.addEventListener('pointerleave', () => { if (!drag) { lastPt = null; drawCursor(null); } });

function drawCursor(p) {
  const cv = $('#cvCur'), ctx = cv.getContext('2d'), T = cur();
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!T || !p) return;
  const sx = cv.width / T.w, sy = cv.height / T.h, dpr = window.devicePixelRatio || 1;
  ctx.lineWidth = 1.5 * dpr;
  const erase = (S.mode === 'sub') !== !!p.alt;
  ctx.strokeStyle = erase ? '#56B4E9' : '#ffd8a8';
  if (S.tool === 'brush') {
    ctx.beginPath(); ctx.ellipse(p.x * sx, p.y * sy, Math.max(S.bsize / 2 * sx, 3), Math.max(S.bsize / 2 * sy, 3), 0, 0, 2 * Math.PI); ctx.stroke();
  } else if (drag && (S.tool === 'rect' || S.tool === 'ellipse')) {
    const {x0, x1, y0, y1} = shapeBox(drag.p0, p);
    ctx.setLineDash([6 * dpr, 4 * dpr]); ctx.beginPath();
    if (S.tool === 'rect') ctx.rect(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy);
    else ctx.ellipse((x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy, (x1 - x0) / 2 * sx, (y1 - y0) / 2 * sy, 0, 0, 2 * Math.PI);
    ctx.stroke(); ctx.setLineDash([]);
  }
}

// ------------------------------------------------------------------ lightbox (a input, b map, c edit)
let lb = null;
function mapPanel(T) {
  const img = $('#imgIn');
  const c = document.createElement('canvas');
  c.width = T.W; c.height = T.H;
  const ctx = c.getContext('2d');
  ctx.drawImage(img, 0, 0, T.W, T.H);
  const d = ctx.getImageData(0, 0, T.W, T.H), a = d.data;
  for (let y = 0; y < T.H; y++) {
    const ty = Math.floor(y / 16) * T.w;
    for (let x = 0; x < T.W; x++) {
      const i = 4 * (y * T.W + x);
      let v = (a[i] + a[i + 1] + a[i + 2]) / 3 * DIM;
      if (T.map[ty + Math.floor(x / 16)]) {
        a[i] = v * (1 - MAP_A) + MAP_RGB[0] * MAP_A; a[i + 1] = v * (1 - MAP_A) + MAP_RGB[1] * MAP_A; a[i + 2] = v * (1 - MAP_A) + MAP_RGB[2] * MAP_A;
      } else { a[i] = a[i + 1] = a[i + 2] = v; }
    }
  }
  ctx.putImageData(d, 0, 0);
  return c.toDataURL('image/png');
}
function lbItems(T) {
  return [{label: 'Input', src: T.view},
    {label: T.origin === 'none' ? 'Edit map (none yet)' : `Edit map (${T.origin}, ${pct(support(T.map))} of tokens)`, src: T.origin === 'none' ? null : 'map'},
    {label: 'Edit', src: T.result ? T.result.url : null}];
}
function openLB(c) {
  const T = cur();
  if (!T) return;
  const items = lbItems(T);
  if (!items[c].src) return;
  lb = {c};
  const src = items[c].src === 'map' ? mapPanel(T) : items[c].src;
  $('#lbw').innerHTML = `<img src="${src}" alt="">`;
  const prompt = T.result ? T.result.prompt : $('#prompt').value.trim();
  $('#lbc').innerHTML = `${prompt ? `<span class="p">“${esc(prompt)}”</span>` : ''}${KEYS[c]} · ${esc(items[c].label)}${T.result && c === 2 ? ` · seed ${T.result.seed}` : ''}`;
  $('#lbk').innerHTML = items.map((x, i) => `<button data-c="${i}" title="${esc(x.label)}"${i === c ? ' class="on"' : ''}${x.src ? '' : ' disabled'}>${KEYS[i]}</button>`).join('');
  $('#lb').style.display = 'flex';
}
function closeLB() { $('#lb').style.display = 'none'; $('#lbw').innerHTML = ''; lb = null; }
function stepLB(d) {
  const items = lbItems(cur());
  let c = lb.c;
  for (let k = 0; k < 3; k++) { c = (c + d + 3) % 3; if (items[c].src) return openLB(c); }
}
$('#lbk').onclick = e => { e.stopPropagation(); const b = e.target.closest('button'); if (b && !b.disabled) openLB(+b.dataset.c); };
$('#lb').onclick = e => { if (e.target.closest('#lbk')) return; closeLB(); };
$('#openA').onclick = () => openLB(cur() && cur().origin !== 'none' && S.showMap ? 1 : 0);
$('#openC').onclick = () => openLB(2);
$('#stageR').onclick = () => openLB(2);

// ------------------------------------------------------------------ prompt bar, seed
function autosize() { const p = $('#prompt'); p.style.height = 'auto'; p.style.height = Math.min(140, p.scrollHeight + 2) + 'px'; }
$('#prompt').addEventListener('input', () => { autosize(); renderSugg(); renderStale(); });
$('#prompt').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); run(); }
  if (e.key === 'Escape') e.target.blur();
});
$('#seed').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); run(); } });
$('#seed').addEventListener('input', () => { renderSugg(); renderStale(); });
function bumpSeed(d) { const s = Math.max(0, (parseInt($('#seed').value, 10) || 0) + d); $('#seed').value = s; renderSugg(); run(); }
function dice() { $('#seed').value = Math.floor(Math.random() * 100000); renderSugg(); run(); }
$('#seedm').onclick = () => bumpSeed(-1);
$('#seedp').onclick = () => bumpSeed(1);
$('#dice').onclick = dice;
$('#run').onclick = () => run();
$('#repred').onclick = () => run({forcePredict: true});
$('#cont').onclick = cont;
$('#viewtog').onclick = () => { S.showMap = !S.showMap; drawMap(); };

// ------------------------------------------------------------------ keys
document.addEventListener('keydown', e => {
  if (lb) {
    const k = e.key, ki = KEYS.indexOf(k.toLowerCase());
    if (k === 'Escape') closeLB();
    else if (k === 'ArrowRight') stepLB(1);
    else if (k === 'ArrowLeft') stepLB(-1);
    else if (ki >= 0) openLB(ki);
    e.preventDefault(); return;
  }
  if ($('#help').classList.contains('on')) { $('#help').classList.remove('on'); e.preventDefault(); return; }
  const tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'textarea' || tag === 'input') return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); return undo(e.shiftKey); }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') { e.preventDefault(); return undo(true); }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key;
  const tools = {b: 'brush', r: 'rect', o: 'ellipse', m: 'move', s: 'scale'};
  if (tools[k.toLowerCase()] && !e.shiftKey) setTool(tools[k.toLowerCase()]);
  else if (k === 'x' || k === 'X') setMode(S.mode === 'add' ? 'sub' : 'add');
  else if (k === '[') setSize(S.bsize - 0.5);
  else if (k === ']') setSize(S.bsize + 0.5);
  else if (k === 'v' || k === 'V') { S.showMap = !S.showMap; drawMap(); }
  else if (k === 'n' || k === 'N') dice();
  else if (k === 'a' || k === 'A') openLB(0);
  else if (k === 'c' || k === 'C') openLB(2);
  else if (k === 'Enter') run();
  else if (k === '?') $('#help').classList.add('on');
  else if (k === '/') { e.preventDefault(); $('#prompt').focus(); }
  else return;
  e.preventDefault();
});
// "b" opens the map in the lightbox, but B is also the brush key: Shift+B / the ⤢ button open the map
document.addEventListener('keydown', e => {
  if (!lb && e.key === 'B' && e.shiftKey && !['textarea', 'input'].includes((e.target.tagName || '').toLowerCase())) openLB(1);
});
$('#helpbtn').onclick = () => $('#help').classList.add('on');
$('#help').onclick = () => $('#help').classList.remove('on');

// ------------------------------------------------------------------ drop / paste
let dragN = 0;
window.addEventListener('dragenter', e => { if ([...e.dataTransfer.types].includes('Files')) { dragN++; $('#drop').classList.add('on'); } });
window.addEventListener('dragleave', () => { if (--dragN <= 0) { dragN = 0; $('#drop').classList.remove('on'); } });
window.addEventListener('dragover', e => e.preventDefault());
window.addEventListener('drop', e => {
  e.preventDefault(); dragN = 0; $('#drop').classList.remove('on');
  const f = [...e.dataTransfer.files].find(f => f.type.startsWith('image/'));
  if (f) upload(f);
});
window.addEventListener('paste', e => {
  const f = [...(e.clipboardData || {}).files || []].find(f => f.type.startsWith('image/'));
  if (f) { e.preventDefault(); upload(f); }
});

// ------------------------------------------------------------------ server status
async function poll() {
  const el = $('#srv');
  if (GRADIO) { el.className = 'srv ok'; el.querySelector('.t').textContent = 'ZeroGPU'; return; }
  try {
    const i = await api('/api/info');
    const busy = i.status === 'busy';
    el.className = 'srv ' + (busy ? 'busy' : 'ok');
    el.querySelector('.t').textContent = busy ? (i.queue > 1 ? `busy · ${i.queue} edits queued` : 'busy') : 'ready';
    el.title = `${i.served} edits served`;
  } catch (e) { el.className = 'srv down'; el.querySelector('.t').textContent = 'offline'; }
}

window.addEventListener('resize', () => { layout(); drawCursor(null); });
new ResizeObserver(() => { layout(); }).observe($('.panes'));

(async () => {
  setTool('brush'); setSize(2); renderAll();
  if (!STORE) {
    const meta = document.body.dataset.log === 'meta';
    $('#privacy').innerHTML = '<b>Research demo.</b> ' + (meta
      ? 'Uploaded images and edits are not stored. To study how the model is used, we log instructions, seeds and ' +
        'timings (no images, no IP addresses), so please do not type personal information.'
      : 'Uploads, instructions and edits are not stored.') +
      (document.body.dataset.filter !== '0' ? ' Uploads and edits pass an automatic content filter.' : '') +
      (GRADIO ? ' Edits use your Hugging Face ZeroGPU quota: log in for more.' : '');
    $('#drop .small').textContent = 'uploads are not stored';
  }
  poll(); if (!GRADIO) setInterval(poll, 4000);
  try {
    await loadGallery();
    const first = (location.hash.match(/img=([\w-]+)/) || [])[1] || (S.gallery[0] && S.gallery[0].id);
    if (first) await pickGallery(first);
  } catch (e) { toast('Could not load the gallery: ' + e.message, true); }
})();
