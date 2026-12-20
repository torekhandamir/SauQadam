// SauQadam демо: заранее рассчитанные результаты (assets/results.js), имитация анализа и карточка результата.
(() => {
 const DATA = window.SAUQADAM_DEMO || [];
 const $ = id => document.getElementById(id);
 const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
 const num = (v, d = 0) => Number(v).toLocaleString('ru-RU', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
 const sec = v => num(v, v < 10 ? 1 : 0) + ' с';
 const ARC = 252;
 const LABEL = { lame: 'хромает', healthy: 'здорова' };
 const STATUS = { norm: 'в норме', edge: 'на границе нормы', lame_side: 'как у хромых', other_side: 'вне нормы' };
 const STEPS = ['Ищу корову…', 'Ставлю 39 точек…', 'Считаю походку…', 'Готово'];

 // цвет ячейки шкалы: зелёный -> жёлтый -> красный
 const stops = [[62, 155, 99], [226, 179, 60], [210, 81, 63]];
 function cellColor(i) {
  const t = i / 9, k = t < .5 ? 0 : 1, f = t < .5 ? t * 2 : (t - .5) * 2;
  const c = stops[k].map((v, j) => Math.round(v + (stops[k + 1][j] - v) * f));
  return `rgb(${c})`;
 }
 const setArc = (path, score) => { path.style.strokeDashoffset = ARC * (1 - (score || 0) / 10); };

 // ---------- первый экран: карточки из примера с наивысшим баллом ----------
 function showcase() {
  const r = [...DATA].filter(d => d.answered).sort((a, b) => b.score - a.score)[0];
  if (!r) return;
  $('scScore').textContent = r.score;
  $('scCap').textContent = r.level_text;
  $('scImg').src = r.poster;
  requestAnimationFrame(() => setTimeout(() => setArc($('scArc'), r.score), 300));
  const rows = $('scRows');
  r.features.forEach(f => {
   const lo = Math.min(f.norm_lo, f.value, f.lame_median), hi = Math.max(f.norm_hi, f.value, f.lame_median);
   const row = el('div', 'sc-row');
   row.append(el('span', null, f.name), el('em', null, num(f.value, f.digits) + (f.unit === '°' ? '°' : '%')));
   const bar = el('i'), fill = el('b');
   fill.style.width = (20 + 75 * (f.value - lo) / ((hi - lo) || 1)) + '%';
   bar.append(fill); row.append(bar); rows.append(row);
  });
 }

 // ---------- выбор ролика ----------
 let timer = null, current = null;
 function clips() {
  const box = $('clips');
  DATA.forEach((d, i) => {
   const b = el('button', 'clip');
   b.type = 'button'; b.setAttribute('role', 'listitem'); b.setAttribute('aria-pressed', 'false'); b.dataset.id = d.id;
   const img = el('img'); img.src = d.poster; img.alt = ''; img.loading = 'lazy';
   const t = el('div');
   t.append(el('b', null, d.title || 'Корова ' + (i + 1)), el('span', null, (d.subtitle ? d.subtitle + ' · ' : '') + sec(d.duration_s)));
   b.append(img, t);
   b.onclick = () => start(d, b);
   box.append(b);
  });
  $('upload').onchange = e => { $('uploadMsg').hidden = false; e.target.value = ''; };
  $('again').onclick = () => { reset(); document.querySelector('.clip')?.focus(); $('demo').scrollIntoView({ behavior: 'smooth' }); };
 }

 function reset() {
  clearTimeout(timer); cancelAnimationFrame(timer);
  current = null;
  document.querySelectorAll('.clip').forEach(c => c.setAttribute('aria-pressed', 'false'));
  $('stageEmpty').hidden = false; $('run').hidden = true; $('result').hidden = true;
  $('runVideo').pause(); $('resVideo').pause();
 }

 // ---------- имитация анализа: 8–12 с, доли этапов как на сервере ----------
 function start(d, btn) {
  reset();
  current = d;
  $('uploadMsg').hidden = true;
  btn.setAttribute('aria-pressed', 'true');
  $('stageEmpty').hidden = true; $('run').hidden = false;
  const v = $('runVideo'); v.src = d.video; v.parentNode.style.aspectRatio = d.width + '/' + d.height; v.play().catch(() => {});
  if (matchMedia('(max-width:960px)').matches) $('stage').scrollIntoView({ behavior: 'smooth', block: 'start' });

  const real = d.stages.map(s => Math.max(s.seconds, .1));
  const total = Math.min(11, Math.max(8, d.total_s * .4)) * 1000;
  const sum = real.reduce((a, b) => a + b, 0);
  const share = real.map(s => Math.max(.18, s / sum));
  const norm = share.reduce((a, b) => a + b, 0) * 1.06;        // последние 6% — «Готово»
  const ends = []; share.reduce((acc, s) => (ends.push((acc + s) / norm), acc + s), 0);

  const list = $('steps'); list.innerHTML = '';
  const items = STEPS.map(s => { const li = el('li'); li.append(el('span', null, s), el('small')); list.append(li); return li; });
  const t0 = performance.now();
  const tick = now => {
   if (current !== d) return;
   const p = Math.min(1, (now - t0) / total);
   const eased = p;
   const stage = ends.findIndex(e => eased < e);
   const k = stage < 0 ? 3 : stage;
   items.forEach((li, i) => {
    li.className = i < k ? 'done' : i === k ? 'on' : '';
    li.lastChild.textContent = i < k && i < 3 ? 'сервер: ' + sec(d.stages[i].seconds) : '';
   });
   const pct = Math.round(eased * 100);
   $('barFill').style.width = pct + '%'; $('bar').setAttribute('aria-valuenow', pct);
   $('barText').textContent = pct + '%';
   $('barTime').textContent = 'прошло ' + num((now - t0) / 1000, 1) + ' с';
   if (p < 1) timer = requestAnimationFrame(tick);
   else timer = setTimeout(() => show(d), 600);
  };
  timer = requestAnimationFrame(tick);
 }

 // ---------- результат ----------
 function show(d) {
  if (current !== d) return;
  $('run').hidden = true; $('runVideo').pause();
  $('result').hidden = false;
  const v = $('resVideo'); v.src = d.skeleton_video; v.parentNode.style.aspectRatio = d.width + '/' + d.height; v.poster = d.poster; v.play().catch(() => {});
  const ok = d.answered && d.score;
  $('vText').textContent = ok ? d.level_text : (d.refusal_title || 'Оценка не выдана');
  $('resScore').textContent = ok ? d.score : '–';
  $('resArc').style.strokeDashoffset = ARC;
  requestAnimationFrame(() => setTimeout(() => setArc($('resArc'), ok ? d.score : 0), 60));
  $('resConf').textContent = ok ? d.confidence + '%' : '–';
  $('resQual').textContent = d.quality + '/100';

  const scale = $('scale'); scale.innerHTML = '';
  for (let i = 1; i <= 10; i++) {
   const c = el('div', 'cell' + (ok && i === d.score ? ' me' : ''), String(i));
   c.style.background = cellColor(i - 1);
   if (!(ok && i === d.score)) c.style.opacity = '.55';
   c.dataset.n = 'балл ' + i;
   scale.append(c);
  }

  const box = $('feats'); box.innerHTML = '';
  if (!ok && d.hint) box.append(el('p', 'refusal', d.hint));
  d.features.forEach(f => box.append(feature(f)));

  const label = d.label ? ` Разметка в наборе: ${LABEL[d.label]}.` : '';
  $('resTiming').textContent = `На нашем сервере (CPU) этот ролик обработан за ${sec(d.total_s)}.${label}`;
 }

 function feature(f) {
  const unit = f.unit === '°' ? '°' : ' ' + f.unit;
  const fmt = v => num(v, f.digits) + unit;
  const row = el('div', 'feat');
  const left = el('div');
  left.append(el('div', 'f-name', f.name), el('p', 'f-note', f.note));
  const right = el('div');
  const val = el('div', 'f-val');
  const b = el('b', null, fmt(f.value));
  val.append(b, el('span', 'pill ' + f.status, STATUS[f.status] || ''));
  // шкала: диапазон здоровых, медиана хромых, значение этой коровы
  const lo0 = Math.min(f.norm_lo, f.value, f.lame_median), hi0 = Math.max(f.norm_hi, f.value, f.lame_median);
  const pad = (hi0 - lo0) * .25 || 1, lo = lo0 - pad, hi = hi0 + pad;
  const x = v => (100 * (v - lo) / (hi - lo)).toFixed(2) + '%';
  const tr = el('div', 'track');
  const n = el('i', 't-norm'); n.style.left = x(f.norm_lo); n.style.width = `calc(${x(f.norm_hi)} - ${x(f.norm_lo)})`;
  const lm = el('i', 't-lame'); lm.style.left = x(f.lame_median);
  const pt = el('i', 't-val'); pt.style.left = x(f.value);
  tr.append(n, lm, pt);
  const leg = el('div', 't-leg');
  const li = (color, text) => { const s = el('span'); const i = el('i'); i.style.background = color; s.append(i, text); return s; };
  leg.append(li('rgba(27,42,32,.25)', `норма здоровых: от ${num(f.norm_lo, f.digits)} до ${fmt(f.norm_hi)}`),
   li('#D2513F', `у хромых обычно ${fmt(f.lame_median)}`), li('#8B5CF6', 'эта корова'));
  right.append(val, tr, leg);
  row.append(left, right);
  return row;
 }

 showcase();
 clips();
})();
