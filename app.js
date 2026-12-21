// SauQadam: страница проверки. Видео -> сервер SauQadam (server_client.js) -> отчёт: балл 1–10, уровень,
// уверенность, качество, 3 признака с нормой, скелет поверх видео. Прогресс только настоящий: доля отправленных
// байтов, этап, о котором сообщил сервер, и прошедшее время. Если сервер выключен, недоступен, ролик не проходит
// по лимитам или сервер не справился — запасной браузерный режим (video.js: start(файл, причина)).
(() => {
 const S = window.SauServer;
 const q = id => document.getElementById(id);
 const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
 const num = (v, d = 0) => Number(v).toLocaleString('ru-RU', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
 const sec = v => num(v, v < 10 ? 1 : 0) + ' с';
 const ARC = 252;
 const STATUS = { norm: 'в норме', edge: 'на границе нормы', lame_side: 'как у хромых', other_side: 'вне нормы' };
 const LABEL = { lame: 'хромает', healthy: 'здорова' };
 const STEPS = ['Проверяю сервер', 'Отправляю видео', 'Ищу корову', 'Ставлю 39 точек', 'Считаю походку'];
 const panes = ['stageEmpty', 'run', 'fail', 'result', 'browser'];
 const showPane = id => panes.forEach(p => q(p).hidden = p !== id);

 let token = 0, ctl = null, url = null, ticker = null, loop = null;

 // ---------- состояние сервера рядом с заголовком ----------
 function serverState(s, text) { const b = q('srvState'); b.dataset.s = s; b.lastElementChild.textContent = text; }
 (async () => {
  const t = setTimeout(() => serverState('wait', 'Сервер SauQadam просыпается после простоя, обычно 1–2 минуты…'), 3000);
  const r = await S.available();
  clearTimeout(t);
  if (r.ok) serverState('ok', 'Сервер готов: модель SauQadam на 39 точках' + (r.remote ? '' : ' (на этом компьютере)'));
  else if (r.none) serverState('off', 'Анализ в браузере: сервер не подключён');
  else serverState('off', 'Сервер недоступен (' + r.reason + '). Видео будет проанализировано в браузере');
 })();

 // ---------- этапы и полоса прогресса ----------
 let items = [], cur = -1, t0 = 0, stepT0 = 0;
 function steps() {
  const list = q('steps'); list.replaceChildren();
  items = STEPS.map(s => { const li = el('li'); li.append(el('span', null, s), el('small')); list.append(li); return li; });
  cur = -1; t0 = stepT0 = performance.now();
  q('barText').textContent = ''; q('barFill').style.width = '0%';
  clearInterval(ticker);
  ticker = setInterval(() => { q('barTime').textContent = 'прошло ' + sec((performance.now() - t0) / 1000); }, 250);
  q('barTime').textContent = 'прошло 0,0 с';
 }
 function step(k, note) {
  if (k !== cur) {
   const now = performance.now();
   if (cur >= 0 && k > cur) items[cur].lastChild.textContent = sec((now - stepT0) / 1000);   // сколько реально длился этап
   for (let i = cur + 1; i < k; i++) items[i].lastChild.textContent = '';
   cur = k; stepT0 = now;
  }
  items.forEach((li, i) => li.className = i < k ? 'done' : i === k ? 'on' : '');
  if (note != null) items[k].lastChild.textContent = note;
  q('barText').textContent = 'Этап ' + (k + 1) + ' из ' + STEPS.length + ' · ' + STEPS[k];
 }
 // frac == null — доля неизвестна: полоса без процентов, с бегущей подсветкой
 function bar(frac) {
  const b = q('bar'), f = q('barFill');
  b.classList.toggle('indet', frac == null);
  if (frac == null) { b.removeAttribute('aria-valuenow'); return; }
  const pct = Math.round(Math.min(1, Math.max(0, frac)) * 100);
  f.style.width = pct + '%'; b.setAttribute('aria-valuenow', pct);
 }
 const note = t => q('runNote').textContent = t || '';

 // ---------- запуск ----------
 function stopAll() {
  token++; ctl?.abort(); ctl = null;
  clearInterval(ticker); cancelAnimationFrame(loop);
  q('runVideo').pause();
  if (typeof cancel === 'function') cancel();             // браузерный режим (video.js)
  document.querySelectorAll('.clip').forEach(c => { c.setAttribute('aria-pressed', 'false'); c.disabled = false; });
 }
 function reset() { stopAll(); showPane('stageEmpty'); }
 function failed(title, text) { stopAll(); q('failTitle').textContent = title; q('failText').textContent = text; showPane('fail'); }
 function toStage() { if (matchMedia('(max-width:960px)').matches) q('stageBox').scrollIntoView({ behavior: 'smooth', block: 'start' }); }

 function metadata(v, src) {
  return new Promise((ok, no) => {
   const t = setTimeout(() => no(Error('timeout')), 15000);
   v.onloadedmetadata = () => { clearTimeout(t); ok(); };
   v.onerror = () => { clearTimeout(t); no(Error('decode')); };
   v.src = src; v.load();
  });
 }

 async function analyse(file, example) {
  stopAll();
  example?.btn?.setAttribute('aria-pressed', 'true');
  const id = token, ac = new AbortController(); ctl = ac;
  const live = () => id === token;
  if (url) URL.revokeObjectURL(url);
  url = URL.createObjectURL(file);
  showPane('run'); steps(); bar(null); note('');
  q('runFile').textContent = (example ? 'Пример: ' : 'Файл: ') + file.name + ' · ' + num(file.size / 1048576, 1) + ' МБ';
  toStage();
  const v = q('runVideo');
  try { await metadata(v, url); } catch { if (live()) failed('Не удалось прочитать видео', 'Браузер не открыл этот файл. Попробуйте MP4 (H.264): так снимает большинство телефонов.'); return; }
  if (!live()) return;
  q('runMedia').style.aspectRatio = (v.videoWidth || 1) + '/' + (v.videoHeight || 1);
  v.play().catch(() => {});
  const duration = v.duration;
  if (!Number.isFinite(duration) || duration < 3) { failed('Слишком короткое видео', 'Нужно хотя бы 3 секунды ходьбы, лучше 5–10 секунд.'); return; }

  // 1. сервер: ждём пробуждения до healthTimeoutMs (3 мин)
  step(0);
  const srv = await S.available(s => {
   if (!live() || s < 3) return;
   step(0, s + ' с');
   items[0].firstChild.textContent = 'Сервер просыпается';
   note('Онлайн-сервер засыпает, когда им никто не пользуется. Обычно он просыпается за 1–2 минуты, ждём до 3 минут. Следующие ролики пойдут сразу.');
  });
  if (!live()) return;
  items[0].firstChild.textContent = STEPS[0];
  const why = srv.ok ? S.fits(file, duration, srv) : srv.reason;
  if (srv.ok) serverState('ok', 'Сервер готов: модель SauQadam на 39 точках' + (srv.remote ? '' : ' (на этом компьютере)'));
  if (why) {
   browser(file, srv.none ? 'Сервер SauQadam не подключён, поэтому видео анализируется в браузере запасной моделью. Это медленнее, а точность ниже.' :
    srv.ok ? 'Сервер не возьмёт этот ролик: ' + why + '. Анализирую в браузере, это медленнее, а точность ниже. Можно обрезать ролик и загрузить снова.' :
     'Сервер анализа недоступен: ' + why + '. Анализирую в браузере, это медленнее, а точность ниже.');
   return;
  }
  note('');

  // 2–5. отправка и этапы сервера
  step(1, '0%'); bar(0);
  let r;
  try {
   r = await S.analyse(file, {
    signal: ac.signal,
    upload: f => { if (!live() || cur > 1) return; step(1, Math.round(f * 100) + '%'); bar(f); if (f >= 1) note('Видео отправлено, жду ответа сервера…'); },
    progress: (text, frac, job) => {
     if (!live() || !job) return;
     if (job.state === 'accepted') { step(2, 'сервер принял видео'); bar(0); note(''); return; }
     const st = String(job.stage || '');
     const k = /точк/i.test(st) ? 3 : /походк/i.test(st) ? 4 : 2;
     if (k < cur) return;
     step(k, job.state === 'queued' ? 'в очереди' : '');
     if (job.state === 'queued') note('Сервер сейчас считает другой ролик, ваш следующий.');
     else note('');
     // этап точек самый долгий, а сервер не сообщает, сколько кадров готово: показываем полосу без процентов
     bar(k === 3 ? null : frac);
    }
   });
  } catch (e) {
   if (!live()) return;
   browser(file, 'Сервер не смог обработать ролик: ' + (e.message || e) + '. Анализирую в браузере, это медленнее, а точность ниже.');
   return;
  }
  if (!live()) return;
  if (cur >= 0) items[cur].lastChild.textContent = sec((performance.now() - stepT0) / 1000);
  clearInterval(ticker);
  report(r, srv, example);
 }

 function browser(file, why) {
  const id = token;
  clearInterval(ticker); q('runVideo').pause();
  showPane('browser');
  if (id === token) start(file, why);                      // video.js
 }

 // ---------- отчёт ----------
 function cellColor(i) {
  const stops = [[62, 155, 99], [226, 179, 60], [210, 81, 63]];
  const t = i / 9, k = t < .5 ? 0 : 1, f = t < .5 ? t * 2 : (t - .5) * 2;
  return `rgb(${stops[k].map((v, j) => Math.round(v + (stops[k + 1][j] - v) * f))})`;
 }
 function feature(f) {
  const unit = f.unit === '°' ? '°' : ' ' + f.unit;
  const fmt = v => num(v, f.digits) + unit;
  const row = el('div', 'feat');
  const left = el('div');
  left.append(el('div', 'f-name', f.name), el('p', 'f-note', f.note));
  const right = el('div');
  const val = el('div', 'f-val');
  val.append(el('b', null, fmt(f.value)), el('span', 'pill ' + f.status, STATUS[f.status] || ''));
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

 function report(r, srv, example) {
  showPane('result');
  const ok = r.answered && r.score;
  const vt = q('vText');
  vt.textContent = ok ? r.level_text : 'Недостаточно данных';
  vt.className = 'v-text ' + (ok ? r.level : '');
  q('vSub').hidden = ok; q('vSub').textContent = ok ? '' : (r.refusal_title || 'Оценка не выдана');
  q('resScore').textContent = ok ? r.score : '–';
  q('resArc').style.strokeDashoffset = ARC;
  requestAnimationFrame(() => setTimeout(() => { q('resArc').style.strokeDashoffset = ARC * (1 - (ok ? r.score : 0) / 10); }, 60));
  q('resConf').textContent = ok ? r.confidence + '/100' : '–';
  q('resQual').textContent = (r.quality ?? 0) + '/100';

  const scale = q('scale'); scale.replaceChildren();
  for (let i = 1; i <= 10; i++) {
   const me = ok && i === r.score;
   const c = el('div', 'cell' + (me ? ' me' : ''), String(i));
   c.style.background = cellColor(i - 1);
   if (!me) c.style.opacity = '.55';
   c.dataset.n = 'балл ' + i;
   scale.append(c);
  }

  const box = q('feats'); box.replaceChildren();
  q('featsTitle').textContent = ok ? 'Почему такой балл' : 'Что переснять';
  q('featsSub').hidden = !ok;
  if (!ok) {
   box.append(el('p', 'refusal', r.hint || 'Снимите корову сбоку, 5–10 секунд ходьбы.'));
   if (r.probability != null) box.append(el('p', 'f-note', 'Предварительная оценка модели не показывается: на таком видео она ненадёжна.'));
  } else (r.card || []).forEach(f => box.append(feature(f)));
  if (r.mirrored) box.append(el('p', 'f-note', 'Корова идёт справа налево: точки отражены, как при обучении модели.'));

  const where = srv.remote ? 'на онлайн-сервере SauQadam' : 'на сервере SauQadam на этом компьютере';
  const t = r.timings?.total_s;
  const label = example?.label ? ` Разметка в открытом наборе: ${LABEL[example.label]}.` : '';
  q('resTiming').textContent = `Видео обработано ${where}${t ? ' за ' + sec(t) : ''}.${label}`;
  player(r.skeleton);
 }

 // видео со скелетом: кадр ролика и 39 точек сервера на холсте
 function player(sk) {
  const v = q('runVideo'), cv = q('resCanvas'), ctx = cv.getContext('2d');
  const k = Math.min(1, 960 / Math.max(v.videoWidth || 1, v.videoHeight || 1));
  cv.width = Math.round((v.videoWidth || 960) * k); cv.height = Math.round((v.videoHeight || 540) * k);
  q('resMedia').style.aspectRatio = cv.width + '/' + cv.height;
  let skel = !!sk?.frames?.length;
  const sb = q('resSkel');
  sb.hidden = !skel; q('resSkelNote').textContent = skel ? '' : 'Сервер не прислал точки для этого ролика.';
  sb.textContent = 'Скелет: вкл'; sb.setAttribute('aria-pressed', 'true');
  sb.onclick = () => { skel = !skel; sb.textContent = skel ? 'Скелет: вкл' : 'Скелет: выкл'; sb.setAttribute('aria-pressed', String(skel)); };
  const pb = q('resPlay');
  pb.onclick = () => v.paused ? v.play().catch(() => {}) : v.pause();
  const paint = () => {
   if (v.readyState >= 2) {
    ctx.drawImage(v, 0, 0, cv.width, cv.height);
    if (skel) S.drawSkeleton(ctx, sk, v.currentTime, cv.width, cv.height);
   }
   pb.textContent = v.paused ? 'Пуск' : 'Пауза';
   loop = requestAnimationFrame(paint);
  };
  cancelAnimationFrame(loop);
  v.currentTime = 0; v.play().catch(() => {});
  paint();
 }

 // ---------- ввод ----------
 q('videoInput').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) analyse(f); };
 const drop = q('dropTarget');
 drop.ondragover = e => { e.preventDefault(); drop.classList.add('drag'); };
 drop.ondragleave = () => drop.classList.remove('drag');
 drop.ondrop = e => { e.preventDefault(); drop.classList.remove('drag'); const f = e.dataTransfer.files[0]; if (f) analyse(f); };

 document.querySelectorAll('.clip').forEach(b => b.onclick = async () => {
  stopAll();
  const id = token;
  b.setAttribute('aria-pressed', 'true'); b.disabled = true;
  showPane('run'); steps(); bar(null); q('runFile').textContent = 'Загружаю ролик примера…'; note(''); toStage();
  try {
   const r = await fetch('examples/' + b.dataset.example + '.mp4');
   if (!r.ok) throw Error(r.status);
   const blob = await r.blob();
   if (id !== token) return;
   b.disabled = false;
   await analyse(new File([blob], b.dataset.name, { type: 'video/mp4' }), { label: b.dataset.label, btn: b });
  } catch (e) {
   b.disabled = false;
   if (id === token) failed('Пример не загрузился', 'Проверьте интернет и попробуйте ещё раз (' + (e.message || e) + ').');
  }
 });
 q('heroExample').onclick = e => { e.preventDefault(); q('examples').scrollIntoView({ behavior: 'smooth', block: 'center' }); setTimeout(() => document.querySelector('.clip')?.focus({ preventScroll: true }), 500); };
 q('cancelRun').onclick = reset;
 document.querySelectorAll('[data-again]').forEach(b => b.onclick = () => { reset(); q('check').scrollIntoView({ behavior: 'smooth' }); });
})();
