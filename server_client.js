// SauQadam: клиент сервера анализа (server/app.py) — модель Zenodo на 39 точках SuperAnimal-Quadruped.
// Сервер: локальный 127.0.0.1:8765 или онлайн — Hugging Face Space или Google Cloud Run (config.js). Шкала хромоты 1–10,
// карточка с признаками и скелет поверх видео. Если сервер недоступен, долго отвечает или ролик
// не проходит по лимитам, video.js переходит на браузерный режим (RTMPose).
(function(root){
 const C=Object.assign({localServer:'http://127.0.0.1:8765',remoteServer:'',healthTimeoutMs:180000,jobTimeoutMs:240000,maxMb:30,maxSeconds:30},root.SAUQADAM_CONFIG||{});
 const isLocalPage=()=>location.protocol==='file:'||['localhost','127.0.0.1','[::1]'].includes(location.hostname);
 function base(){
  const q=new URLSearchParams(location.search).get('server');
  if(q)return q==='off'?null:q.replace(/\/$/,'');
  if(location.port==='8765'||location.port==='7860')return '';      // страницу отдаёт сам сервер
  if(isLocalPage())return C.localServer;
  return C.remoteServer?C.remoteServer.replace(/\/$/,''):null
 }
 const remote=()=>{const b=base();return b!==''&&b!=null&&!/^https?:\/\/(127\.0\.0\.1|localhost)/.test(b)};
 const sleep=(ms,signal)=>new Promise((ok,fail)=>{const t=setTimeout(ok,ms);signal?.addEventListener('abort',()=>{clearTimeout(t);fail(Error('cancelled'))},{once:true})});
 const fail=(code,message)=>Object.assign(Error(message),{code});
 // один запрос /api/health: {ok:true,...health} или {ok:false,loading?,reason:'понятная причина'}
 async function health(b,ms){
  try{
   const r=await fetch(b+'/api/health',{signal:AbortSignal.timeout(ms),cache:'no-store'});
   // 429/502/503 отвечает Google, пока контейнер запускается: это тоже «просыпается», спросим снова
   // Space на паузе (владелец выключил) отвечает 503 «The space is paused» — ждать бесполезно
   if(r.status===503&&/paused/i.test(await r.text().catch(()=>'')))return {ok:false,reason:'онлайн-сервер выключен'};
   if(!r.ok){const up=[429,502,503].includes(r.status);
    return {ok:false,loading:up,reason:up?'сервер просыпается или перезапускается':'сервер ответил ошибкой '+r.status}}
   // Hugging Face, пока Space просыпается, может отдать HTML-страницу вместо JSON — тоже «просыпается»
   if(!/json/.test(r.headers?.get?.('content-type')||'application/json'))return {ok:false,loading:true,reason:'сервер просыпается'};
   const j=await r.json();
   if(j.ok)return {...j,ok:true,remote:remote()};
   return {ok:false,loading:!!j.loading,reason:j.loading?'сервер ещё загружает модели':'сервер работает без моделей ('+(j.error||'ошибка')+')'}
  }catch(e){
   return {ok:false,reason:e.name==='TimeoutError'?'сервер не ответил за '+Math.round(ms/1000)+' с':'нет связи с сервером'}
  }
 }
 // Онлайн-сервер (Space или Cloud Run) после простоя спит: первый запрос запускает контейнер и модели,
 // ответ приходит через 1–2 минуты. wake() шлёт этот запрос сразу при открытии страницы,
 // а available() ждёт тот же запрос, а не начинает ожидание заново.
 let waking=null;
 function wake(){
  const b=base();
  if(b==null||!remote()||waking)return waking?.p;
  const t0=Date.now();
  waking={t0,p:health(b,C.healthTimeoutMs).finally(()=>{waking=null})};
  return waking.p
 }
 // {ok:true,...health} или {ok:false,reason}; onWait(секунды) вызывается раз в секунду, пока ждём
 async function available(onWait){
  const b=base();
  if(b==null)return {ok:false,none:true,reason:'сервер не настроен'};
  if(!location.protocol.startsWith('http')&&b==='')return {ok:false,reason:'страница открыта как файл'};
  const ms=remote()?C.healthTimeoutMs:1500,t0=waking?.t0??Date.now();
  const tick=onWait&&setInterval(()=>onWait(Math.round((Date.now()-t0)/1000)),1000);
  try{
   for(;;){
    const left=ms-(Date.now()-t0);
    const j=await (waking?waking.p:remote()?wake():health(b,Math.max(1000,left)));
    // модели ещё грузятся (локальный сервер или Space) — спросить снова, пока есть время
    if(j.ok||!j.loading||Date.now()-t0+2000>ms)return j;
    await sleep(2000)
   }
  }finally{clearInterval(tick)}
 }
 // проверка лимитов до отправки: длинный или тяжёлый ролик сервер всё равно не примет
 function fits(file,duration,info){
  const mb=info?.max_mb??C.maxMb,sec=info?.max_seconds??C.maxSeconds;
  if(file.size>mb*1024*1024)return 'файл '+(file.size/1048576).toFixed(0)+' МБ, сервер принимает до '+mb+' МБ';
  if(duration>sec+.5)return 'ролик '+duration.toFixed(0)+' с, сервер принимает до '+sec+' с';
  return null
 }
 // отправка через XMLHttpRequest: только он сообщает, сколько байт уже ушло (fetch этого не умеет)
 function post(url,fd,signal,onUpload){
  return new Promise((ok,no)=>{
   const x=new XMLHttpRequest();
   const abort=()=>x.abort();
   x.open('POST',url);
   x.upload.onprogress=e=>{if(e.lengthComputable)onUpload(e.loaded/e.total)};
   x.onload=()=>{signal.removeEventListener('abort',abort);
    ok({ok:x.status>=200&&x.status<300,status:x.status,json:async()=>JSON.parse(x.responseText)})};
   x.onerror=()=>{signal.removeEventListener('abort',abort);no(TypeError('Failed to fetch'))};
   x.onabort=()=>no(signal.reason||Error('cancelled'));
   signal.addEventListener('abort',abort,{once:true});
   x.send(fd)
  })
 }
 // progress(текст, доля, задача): задача — сырой ответ /api/jobs/{id} (state, stage, progress, elapsed_s);
 // upload(доля) — сколько файла уже отправлено (только в браузере с XMLHttpRequest)
 async function analyse(file,{signal,progress,upload}){
  const b=base(),deadline=Date.now()+C.jobTimeoutMs;
  const timer=AbortSignal.timeout(C.jobTimeoutMs),both=signal?AbortSignal.any([signal,timer]):timer;
  const fd=new FormData();fd.append('file',file,file.name);
  progress?.('Загружаю видео на сервер…',0);
  let r;
  try{r=upload&&typeof XMLHttpRequest!=='undefined'?await post(b+'/api/jobs',fd,both,upload):await fetch(b+'/api/jobs',{method:'POST',body:fd,signal:both})}
  catch(e){if(signal?.aborted)throw e;throw fail('network',timer.aborted?'сервер слишком долго принимал видео':'не удалось отправить видео')}
  if(!r.ok)throw fail('rejected','сервер не принял видео: '+((await r.json().catch(()=>({}))).detail||r.status));
  const {id}=await r.json();
  progress?.('Сервер принял видео',0,{state:'accepted',stage:'',progress:0});
  let misses=0;
  for(;;){
   if(Date.now()>deadline)throw fail('timeout','сервер отвечает дольше '+Math.round(C.jobTimeoutMs/60000)+' мин');
   // длинный опрос: сервер держит запрос до 1 с, пока задача идёт. Так всё время открыт хотя бы
   // один запрос, и Cloud Run не урезает процессор, а страница узнаёт о смене этапа не позже чем через 1 с.
   // Старый сервер отвечает сразу — тогда ждём 1 с.
   const t=Date.now();
   try{r=await fetch(b+'/api/jobs/'+id+'?wait=1',{signal,cache:'no-store'})}
   catch(e){if(signal?.aborted)throw e;if(++misses>=5)throw fail('network','связь с сервером потеряна');await sleep(1000,signal);continue}
   if(!r.ok)throw fail('lost','сервер потерял задачу ('+r.status+')');
   misses=0;
   const j=await r.json();
   if(j.state==='done')return j.result;
   if(j.state==='error')throw fail('error',j.error||'ошибка сервера');
   progress?.(j.stage+' · '+Math.round(j.elapsed_s)+' с',j.progress,j);
   if(Date.now()-t<500)await sleep(1000,signal)
  }
 }
 const num=(v,d=0)=>v==null||!Number.isFinite(v)?'—':v.toFixed(d).replace('.',',').replace('-','−');
 // зелёный -> жёлтый -> красный по 10 ячейкам
 const COLORS=['#1f9d55','#3fae4f','#6dbd45','#9ccb3d','#cbd336','#f2c230','#f29d2c','#ec7429','#e14d2a','#c92a2a'];
 const STATUS={norm:['в норме','ok'],edge:['на границе нормы','edge'],lame_side:['как у хромых','bad'],other_side:['вне нормы, но не в сторону хромоты','edge']};
 const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};

 function scale(score){
  const wrap=el('div','sq-scale'+(score?'':' grey'));
  const cells=el('div','sq-cells');
  for(let i=1;i<=10;i++){
   const c=el('div','sq-cell'+(score&&i<=score?' on':'')+(i===score?' cur':''));
   if(score&&i<=score)c.style.background=COLORS[i-1];
   c.title='Балл '+i;
   if(i===score)c.append(el('span','sq-arrow','▼'));
   c.append(el('span','sq-num',String(i)));
   cells.append(c)
  }
  const ends=el('div','sq-ends');ends.append(el('span',null,'Здорова'),el('span',null,'Вероятно хромает'));
  wrap.append(cells,ends);return wrap
 }
 function featureRow(f){
  const row=el('div','sq-feat');
  const [stText,stCls]=STATUS[f.status]||['',''];
  const head=el('div','sq-feat-head');
  head.append(el('b',null,f.name),el('span','sq-chip '+stCls,stText));
  const d=f.digits||0,u=f.unit==='°'?'°':' '+f.unit;
  const val=el('div','sq-feat-val','У этой коровы '+num(f.value,d)+u+' · норма '+num(f.norm_lo,d)+'…'+num(f.norm_hi,d)+u+
   ' · у хромых обычно '+num(f.lame_median,d)+u);
  // мини-шкала: полоса нормы, медиана хромых (риска) и значение коровы (точка)
  const iqr=f.norm_hi-f.norm_lo,lo=f.norm_lo-2*iqr,hi=f.norm_hi+2*iqr,pos=v=>Math.min(100,Math.max(0,(v-lo)/(hi-lo)*100));
  const bar=el('div','sq-bar');
  const band=el('i','sq-band');band.style.left=pos(f.norm_lo)+'%';band.style.width=(pos(f.norm_hi)-pos(f.norm_lo))+'%';
  const lame=el('i','sq-lame');lame.style.left=pos(f.lame_median)+'%';lame.title='медиана хромых';
  const dot=el('i','sq-dot '+stCls);dot.style.left=pos(f.value)+'%';
  bar.append(band,lame,dot);
  row.append(head,bar,val,el('small',null,f.note));
  return row
 }
 // карточка результата: шкала, вердикт, уверенность, качество, 3 признака или отказ с подсказкой
 function card(r){
  const box=el('div','sq-card');
  const ok=r.answered&&r.score;
  const title=el('div','sq-title');
  title.append(el('strong',null,ok?'Балл '+r.score+'/10':'Недостаточно данных'),
   el('span','sq-level '+(ok?r.level:'none'),ok?r.level_text:(r.refusal_title||'Нет оценки')));
  box.append(title,scale(ok?r.score:null));
  const meta=el('div','sq-meta');
  if(ok)meta.append(el('span',null,'Уверенность '+r.confidence+'/100'));
  meta.append(el('span',null,'Качество видео '+(r.quality??0)+'/100'));
  if(r.timings)meta.append(el('span',null,'Обработка '+num(r.timings.total_s)+' с'));
  box.append(meta);
  if(!ok){
   box.append(el('p','sq-hint','Что переснять: '+(r.hint||'снимите корову сбоку, 5–10 с ходьбы.')));
   if(r.probability!=null)box.append(el('small',null,'Предварительная оценка модели '+num(r.probability,2)+' не показывается: ненадёжна на таком видео.'))
  }
  if(ok&&r.card?.length){
   box.append(el('div','sq-sub','Главные признаки модели и норма здоровых коров (Zenodo)'));
   r.card.forEach(f=>box.append(featureRow(f)))
  }
  if(r.mirrored)box.append(el('small',null,'Корова идёт справа налево: точки отражены, как при обучении.'));
  box.append(el('small','sq-note','Исследовательская модель (тест Zenodo: сбалансированная точность 0,72). Это не диагноз: сомнительные случаи покажите ветеринару.'));
  return box
 }
 function describe(r){
  const ok=r.answered&&r.score;
  return {conclusion:ok?r.level_text:(r.refusal_title||'Нельзя оценить'),
   color:ok?{normal:'#1f9d55',watch:'#c98a00',lame:'#c92a2a'}[r.level]:'#6b7b78',
   badge:'Качество '+(r.quality??0)+'/100',
   status:ok?'Балл '+r.score+'/10, вероятность '+num(r.probability,2)+' (порог 0,44). Регрессия '+num(r.p_logistic,2)+', CNN '+num(r.p_cnn,2)+'.':
     'Оценка не выдана. Что переснять — в карточке выше.',
   warnings:'Скелет из 39 точек нарисован поверх видео. Проверьте, что точки остаются на корове.'}
 }
 // скелет SuperAnimal-Quadruped (39 точек) по именам
 const CHAINS=[
  [['nose','upper_jaw'],'#fce197'],[['nose','neck_end','neck_base'],'#fce197'],[['throat_base','throat_end'],'#fce197'],
  [['neck_base','back_base','back_middle','back_end','tail_base','tail_end'],'#ffce58'],
  [['neck_base','front_left_thai','front_left_knee','front_left_paw'],'#49ffb7'],
  [['neck_base','front_right_thai','front_right_knee','front_right_paw'],'#8db1ff'],
  [['tail_base','back_left_thai','back_left_knee','back_left_paw'],'#49ffb7'],
  [['tail_base','back_right_thai','back_right_knee','back_right_paw'],'#8db1ff']];
 function drawSkeleton(ctx,sk,t,W,H){
  if(!sk?.frames?.length)return;
  let best=null;for(const f of sk.frames)if(!best||Math.abs(f[0]-t)<Math.abs(best[0]-t))best=f;
  if(!best||Math.abs(best[0]-t)>.2)return;
  const idx=Object.fromEntries(sk.keypoints.map((k,i)=>[k,i])),P=best[1],sx=W/sk.width,sy=H/sk.height,r=Math.max(2.5,Math.min(7,W/220));
  const ok=p=>p&&p[2]>=.3&&p[0]>=0;
  const xy=p=>[p[0]*sx,p[1]*sy];
  ctx.lineCap='round';
  for(const [names,c] of CHAINS){
   for(let j=0;j+1<names.length;j++){
    const a=P[idx[names[j]]],b=P[idx[names[j+1]]];if(!ok(a)||!ok(b))continue;
    ctx.beginPath();ctx.moveTo(...xy(a));ctx.lineTo(...xy(b));
    ctx.lineWidth=r*1.3;ctx.strokeStyle='#081813a0';ctx.stroke();ctx.lineWidth=r*.8;ctx.strokeStyle=c;ctx.stroke()
   }
  }
  P.forEach(p=>{if(!ok(p))return;ctx.beginPath();ctx.arc(...xy(p),r*.8,0,7);
   ctx.fillStyle=p[2]>.6?'#ffffff':'#ffffff90';ctx.fill();ctx.lineWidth=r*.3;ctx.strokeStyle='#102524';ctx.stroke()})
 }
 root.SauServer={available,wake,analyse,fits,remote,describe,card,drawSkeleton,scale};
 if(typeof location!=='undefined')wake();      // разбудить онлайн-сервер, пока человек выбирает ролик
})(globalThis);
