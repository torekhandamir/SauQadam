// SauQadam: клиент локального сервера (server/app.py, порт 8765) — модель Zenodo на 39 точках
// SuperAnimal-Quadruped. Если сервер не запущен, video.js работает по-старому (RTMPose в браузере).
(function(root){
 const base=location.port==='8765'?'':'http://127.0.0.1:8765';
 const sleep=(ms,signal)=>new Promise((ok,fail)=>{const t=setTimeout(ok,ms);signal?.addEventListener('abort',()=>{clearTimeout(t);fail(Error('cancelled'))},{once:true})});
 async function available(){
  if(!location.protocol.startsWith('http'))return null;
  try{
   const r=await fetch(base+'/api/health',{signal:AbortSignal.timeout(1500),cache:'no-store'});
   if(!r.ok)return null;const j=await r.json();return j.ok?j:null
  }catch(e){return null}
 }
 async function analyse(file,{signal,progress}){
  const fd=new FormData();fd.append('file',file,file.name);
  progress?.('Отправка видео на локальный сервер…',0);
  let r=await fetch(base+'/api/jobs',{method:'POST',body:fd,signal});
  if(!r.ok)throw Error('Сервер не принял видео: '+((await r.json().catch(()=>({}))).detail||r.status));
  const {id}=await r.json();
  for(;;){
   await sleep(1000,signal);
   r=await fetch(base+'/api/jobs/'+id,{signal,cache:'no-store'});
   if(!r.ok)throw Error('Сервер потерял задачу ('+r.status+')');
   const j=await r.json();
   if(j.state==='done')return j.result;
   if(j.state==='error')throw Error(j.error||'ошибка сервера');
   progress?.(j.stage+' · '+Math.round(j.progress*100)+'% · '+Math.round(j.elapsed_s)+' с',j.progress)
  }
 }
 const num=(v,d=2)=>v==null||!Number.isFinite(v)?'—':v.toFixed(d).replace('.',',');
 function describe(r){
  const out={};
  if(r.answered){
   out.conclusion=r.verdict==='lame'?'Есть признаки хромоты':'Признаков хромоты не найдено';
   out.color=r.verdict==='lame'?'#ffb36b':'#6debc4'
  }else out.conclusion='Нельзя оценить';
  out.badge=r.probability==null?'Нет оценки':'Вероятность '+num(r.probability)+' (порог '+num(r.threshold)+')';
  out.status='Модель Zenodo (лог. регрессия + 1D-CNN) на 39 точках SuperAnimal-Quadruped. '+
   'Регрессия '+num(r.p_logistic)+', CNN '+num(r.p_cnn)+' по '+r.n_windows+' окнам. '+
   'Боковой индекс '+num(r.lateral_view_index)+', длина тела '+num(r.body_length_px,0)+' px, период шага '+num(r.features?.stride_period_s)+' с. '+
   'Корова найдена в '+Math.round((r.pose_found||0)*100)+'% кадров. Обработка '+num(r.timings?.total_s,0)+' с.';
  out.warnings=r.reason?r.reason[0].toUpperCase()+r.reason.slice(1)+'.':
   'Это оценка исследовательской модели (на тесте Zenodo BA 0,72), а не диагноз. Сомнительные случаи покажите ветеринару.';
  return out
 }
 root.SauServer={available,analyse,describe};
})(globalThis);
