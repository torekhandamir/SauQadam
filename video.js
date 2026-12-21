const vid=$('clip'),stage=$('stage'),vc=stage.getContext('2d');
let runID=0,aborter,analysis=false,videoSrc=null,currentFile=null,serverResult=null,samples=[],chosen=null,layout,onlySkeleton=false,loopSeg=false,activeVideo=true;
const show=(id,val)=>$(id).hidden=!val;
function tab(v){
 activeVideo=v;show('videoPane',v);show('demoPane',!v);
 $('tabVideo').classList.toggle('sel',v);$('tabDemo').classList.toggle('sel',!v);
 if(v){pause(false)}else{vid.pause();pause(true)}
}
$('tabVideo').onclick=()=>tab(true);$('tabDemo').onclick=()=>tab(false);
tab(true);
function active(b){
 analysis=b;$('camera').disabled=b;show('stopClip',b);show('vLoader',b);show('retry',!b&&!!vid.videoWidth);
 for(const k of ['vPlay','vSeek','vRate','vMode'])$(k).disabled=b;
}
function clearResult(){
 notice('');lastPrediction=null;serverResult=null;show('scoreCard',false);$('scoreCard').textContent='';$('vBadge').parentElement.hidden=false;show('observations',false);$('observations').textContent='';
 chosen=null;loopSeg=false;samples=[];onlySkeleton=false;$('vMode').textContent='Только скелет';
 $('vBadge').textContent='Нет данных';windows=[];phase='decode';refreshDebug();$('vConclusion').style.color='';
 $('vWarnings').textContent='Проверяйте, что метки остаются на одной корове и следуют за копытами.';
 for(let k of ['vSegment','vSave','vFrame','vMovie'])show(k,false);
 $('saveMsg').textContent='';
 $('vLoader').value=0;
}
function progress(s){$('vStatus').textContent=s}
function notice(s){$('vNotice').textContent=s||'';show('vNotice',!!s)}
function draw(s){
 if(!layout||vid.readyState<2)return;
 const {x,y,w,h}=layout,W=stage.width,H=stage.height;
 vc.fillStyle='#0c2021';vc.fillRect(0,0,W,H);
 if(!onlySkeleton)vc.drawImage(vid,0,0,W,H);
 if(s&&s.pp){
  const xy=q=>[(q[0]-x)*W/w,(q[1]-y)*H/h],r=bound(W/200,3,8);
  const line=(a,b,c)=>{let [x0,y0]=xy(a),[x1,y1]=xy(b);vc.beginPath();vc.moveTo(x0,y0);vc.lineTo(x1,y1);vc.lineCap='round';vc.lineWidth=r*1.25;vc.strokeStyle='#081813a0';vc.stroke();vc.lineWidth=r*.78;vc.strokeStyle=c;vc.stroke()};
  const dot=(q,c)=>{let [a,b]=xy(q);vc.fillStyle=c;vc.beginPath();vc.arc(a,b,r,0,Math.PI*2);vc.fill();vc.lineWidth=r*.32;vc.strokeStyle='#102524';vc.stroke()};
  for(let [ids,c] of [[[4,14,15,16],'#8db1ff'],[[3,8,9,10],'#8db1ff'],[[4,11,12,13],'#49ffb7'],[[3,5,6,7],'#49ffb7'],[[2,0,3,1,2],'#fce197'],[[3,4],'#ffe084']]){
    for(let j=0;j<ids.length;j++){
      const point=id=>{
        const leg=Gait.feet.indexOf(id);
        if(leg<0||s.visible?.[leg])return s.pp[id];
        return s.recovered?.[leg]?[...s.recovered[leg],1]:null;
      };
      let a=point(ids[j]),b=point(ids[j+1]);if(!a||a[2]<.12)continue;
      if(s.recovered?.[Gait.feet.indexOf(ids[j])]){dot(a,'white');vc.beginPath();vc.arc(...xy(a),r*.55,0,7);vc.fillStyle='#102828';vc.fill();continue}
      if(b&&b[2]>=.12&&!(ids[0]===3&&ids[1]===4&&s.spine))line(a,b,c);dot(a,c)
    }
  }
  if(s.spine){
   let order=[s.pp[3],s.spine[0],s.spine[2],s.spine[1],s.pp[4]];
   order.forEach((q,i)=>{if(i)line(order[i-1],q,'#ffce58');dot(q,'#ffce58')})
  }
 }
 if(serverResult?.skeleton)SauServer.drawSkeleton(vc,serverResult.skeleton,vid.currentTime,W,H);
 const fs=bound(Math.round(W/42),13,27);
 vc.font='bold '+fs+'px Arial';const title='SauQadam   /   '+vid.currentTime.toFixed(1)+' с'+(s?.error?'   ·   вне оценки':'');
 vc.fillStyle='#102827df';vc.fillRect(8,8,vc.measureText(title).width+20,fs+18);vc.fillStyle='#fff';vc.fillText(title,18,fs+14);
 $('vTime').textContent=vid.currentTime.toFixed(1).replace('.',',')+' с';$('vSeek').value=vid.currentTime;
}
function renderNow(){
 const t=vid.currentTime;
 const near=samples.reduce((p,s)=>!p||Math.abs(s.time-t)<Math.abs(p.time-t)?s:p,null);
 draw(near&&Math.abs(t-near.time)<.12?near:null);
}
function playback(){
 if(analysis||vid.paused||vid.ended)return;
 if(loopSeg&&chosen&&vid.currentTime>=chosen.to)vid.currentTime=chosen.from;
 renderNow();requestAnimationFrame(playback)
}
vid.onplay=()=>{$('vPlay').textContent='Пауза';requestAnimationFrame(playback)};
vid.onpause=()=>{$('vPlay').textContent='Пуск'};
vid.onseeked=()=>{if(!analysis)renderNow()};
vid.onended=()=>{if(loopSeg&&chosen){vid.currentTime=chosen.from;vid.play().catch(()=>{})}};
$('vPlay').onclick=()=>vid.paused?vid.play().catch(()=>progress('Воспроизведение заблокировано браузером.')):vid.pause();
$('vSeek').oninput=e=>{loopSeg=false;vid.pause();vid.currentTime=+e.target.value};
$('vRate').onchange=()=>vid.playbackRate=Number($('vRate').value);
$('vMode').onclick=()=>{onlySkeleton=!onlySkeleton;$('vMode').textContent=onlySkeleton?'Поверх видео':'Только скелет';renderNow()};
$('vSegment').onclick=()=>{loopSeg=true;vid.currentTime=chosen.from;vid.play().catch(()=>{})};
function saveBlob(b,name){
 if(!b)return;const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
$('vSave').onclick=()=>downloadCSV(frameCSV(samples.filter(s=>s.time>=chosen.from&&s.time<=chosen.to)),'pass');
$('vFrame').onclick=()=>stage.toBlob(b=>saveBlob(b,'SauQadam_'+vid.currentTime.toFixed(2)+'.png'));
function waitFor(event,signal,timeout=13000){
 return new Promise((resolve,reject)=>{
 let timer=setTimeout(()=>fail(),timeout);
 function cleanup(){clearTimeout(timer);vid.removeEventListener(event,ok);vid.removeEventListener('error',fail);signal.removeEventListener('abort',fail)}
 function ok(){cleanup();resolve()}
 function fail(){cleanup();reject(Error('Не удалось прочитать ролик. Попробуйте MP4 (H.264) в Chrome или Safari.'))}
 vid.addEventListener(event,ok);vid.addEventListener('error',fail);signal.addEventListener('abort',fail,{once:true})
 })
}
function cancel(){runID++;aborter?.abort();vid.pause();active(false)}
$('stopClip').onclick=()=>{cancel();refreshDebug();$('vConclusion').textContent='Остановлено';progress('Результат не рассчитан. Запустите анализ заново.')};
$('camera').onchange=()=>{if(samples.length&&phase==='done'){summarize();renderNow()}};
async function start(file){
 cancel();const id=runID,ctl=new AbortController();aborter=ctl;
 const check=()=>{if(id!==runID)throw Error('cancelled')};
 clearResult();active(true);$('vConclusion').textContent='Подготовка';
 try{
  if(file){
   currentFile=file;layout=null;show('stage',false);show('videoToolbar',false);show('dropper',true);
   if(videoSrc)URL.revokeObjectURL(videoSrc);videoSrc=URL.createObjectURL(file);
   $('fileTitle').textContent=file.name;show('replaceClip',true);
   const ready=waitFor('loadeddata',ctl.signal);
   vid.src=videoSrc;vid.load();await ready;check()
  }
  if(!Number.isFinite(vid.duration)||vid.duration<3||vid.duration>60.5)throw Error('Выберите запись от 3 до 30 секунд. Лучше всего подойдёт 10-секундный проход.');
  if(!vid.videoWidth)throw Error('В файле нет доступного видеопотока.');
  const scale=Math.min(640/vid.videoWidth,480/vid.videoHeight),w=vid.videoWidth*scale,h=vid.videoHeight*scale;
  layout={x:(640-w)/2,y:(480-h)/2,w,h};
  const ratio=Math.min(1,1280/Math.max(vid.videoWidth,vid.videoHeight));
  stage.width=Math.round(vid.videoWidth*ratio);stage.height=Math.round(vid.videoHeight*ratio);
  show('dropper',false);show('stage',true);show('videoToolbar',true);
  $('vSeek').max=vid.duration;vid.playbackRate=+$('vRate').value;draw(null);
  if(currentFile&&window.SauServer){
   // Основной режим: сервер SauQadam (SuperAnimal-Quadruped + модель Zenodo), локальный или онлайн.
   // Если сервер недоступен, долго отвечает или ролик не проходит по лимитам — браузерный режим.
   progress('Проверяю сервер анализа…');
   const srv=await SauServer.available(s=>{if(runID!==id||s<3)return;
    $('vConclusion').textContent='Сервер просыпается';
    progress('Сервер SauQadam просыпается после простоя, обычно это 1–2 минуты. Подождите… '+s+' с');
    $('vTip').textContent='Онлайн-сервер выключается, когда им никто не пользуется. Следующие ролики будут обрабатываться сразу.'});check();
   const why=srv.ok?SauServer.fits(currentFile,vid.duration,srv):srv.reason;
   if(!why){
    phase='server';$('vConclusion').textContent='Анализ на сервере';
    $('vTip').textContent=srv.remote?'Ролик отправлен на сервер SauQadam (Google Cloud) и удаляется сразу после обработки.':
     'Ролик обрабатывается на этом компьютере (127.0.0.1:8765) и в интернет не уходит.';
    try{
     const r=await SauServer.analyse(currentFile,{signal:ctl.signal,progress:(s,f)=>{if(runID===id){progress(s);$('vLoader').value=f}}});check();
     const d=SauServer.describe(r);serverResult=r;
     $('vConclusion').textContent=d.conclusion;$('vConclusion').style.color=d.color||'';
     $('vBadge').textContent=d.badge;progress(d.status);$('vWarnings').textContent=d.warnings;
     $('scoreCard').replaceChildren(SauServer.card(r));show('scoreCard',true);$('vBadge').parentElement.hidden=true;show('vFrame',true);renderNow();
     $('vTip').textContent='Результат сервера SauQadam. Без сервера страница использует браузерный режим (RTMPose).';
     phase='done';active(false);refreshDebug();if(activeVideo)vid.play().catch(()=>{});
     return
    }catch(e){
     if(id!==runID)return;
     notice('Сервер не смог обработать ролик: '+(e.message||e)+'. Анализирую в браузере — это медленнее, а точность ниже.')
    }
   }else notice(srv.none?'Онлайн-версия анализирует видео в браузере (запасная модель). Новая модель SauQadam работает с сервером при локальном запуске (см. README).':
    'Сервер анализа недоступен: '+why+'. Анализирую в браузере — это медленнее, а точность ниже.')
  }
  if(vid.duration>20.05)throw Error('Браузерный режим принимает записи от 3 до 20 секунд, а сервер сейчас недоступен. Обрежьте ролик или попробуйте позже.');
  $('vTip').textContent='Идёт подготовка. Ролик не отправляется на сервер.';
  phase='models';await loadModels(s=>{if(runID===id)progress('Загружаю модели… '+s)},ctl.signal);check();
  let source=mkCtx(640,480),poseCtx=mkCtx(256,256),len=Math.ceil(vid.duration*15-.001);
  $('vConclusion').textContent='Отслеживание позы';$('vTip').textContent='Во время анализа видео движется по кадрам. Не закрывайте вкладку.';
  phase='decode';
  if(!window.VideoFrame)throw Error('Для чтения временных меток откройте видео в актуальном Chrome или Edge на localhost.');
  let previous=null;
  for(let i=0;i<len;i++){
   check();phase='decode';
   // Seeking exactly to n/15 may land one microsecond before the frame boundary.
   const target=Math.min(vid.duration-.003,i/15+.002);
   if(Math.abs(vid.currentTime-target)>.0001||vid.seeking){
    const ready=waitFor('seeked',ctl.signal);vid.currentTime=target;await ready;check()
   }
   const frame=new VideoFrame(vid);
   const time=frame.timestamp/1e6;
   frame.close();
   if(time<=samples.at(-1)?.time)continue;
   source.fillStyle='rgb(114,114,114)';source.fillRect(0,0,640,480);source.drawImage(vid,layout.x,layout.y,w,h);
   const record=await analyseFrame(source,poseCtx);check();
   const current=Background.capture(source,record.error?null:record.box,layout);
   record.bg=Background.match(previous,current);previous=current;
   record.time=time;samples.push(record);draw(record);
   $('vLoader').value=(i+1)/len;progress((i<len/2?'Ищу корову… ':'Ставлю точки… ')+'Кадр '+(i+1)+' из '+len+', корова в профиль — '+samples.filter(s=>s.valid).length+'.')
  }
  progress('Считаю походку…');phase='segment';summarize();
  $('vTip').textContent='Перемещайте ползунок, чтобы проверить положение скелета.';
  active(false);refreshDebug();show('vFrame',true);show('vMovie',!!(stage.captureStream&&window.MediaRecorder&&samples.some(s=>s.pp)));loopSeg=!!chosen;vid.currentTime=chosen?chosen.from:0;
  if(activeVideo)vid.play().catch(()=>{});
 }catch(e){
  if(id!==runID)return;
  active(false);$('vConclusion').textContent=phase==='models'?'Ошибка загрузки модели':'Нельзя оценить';
  lastPrediction=Stride.classify(globalThis.strideWeights,{error:phase},null);
  progress((labels[phase]||'Ошибка анализа')+'. '+(e.message||String(e)));
  $('vTip').textContent=phase==='decode'?'Проверьте длительность и формат записи.':'Проверьте модели и повторите анализ.';
  $('vWarnings').textContent=$('vTip').textContent;refreshDebug();
  if(String(e).includes('.onnx'))$('vAdvanced').open=true
 }
}
$('retry').onclick=()=>start(null);
$('replaceClip').onclick=$('pickClip').onclick=()=>$('videoInput').click();
$('videoInput').onchange=e=>{let f=e.target.files[0];if(f)start(f);e.target.value=''};
const target=$('dropTarget');
target.ondragover=e=>{e.preventDefault();target.classList.add('drag')};
target.ondragleave=()=>target.classList.remove('drag');
target.ondrop=e=>{e.preventDefault();target.classList.remove('drag');let f=e.dataTransfer.files[0];if(f&&!$('vMovie').disabled)start(f)};
['loadDet','loadPose'].forEach((key,i)=>$(key).onchange=e=>{localWeights[i]=e.target.files[0]||null});

$('vMovie').onclick=async()=>{
 const buttons=['camera','vMovie','vFrame','vPlay','vRate','vSeek','vMode','retry','replaceClip','tabDemo','vSegment'];
 buttons.forEach(k=>$(k).disabled=true);
 const prevTime=vid.currentTime,prevLoop=loopSeg,prevSpeed=vid.playbackRate,prevMode=onlySkeleton;
 let stream,rec,timer;
 try{
  vid.pause();loopSeg=false;onlySkeleton=false;vid.playbackRate=1;
  $('saveMsg').textContent='Запись ролика без звука. Оставьте вкладку открытой до конца видео.';
  if(vid.currentTime>0||vid.seeking){const waited=waitFor('seeked',aborter.signal);vid.currentTime=0;await waited}
  renderNow();stream=stage.captureStream(30);
  let mime=['video/mp4;codecs=avc1.42E01E','video/mp4','video/webm;codecs=vp8','video/webm'].find(t=>MediaRecorder.isTypeSupported(t));
  rec=new MediaRecorder(stream,mime?{mimeType:mime}:{});
  let chunks=[];
  rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
  const ended=new Promise((ok,fail)=>{
    let done=()=>{clearTimeout(timer);vid.removeEventListener('ended',done);if(rec.state==='recording')rec.stop()};
    rec.onstop=()=>{vid.removeEventListener('ended',done);ok()};
    rec.onerror=()=>{vid.removeEventListener('ended',done);fail(Error('Ошибка кодека'))};
    vid.addEventListener('ended',done);
    timer=setTimeout(()=>{vid.removeEventListener('ended',done);fail(Error('Время ожидания истекло'))},(vid.duration+10)*1000);
    rec.start();vid.play().catch(fail)
  });
  await ended;
  if(!chunks.length)throw Error('Нет записи');
  const type=rec.mimeType||chunks[0].type;saveBlob(new Blob(chunks,{type}),type.includes('mp4')?'SauQadam_tracking.mp4':'SauQadam_tracking.webm');
  $('saveMsg').textContent='Ролик с наложением подготовлен.';
 }catch(e){$('saveMsg').textContent='Запись ролика не удалась. Попробуйте сохранить отдельные кадры.'}
 finally{
  clearTimeout(timer);if(rec?.state==='recording')rec.stop();stream?.getTracks().forEach(t=>t.stop());
  vid.pause();vid.playbackRate=prevSpeed;onlySkeleton=prevMode;loopSeg=prevLoop;vid.currentTime=prevTime;
  buttons.forEach(k=>$(k).disabled=false);
 }
};
