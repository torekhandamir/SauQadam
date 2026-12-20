let windows=[],phase='decode';
let lastPrediction=null;
const screeningAdvice={
  model:'Проверьте файл weights.js в папке приложения и перезагрузите страницу.',
  visibility:'Не хватает совместных наблюдений обеих пар копыт. Снимите проход сбоку без перекрытий.',
  orientation:'Не удаётся определить масштаб. Нужен прямой проход боком к камере.',
  time:'Нарушен порядок временных меток видео.',
  motion:'Размах движения копыт слишком мал для измерения шага.',
  rhythm:'Не удалось подтвердить повторяемость движения обеих пар ног.',
  missing:'Набор измерений неполный. Классификация пропущена.',
  range:'Измерения выходят за диапазон обучения модели.'
};
const measurementNames=['Период передней пары, с','Период задней пары, с',
  'Размах передней пары','Размах задней пары','Повторяемость передних шагов',
  'Повторяемость задних шагов','Различие периодов','Различие размахов','Согласованность пар'];
function rangeMessage(key,features){
  const i=Stride.names.indexOf(key);
  if(i<0)return '';
  const [low,high]=globalThis.strideWeights.bounds[i];
  const value=x=>x.toFixed(3).replace('.',',');
  return ' '+measurementNames[i]+' — '+value(features[i])+'. Допустимые границы модели — '+value(low)+'…'+value(high)+'.';
}
const labels={
  decode:'Чтение видео',models:'Загрузка моделей',detector:'Поиск коровы',pose:'Определение позы',
  segment:'Проверка прохода',done:'Проверка завершена',empty:'Корова потеряна',many:'Несколько животных',
  feet:'Копыта видны частично',side:'Нужен вид сбоку',eyes:'Глаза не видны',mask:'Не виден контур спины',
  turn:'Поворот',identity:'Смена траектории',gap:'Долгий разрыв',steps:'Циклы не подтверждены',
  short:'Короткий участок',quality:'Мало наблюдений',travel:'Малое смещение',swap:'Возможна путаница ног'
};
const advice={
  many:'Снимите одну корову отдельно от стада.',side:'Снимайте строго сбоку, пока корова идёт прямо.',
  empty:'Приблизьтесь к животному и проверьте освещение.',pose:'Оставьте в кадре голову, плечи и основание хвоста.',
  feet:'Покажите все копыта над ровной поверхностью.',gap:'Следите, чтобы ноги не исчезали из кадра.',
  steps:'Повторяющиеся шаги не видны. Снимите несколько полных шагов в профиль.',
  travel:'Корова почти не смещается в кадре. Если вы двигались рядом, выберите режим сопровождения.',
  short:'Снимите более длинный проход без поворотов, хотя бы 3 секунды.',quality:'Снимите ноги крупнее при хорошем свете.',
  identity:'Не переключайтесь между животными.',turn:'Снимите прямой участок до или после поворота.',
  swap:'Копыта перекрываются. Снимите ещё один проход строго сбоку.'
};
const fixed=x=>Number.isFinite(x)?+x.toFixed(5):'';
function csv(rows) {
  if(!rows.length)return '';
  const keys=Object.keys(rows[0]);
  const quote=value=>'"'+String(value??'').replaceAll('"','""')+'"';
  return [keys.join(','),...rows.map(row=>keys.map(k=>quote(row[k])).join(','))].join('\r\n');
}
function frameCSV(records=samples) {
  const {x,y,w,h}=layout;
  const px=p=>p?fixed((p[0]-x)*vid.videoWidth/w):'';
  const py=p=>p?fixed((p[1]-y)*vid.videoHeight/h):'';
  return csv(records.map(s=>{
    const reasons=s.reasons||[s.error].filter(Boolean);
    const row={time_s:s.time,camera:$('camera').value,track:s.track,detector:fixed(s.box?.score),
      direction:s.dir,body_center_x:s.valid?fixed((s.center-x)*vid.videoWidth/w):'',
      body_span_px:s.valid?fixed(s.span*vid.videoWidth/w):'',
      status:s.usable?'usable':s.error||'excluded',first:reasons[0],reasons:reasons.join('|'),
      observed:Gait.names.filter((_,j)=>s.visible?.[j]).join('|'),
      recovered:Gait.names.filter((_,j)=>s.recovered?.[j]).join('|')};
    for(let i=0;i<17;i++){
      const p=s.pp?.[i],leg=Gait.feet.indexOf(i);
      row['p'+i+'_x']=px(p);row['p'+i+'_y']=py(p);row['p'+i+'_score']=fixed(p?.[2]);
      row['p'+i+'_seen']=leg>=0?+!!s.visible?.[leg]:+(p?.[2]>=.12);
    }
    Gait.names.forEach((name,j)=>{
      row[name+'_rel']=fixed(s.relative?.[j]);
      row[name+'_interp_x']=px(s.recovered?.[j]);row[name+'_interp_y']=py(s.recovered?.[j]);
    });
    for(let i=0;i<3;i++){
      row['back'+(i+1)+'_x']=px(s.spine?.[i]);row['back'+(i+1)+'_y']=py(s.spine?.[i]);
    }
    for(const key of ['count','ratio','cells','error','dx','dy','ok'])row['bg_'+key]=s.bg?.[key]??'';
    return row;
  }));
}
function segmentCSV(){
  return csv(windows.map(r=>{
    const row={camera:$('camera').value,track:r.track,from_s:r.from,to_s:r.to,duration_s:r.sec,
      usable_fraction:r.fraction,max_gap_s:r.maxGap,travel:r.travel,ground_travel:r.groundTravel,drift_estimate_px:r.drift,
      direction:r.dir,accepted:!r.reasons.length,selected:r===chosen,first:r.reasons[0],reasons:r.reasons.join('|'),
      pairs:r.pairs.map(pair=>pair.map(i=>Gait.names[i]).join('-')).join('|'),
      risk:r===chosen?lastPrediction?.decision:'not_selected'};
    r.legs.forEach((leg,i)=>{
      const prefix=Gait.names[i]+'_';
      for(const key of ['amplitude','noise','observed','period','good'])row[prefix+key]=leg[key];
      row[prefix+'cycles']=leg.events.map(pair=>pair.map(fixed).join('-')).join('|');
    });
    return row;
  }));
}
function downloadCSV(text,name){
  saveBlob(new Blob(['\ufeff',text],{type:'text/csv;charset=utf-8'}),'SauQadam_'+name+'.csv');
}
$('frames').onclick=()=>downloadCSV(frameCSV(),'frames');
$('segments').onclick=()=>downloadCSV(segmentCSV(),'segments');
$('journal').onclick=()=>saveBlob(new Blob([JSON.stringify(lastPrediction,null,2)],{type:'application/json'}),'SauQadam_prediction.json');
$('debug').onchange=()=>{show('diagnostics',$('debug').checked);refreshDebug()};
function counts(records) {
  const hist={};
  for(const s of records)for(const key of s.reasons||[])hist[key]=(hist[key]||0)+1;
  return Object.entries(hist).sort((a,b)=>b[1]-a[1]);
}
function refreshDebug(){
  $('journal').disabled=!lastPrediction||analysis;
  $('frames').disabled=!samples.length||analysis;
  $('segments').disabled=!windows.length||analysis;
  const summary=list=>counts(list).map(([k,v])=>(labels[k]||k)+' — '+v).join(', ')||'нет';
  $('debugSummary').textContent=[
    labels[phase]+'. Кадров — '+samples.length+', обнаружений — '+samples.filter(s=>s.box).length+
      ', пригодных — '+samples.filter(s=>s.usable).length+'.',
    'Отметки кадров — '+summary(samples)+'.',
    'Участков — '+windows.length+'. Причины отказа — '+summary(windows)+'.',
    chosen?'Смещение в высотах корпуса — '+chosen.travel.toFixed(2)+'. Циклы LF / RF / LH / RH — '+chosen.cycles.join(' / ')+'.':'',
    'Движение относительно земли '+(chosen?.ground?'оценено по фону.':'не подтверждено.'),
    lastPrediction?JSON.stringify(lastPrediction,null,2):''
  ].filter(Boolean).join('\n');
}
function summarize(){
  const result=Gait.analyse(samples,$('camera').value);
  const selected=Stride.select(samples,result.ranked);
  chosen=selected?.pass||null;windows=result.segments;phase='done';loopSeg=!!chosen;
  const good=samples.filter(s=>s.usable).length;
  $('vBadge').textContent=good+' из '+samples.length;
  const longest=windows.reduce((a,b)=>!a||a.sec<b.sec?b:a,null);
  const frequent=counts(samples).find(([key,n])=>advice[key]&&n>samples.length*.18);
  const cause=longest?.sec>=2.92?longest.reasons[0]:frequent?.[0]||longest?.reasons[0];
  const data=selected?.data||{error:cause||'quality'};
  lastPrediction=Stride.classify(globalThis.strideWeights,data,chosen);
  const {decision,reason,features,outside}=lastPrediction;
  const positive=decision==='positive', scored=decision!=='abstain';
  $('vConclusion').textContent=positive?'Модель видит признаки хромоты':
    scored?'Модель не выявила явных признаков хромоты':reason==='model'?'Ошибка загрузки модели':'Нельзя оценить';
  $('vConclusion').style.color=positive?'#a53d1d':scored?'#087158':'';
  const fmt=x=>x.toFixed(2).replace('.',',');
  progress(chosen?'Фрагмент '+fmt(chosen.from)+'–'+fmt(chosen.to)+' с. Циклы LF / RF / LH / RH — '+chosen.cycles.join(' / ')+'.':
    'Нет непрерывного участка ходьбы. '+(labels[reason]||''));
  show('observations',scored);
  $('observations').textContent=scored?'Наблюдения по видео · Период передней пары — '+fmt(features[0])+
    ' с. Период задней пары — '+fmt(features[1])+' с.':'';
  $('vWarnings').textContent=positive?'Покажите животное ветеринару. Это предварительная оценка.':
    scored?'Результат не исключает хромоту.':(screeningAdvice[reason]||advice[reason]||advice.quality)+
      rangeMessage(outside,features);
  show('vSegment',!!chosen);show('vSave',!!chosen);refreshDebug();
}
