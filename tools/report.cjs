// Summarise only saved browser runs. Never include a video or a video still.
const fs=require('node:fs');
const assert=require('node:assert/strict');
const Gait=require('../gait.js');
const jobs=[
 ['fixed','static'],['tracking','follow'],['pan','follow'],
 ['N (11)','follow'],['N (2)','follow'],['N (25)','static'],['L (1)','follow'],['N (20)','follow']
];
const read=(name,mode)=>JSON.parse(fs.readFileSync('.local/'+mode+'-'+name+'.json','utf8'));
const round=x=>Number.isFinite(x)?x.toFixed(3):'—';
function original(samples){
  // Longest contiguous candidate BEFORE the travel and coverage checks in segment().
  let group=[],longest=[];
  for(const s of samples){
    if(!s.row){if(s.error==='many')group=[];continue}
    const p=group.at(-1);
    if(p && (s.time-p.time>.201||s.dir!==p.dir||Math.abs(s.row[16]-p.row[16])>.42*p.height||
      Math.abs(s.height-p.height)>.33*p.height))group=[];
    group.push(s);
    while(s.time-group[0].time>6.6)group.shift();
    if(!longest.length||s.time-group[0].time>longest.at(-1).time-longest[0].time)longest=group.slice();
  }
  if(!longest.length)return {};
  const h=longest.map(r=>r.height).sort((a,b)=>a-b),m=(h.length-1)/2;
  const height=(h[Math.floor(m)]+h[Math.ceil(m)])/2;
  return {sec:longest.at(-1).time-longest[0].time,
    travel:longest[0].dir*(longest.at(-1).row[16]-longest[0].row[16])/height};
}
const fields=['clip','mode','version','read','detected','usable','candidate_s','travel','cycles_LF_RF_LH_RH',
 'RF_calls','answer','reasons','frame_errors','console_errors','status'];
const lines=[fields.join(',')];
for(const [name,mode] of jobs){
  for(const version of ['baseline',mode]){
    const {info,samples}=read(name,version);
    const before=version==='baseline';
    const result=before?null:Gait.analyse(samples,mode);
    const segment=before?original(samples):result.best||result.segments.sort((a,b)=>b.sec-a.sec)[0]||{};
    if(!before){
      assert.equal(!!result.best,info.answer==='Походка видна',name);
      assert.equal(info.calls,0);
      assert.deepEqual(result.best?.cycles,info.cycles);
    }
    const reasons=before?(info.calls?'':!segment.sec?'side':segment.sec<2.92?'short':
      segment.travel<1.05?'travel':'quality'):segment.reasons?.join('|')||(!result.best?'no_valid_pose':'');
    const row=[name,mode,before?'baseline':'SauQadam',info.frames,info.detected,info.usable,
      round(segment.sec),round(segment.travel),segment.cycles?.join('/')||'—',info.calls,info.answer,
      reasons,Object.entries(info.hist).map(([key,n])=>key+'='+n).join('|'),info.errors.join('|'),info.message];
    lines.push(row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(','));
  }
}
fs.mkdirSync('reports',{recursive:true});
fs.writeFileSync('reports/comparison.csv',lines.join('\n')+'\n');
for(const kind of ['frames','segments']){
  const file='tracking-'+kind+'.csv';
  fs.copyFileSync('.local/follow-'+file,'reports/'+file);
}

const plot=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 650" font-family="Arial,sans-serif" fill="#123834">',
 '<rect width="960" height="650" fill="#f5f7f3"/>',
 '<text x="48" y="48" font-size="28" font-weight="bold">SauQadam · Движение передних копыт</text>',
 '<text x="48" y="80" font-size="17">Смещение относительно корпуса в долях его длины, за вычетом среднего</text>',
 '<text x="48" y="115" fill="#00745d" font-size="17">● Левое</text><text x="176" y="115" fill="#385ac8" font-size="17">● Правое</text>'];
for(const [index,title] of ['Стабилизированный проход','Цифровое сопровождение','Панорама по неподвижному кадру'].entries()){
  const [name,mode]=jobs[index];
  const {samples}=read(name,mode);
  const {best}=Gait.analyse(samples,mode);
  const y=215+index*156;
  plot.push('<text x="48" y="'+(y-62)+'" font-size="19" font-weight="bold">'+title+'</text>',
    '<text x="910" y="'+(y-62)+'" font-size="17" text-anchor="end">'+(best?'Походка видна':'Циклы не найдены')+'</text>');
  for(const v of [-.4,0,.4]){
    const line=y-v*108;
    plot.push('<path d="M84 '+line+'H910" stroke="#c9d7d3"/><text x="72" y="'+(line+5)+'" font-size="14" text-anchor="end">'+String(v).replace('.',',')+'</text>');
  }
  for(const j of [0,1]){
    const values=samples.map(s=>s.relative[j]);
    assert.ok(values.every(Number.isFinite));
    const mean=values.reduce((a,b)=>a+b,0)/values.length;
    const points=samples.map((s,i)=>round(84+826*s.time/samples.at(-1).time)+','+round(y-(values[i]-mean)*108));
    plot.push('<polyline fill="none" stroke="'+['#00745d','#385ac8'][j]+'" stroke-width="2.6" stroke-linejoin="round" points="'+points.join(' ')+'"/>');
  }
}
for(let i=0;i<=4;i++)plot.push('<text x="'+(84+826*i/4.533333)+'" y="600" font-size="15" text-anchor="middle">'+i+' с</text>');
plot.push('<text x="48" y="635" font-size="14">Источник — CattleLameness N (11), три преобразования одной записи. Проверка движения, без оценки риска.</text></svg>');
fs.writeFileSync('reports/steps.svg',plot.join('\n')+'\n');
