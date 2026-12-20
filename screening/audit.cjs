// Exploratory measurements on development cows only. Never used for selection on test.
const fs=require('node:fs'),path=require('node:path');
const {extract}=require('../stride.js');
const data=JSON.parse(fs.readFileSync('.local/stride.json','utf8'));
const root=process.argv[2]||'.baseline/source/data';
const cases=data.rows.filter(r=>r.split==='dev');
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const median=a=>[...a].sort((a,b)=>a-b)[Math.floor(a.length/2)];
function variability(rows,j){
  const xs=rows.map(row=>row.x[j]-row.x[j+1]);
  const mid=median(xs);
  const periods=[];
  let start;
  for(let i=1;i<xs.length;i++){
    if(xs[i-1]>=mid||xs[i]<mid)continue;
    const t=rows[i].t;
    if(start!=null&&t-start>=.65&&t-start<=2.2)periods.push(t-start);
    start=t;
  }
  if(periods.length<3)return null;
  const m=mean(periods);
  return Math.sqrt(mean(periods.map(p=>(p-m)**2)))/m;
}
const stats={};
for(const r of cases){
  const [header,...body]=fs.readFileSync(path.join(root,r.path),'utf8').trim().split(/\r?\n/);
  const cols=header.split(',');
  const rows=body.map(line=>{
    const v=line.split(','),get=k=>Number(v[cols.indexOf(k)]);
    return {t:get('frame')/30,x:['LF','RF','LH','RH'].map(l=>get(l+'Hoof_x'))};
  });
  for(const [name,j] of [['front',0],['rear',2]]){
    const cv=variability(rows,j);
    if(cv!=null)(stats[name]??=[]).push(cv);
  }
  const transforms={
    subsample:rows.filter((_,i)=>i%2===0),
    gaps:rows.map((r,i)=>i%10? r:{...r,x:[null,...r.x.slice(1)]}),
    switchSide:rows.map((r,i)=>i<rows.length/2?r:{...r,x:[r.x[1],r.x[0],r.x[2],r.x[3]]})
  };
  for(const [name,points] of Object.entries(transforms)){
    const {features}=extract(points);
    if(features)(stats[name]??=[]).push(features.map((v,j)=>Math.abs(v-r.features[j])));
  }
}
const report={development:cases.length};
for(const [key,values] of Object.entries(stats)){
  report[key]={measured:values.length};
  if(Array.isArray(values[0]))report[key].median_abs_change=data.features.map((_,i)=>median(values.map(v=>v[i])));
  else report[key].median_cv=median(values);
}
console.log(JSON.stringify(report,null,2));
fs.writeFileSync('screening/audit.json',JSON.stringify(report,null,2)+'\n');
