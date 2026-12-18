const fields=['LFHoof','RFHoof','LHHoof','RHHoof','Nose','HeadTop','Spine1','Spine2','Spine3'];
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const quant=(a,p)=>{let v=[...a].sort((a,b)=>a-b),x=(v.length-1)*p,i=Math.floor(x);return v[i]+(x-i)*((v[i+1]??v[i])-v[i])};
const med=a=>quant(a,.5),amp=a=>quant(a,.95)-quant(a,.05),sd=a=>{const m=avg(a);return Math.sqrt(avg(a.map(v=>(v-m)**2)))};
const diff=(x,k)=>x.slice(k).map((v,i)=>v-x[i]);
const bound=(x,l,h)=>Math.min(h,Math.max(l,x));
function parseCSV(txt){
 let lines=txt.trim().split(/\r?\n/).filter(s=>s.trim()),split=s=>s.split(',').map(x=>x.trim().replace(/^"|"$/g,''));
 let header=split(lines.shift()||''),keys=['frame',...fields.flatMap(n=>[n+'_x',n+'_y'])],ids=keys.map(k=>header.indexOf(k));
 if(ids.includes(-1))throw Error('Нужен CSV с колонкой frame и координатами девяти точек T-LEAP. Скачайте пример для сверки.');
 if(lines.length<60||lines.length>450)throw Error('Нужно от 60 до 450 кадров одного прохода.');
 let prev=null;
 return lines.map(s=>{let r=split(s),a=ids.map(k=>r[k]?Number(r[k]):NaN);
 if(!a.every(Number.isFinite)||prev!==null&&a[0]!==prev+1)throw Error('Проверьте координаты и порядок кадров. Пропуски недопустимы.');
 prev=a.shift();return a.map(v=>Math.round(v*100)/100)});
}
function infer(rows){
 const h=med(rows.flatMap(r=>[r[1],r[3],r[5],r[7]]))-med(rows.flatMap(r=>[r[13],r[15]])),n=rows.length;
 if(!(h>0&&med(rows.map(r=>r[12]-r[14]))>=.3*h&&rows[n-1][16]-rows[0][16]>=h))throw Error('Проверьте ракурс. Нужна одна корова в профиль, идущая слева направо.');
 const p=rows.map((r,i)=>r.map((v,j)=>med([-2,-1,0,1,2].map(k=>rows[bound(i+k,0,n-1)][j]))/h));
 let f={};
 function stats(name,a){f[name+'_median']=med(a);f[name+'_range']=amp(a);f[name+'_sd']=sd(a)}
 stats('arch',p.map(r=>{let s=Math.max(.15,r[12]-r[14]);return (r[15]+(r[13]-r[15])*(r[16]-r[14])/s-r[17])/s}));
 for(let [name,a,b] of [['back_tilt',13,15],['head_height',11,13],['nose_height',9,13],['head_forward',10,12],['head_angle',8,10],['body_span',12,14],['left_gap',0,4],['right_gap',2,6]])stats(name,p.map(r=>r[a]-r[b]));
 stats('neck',p.map(r=>r[11]-2*r[13]+r[17]));
 for(let i=4;i<=8;i++){
   let y=p.map(r=>r[2*i+1]),ym=avg(y),mx=(n-1)/2,b=avg(y.map((v,j)=>(v-ym)*(j-mx)))*12/(n*n-1);
   let d=y.map((v,j)=>v-ym-b*(j-mx));
   f['vertical_'+i]=amp(d);f['motion_'+i]=sd(diff(d,4))
 }
 stats('speed',diff(p.map(r=>r[16]),10).map(v=>v/10));f.speed_avg=(p[n-1][16]-p[0][16])/(n-1);
 function hoof(i){let v=diff(p.map(r=>r[i]),4).map(t=>t/4),tr=p.map(r=>r[i]-r[16]),y=p.map(r=>r[i+1]);
 return [amp(tr),sd(tr),amp(y),sd(y),v.filter(k=>k<.012).length/v.length,quant(v,.9),med(tr),sd(v)]}
 for(let [name,i,j] of [['front',0,2],['rear',4,6]]){
   let a=hoof(i),b=hoof(j);
   ['reach','spread','lift','lift_sd','stance','swing','placement','velocity_sd'].forEach((k,l)=>{f[name+'_'+k]=(a[l]+b[l])/2;f[name+'_asym_'+k]=Math.abs(a[l]-b[l])});
   stats(name+'_separation',p.map(r=>Math.abs(r[i]-r[j])))
 }
 let arr=model.features.map(k=>Math.fround(f[k]));
 if(!arr.every(Number.isFinite))throw Error('Не удалось рассчитать признаки.');
 let score=avg(model.trees.map(tree=>{let i=0;while(tree[i][0]>=0){let [j,t,a,b]=tree[i];i=arr[j]<=t?a:b}return tree[i][1]}));
 return {score,flag:score>=model.threshold,p,features:f}
}
function toCSV(c){
 return ['frame,'+fields.flatMap(x=>[x+'_x',x+'_y']).join(','),...c.rows.map((r,i)=>i+','+r.join(','))].join('\n')
}
function assess(){return cases.map(c=>{let {score,flag}=infer(c.rows);return {v:c.v,id:c.id,grade:c.grade,score,flag,ok:flag===(c.grade>=2)}})}
