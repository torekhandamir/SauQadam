// The same extractor runs in Node during training and in the browser on a selected pass.
const Stride = (() => {
  const schema='paired-hooves-v1', hz=15;
  const names=['front_period_s','rear_period_s','front_range','rear_range',
    'front_repeat','rear_repeat','period_difference','range_difference','coordination'];
  const mean=a=>a.reduce((sum,x)=>sum+x,0)/a.length;
  const q=(a,p)=>[...a].sort((x,y)=>x-y)[Math.floor(p*(a.length-1))];
  const difference=(a,b)=>2*Math.abs(a-b)/(a+b);
  function correlation(pairs){
    if(pairs.length<10)return null;
    const x=mean(pairs.map(p=>p[0])), y=mean(pairs.map(p=>p[1]));
    let xx=0,yy=0,xy=0;
    for(const [a,b] of pairs){xx+=(a-x)**2;yy+=(b-y)**2;xy+=(a-x)*(b-y)}
    return xx*yy>1e-12?xy/Math.sqrt(xx*yy):null;
  }
  // Linear interpolation on the time axis only within a short, observed interval.
  function grid(rows,j,scale){
    const points=rows.filter(r=>Number.isFinite(r.x[j])&&Number.isFinite(r.x[j+1]))
      .map(r=>[r.t,(r.x[j]-r.x[j+1])/scale]);
    const series=[];
    let k=0;
    for(let i=0;i<=(rows.at(-1).t-rows[0].t)*hz+1e-6;i++){
      const t=rows[0].t+i/hz;
      while(k<points.length && points[k][0]<t-1e-6)k++;
      const a=points[k-1],b=points[k];
      if(b&&Math.abs(b[0]-t)<1e-6)series.push(b[1]);
      else if(a&&b&&b[0]-a[0]<=.200001)series.push(a[1]+(b[1]-a[1])*(t-a[0])/(b[0]-a[0]));
      else series.push(null);
    }
    return series;
  }
  function paired(a,b,lag=0){
    return a.flatMap((v,i)=>v!=null&&b[i+lag]!=null?[[v,b[i+lag]]]:[]);
  }
  function rhythm(a){
    const seen=a.filter(Number.isFinite);
    if(seen.length<.65*a.length)return {error:'visibility'};
    const range=q(seen,.9)-q(seen,.1);
    if(range<.15)return {error:'motion'};
    // Require both reversal at half a stride and recurrence at a full stride.
    let best=null;
    for(let lag=10;lag<=Math.min(33,Math.floor(a.length*.58));lag++){
      const pairs=paired(a,a,lag);
      if(pairs.length<Math.max(10,.4*(a.length-lag)))continue;
      const repeat=correlation(pairs),half=correlation(paired(a,a,Math.round(lag/2)));
      if(repeat==null||half==null)continue;
      const merit=repeat-.5*half;
      if(!best||merit>best.merit)best={merit,period:lag/hz,range,repeat,half};
    }
    return best&&best.repeat>.15&&best.half<-.1?best:{error:'rhythm'};
  }
  function extract(rows){
    if(rows.length<20||rows.at(-1).t-rows[0].t<2.9)return {error:'short'};
    if(rows.some((r,i)=>!Number.isFinite(r.t)||(i&&r.t<=rows[i-1].t)))return {error:'time'};
    const spans=rows.filter(r=>r.x.every(Number.isFinite)).map(({x})=>(x[0]+x[1]-x[2]-x[3])/2);
    if(spans.length<rows.length*.35)return {error:'visibility'};
    const scale=q(spans,.5);
    if(!Number.isFinite(scale)||Math.abs(scale)<1||spans.filter(s=>s/scale>.3).length<.85*spans.length)
      return {error:'orientation'};
    const front=grid(rows,0,scale),rear=grid(rows,2,scale);
    const f=rhythm(front),r=rhythm(rear);
    if(f.error||r.error)return {error:f.error||r.error};
    const sync=correlation(paired(front,rear));
    if(sync==null)return {error:'visibility'};
    const features=[f.period,r.period,f.range,r.range,f.repeat,r.repeat,
      difference(f.period,r.period),difference(f.range,r.range),Math.abs(sync)];
    return features.every(Number.isFinite)?{features}:{error:'missing'};
  }
  function fromVideo(samples,pass){
    const rows=samples.filter(s=>s.track===pass.track&&s.time>=pass.from&&s.time<=pass.to);
    if(rows.filter(s=>s.reasons.includes('swap')).length>.08*rows.length)return {error:'swap'};
    return extract(rows.map(s=>({t:s.time,x:Gait.feet.map((k,j)=>s.visible[j]?s.pp[k][0]:null)})));
  }
  // Choose on signal quality alone, before looking at any model parameters.
  function select(samples,ranked){
    let first;
    for(const pass of ranked){
      const data=fromVideo(samples,pass);
      if(!data.error)return {pass,data};
      first??={pass,data};
    }
    return first;
  }
  function score(m,x){
    if(m.kind==='logistic'){
      const z=x.reduce((v,a,i)=>v+m.coef[i]*(a-m.mean[i])/m.scale[i],m.intercept);
      return 1/(1+Math.exp(-z));
    }
    if(m.kind!=='forest'||!m.trees?.length)throw Error('Invalid weights');
    return mean(m.trees.map(tree=>{
      let node=tree[0];
      for(let n=0;n<tree.length;n++){
        const [i,v,l,r]=node;
        if(i===-1)return v;
        node=tree[Math.fround(x[i])<=v?l:r];
      }
      throw Error('Invalid tree');
    }));
  }
  function classify(m,data,pass){
    const log={model_version:m?.version??null,feature_schema:schema,feature_names:names,classifier_called:false,
      quality_status:pass?'accepted':'insufficient',features:data.features??null,score:null,
      threshold:m?.threshold??null,decision:'abstain',reason:data.error||null,
      start_s:pass?.from??null,end_s:pass?.to??null,cycles:pass?.cycles??null};
    if(data.error)return {...log,quality_status:'insufficient'};
    const x=data.features;
    if(!m||m.schema!==schema||JSON.stringify(m.features)!==JSON.stringify(names)||
       !Number.isFinite(m.threshold)||m.bounds?.length!==names.length)return {...log,reason:'model'};
    if(!x||x.length!==names.length||!x.every(Number.isFinite))return {...log,reason:'missing'};
    try{
      const out=x.findIndex((v,i)=>v<m.bounds[i][0]||v>m.bounds[i][1]);
      if(out>=0)return {...log,reason:'range',outside:names[out],quality_status:'out_of_range'};
      log.classifier_called=true;
      const value=score(m,x);
      if(!Number.isFinite(value)||value<0||value>1)throw Error('Invalid score');
      return {...log,score:value,decision:value>=m.threshold?'positive':'negative'};
    }catch{return {...log,reason:'model'}}
  }
  return {schema,names,extract,fromVideo,select,score,classify};
})();
if(typeof module!=='undefined')module.exports=Stride;
