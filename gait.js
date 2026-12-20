// All geometry stays in letterboxed detector pixels. No classifier inputs are built here.
const Gait = (() => {
  const feet = [7, 10, 13, 16];
  const names = ['LF', 'RF', 'LH', 'RH'];
  const average = a => a.reduce((s,x)=>s+x,0)/a.length;
  const quantile = (a,p) => [...a].sort((x,y)=>x-y)[Math.floor((a.length-1)*p)];
  const median = a => quantile(a,.5);
  const maxGap = .2;
  function orient(pp, {b, back}) {
    const reasons = [];
    const nose = pp[2], tail = pp[4], dir = Math.sign(nose[0]-tail[0]);
    const front = (pp[5][0]+pp[8][0])/2, rear = (pp[11][0]+pp[14][0])/2;
    const span = (front-rear)*dir;
    if (nose[2]<.16 || tail[2]<.13 || [5,8,11,14].some(i=>pp[i][2]<.1)) reasons.push('pose');
    if (Math.abs(nose[0]-tail[0])<.56*b.w || b.w<1.03*b.h || span<.27*b.w) reasons.push('side');
    const valid = !reasons.length;
    const visible = feet.map(i=>pp[i][2]>=.12 && pp[i][1]>=b.y+.58*b.h &&
      pp[i][1]<=b.y+1.08*b.h && Math.abs(pp[i][0]-b.cx)<=.56*b.w);
    if (visible.includes(false)) reasons.push('feet');
    const center=(front+rear)/2;
    const spine=[front,rear,center].map(x=>[x,back(x)]);
    const maskOK=spine.every(p=>Number.isFinite(p[1]));
    if (!maskOK) reasons.push('mask');
    if (Math.max(pp[0][2],pp[1][2])<.17) reasons.push('eyes');
    return {pp,box:b,dir,center,span,height:b.h,visible,valid,reasons,spine:maskOK?spine:null};
  }

  function prepare(samples,gap) {
    let previous, track=0;
    for(const s of samples) {
      s.rawReasons ??= s.reasons || [s.error || 'empty'];
      s.rawVisible ??= s.visible || [false,false,false,false];
      s.reasons = s.rawReasons.slice();
      s.visible = s.rawVisible.slice();
      s.track = null;
      s.recovered = [null,null,null,null];
      s.relative = [null,null,null,null];
      s.usable=false;
      if(!s.valid) {
        s.error=s.reasons[0];
        if(['many','side','empty','pose'].includes(s.error)) previous=null;
        continue;
      }
      const p=previous, dt=p?s.time-p.time:0;
      const boundary=!p || dt<=0 || dt>gap+1e-6 || s.dir!==p.dir ||
        (s.animalId!==p.animalId) || Math.abs(s.center-p.center)>.42*p.height ||
        Math.abs(s.box.cy-p.box.cy)>.35*p.height || Math.abs(s.height/p.height-1)>.33;
      if(boundary) {
        track++;
        if(p)s.reasons.push(s.dir!==p.dir?'turn':dt>gap?'gap':'identity');
      } else {
        // A sudden exchange of two well separated feet is ambiguous. Never relabel them.
        for(const a of [0,2]) {
          const b=a+1;
          if(![a,b].every(j=>s.visible[j]&&p.visible[j]))continue;
          const offset=(r,j)=>(r.pp[feet[j]][0]-r.center)/r.span;
          const delta=(j,k)=>Math.abs(offset(s,j)-offset(p,k));
          if(delta(a,a)+delta(b,b)>.42 && delta(a,b)+delta(b,a)<.15 &&
             Math.sign(offset(p,a)-offset(p,b))!==Math.sign(offset(s,a)-offset(s,b))) {
            s.visible[a]=s.visible[b]=false;
            s.reasons.push('swap');
          }
        }
      }
      s.track=track;
      s.usable=s.visible.filter(Boolean).length>=3;
      s.error=s.usable?null:'feet';
      previous=s;
    }
    // Fill only a bounded interior gap of a specific hoof. Keep raw observations intact.
    for(let leg=0;leg<4;leg++) {
      let start=null;
      for(const [i,s] of samples.entries()) {
        if(!s.track || s.reasons.includes('swap')) {start=null;continue}
        if(!s.visible[leg])continue;
        const p=samples[start], dt=p?s.time-p.time:Infinity;
        if(p && p.track===s.track && dt<=gap+1e-6 && dt>0 && i>start+1) {
          const a=p.pp[feet[leg]],b=s.pp[feet[leg]];
          if(Math.abs((a[0]-p.center)-(b[0]-s.center))<.42*p.span)
            for(let k=start+1;k<i;k++) {
              const t=(samples[k].time-p.time)/dt;
              samples[k].recovered[leg]=[0,1].map(j=>a[j]+t*(b[j]-a[j]));
            }
        }
        start=i;
      }
    }
    for(const [i,s] of samples.entries()) {
      if(!s.track)continue;
      const local=samples.slice(Math.max(0,i-3),i+4).filter(q=>q.track===s.track&&Math.abs(q.time-s.time)<=.22);
      const scale=median(local.map(r=>r.span));
      s.relative=feet.map((k,j)=>{
        const q=s.visible[j]?s.pp[k]:s.recovered[j];
        return q?s.dir*(q[0]-s.center)/scale:null;
      });
    }
  }

  function signal(clip,j,gap) {
    const observed=clip.filter(s=>s.visible[j]);
    const values=observed.map(s=>s.relative[j]);
    const amplitude=values.length?quantile(values,.95)-quantile(values,.05):null;
    const events=[], residuals=[];
    let chunk=[];
    function finish(){
      if(chunk.length<7){chunk=[];return}
      const filtered=chunk.map((s,i)=>{
        const v=median(chunk.slice(Math.max(0,i-1),i+2).map(q=>q.relative[j]));
        if(s.visible[j]&&i&&i<chunk.length-1)residuals.push(Math.abs(s.relative[j]-(chunk[i-1].relative[j]+chunk[i+1].relative[j])/2));
        return {v,t:s.time,seen:s.visible[j]};
      });
      const mid=median(filtered.map(x=>x.v)), band=Math.max(.035,.17*amplitude);
      let phase=0, lastUp=null;
      for(const {v,t,seen} of filtered) {
        if(!seen)continue;
        if(v<mid-band)phase=-1;
        if(v>mid+band && phase===-1) {
          if(lastUp!=null && t-lastUp>=.42 && t-lastUp<=2.2)events.push([lastUp,t]);
          lastUp=t;phase=1;
        }
      }
      chunk=[];
    }
    for(const s of clip) {
      if(s.relative[j]==null || (chunk.length && s.time-chunk.at(-1).time>gap+1e-6))finish();
      if(s.relative[j]!=null)chunk.push(s);
    }
    finish();
    const noise=residuals.length?median(residuals):null;
    const periods=events.map(([a,b])=>b-a);
    let period=periods.length?median(periods):null;
    const consistent=events.filter(([a,b])=>Math.abs(b-a-period)<=.36*period);
    // A clip can begin in the middle of a stride. In that case the first
    // low-to-high crossing is absent even though repeated maxima are clear.
    // Use maxima only as a conservative fallback and require two intervals.
    if (consistent.length===0 && values.length>=12 && amplitude>=.105) {
      const smooth=observed.map((s,i)=>median(observed.slice(Math.max(0,i-1),i+2)
        .map(q=>q.relative[j])));
      const peaks=[];
      for(let i=1;i<smooth.length-1;i++) {
        if(smooth[i]>=smooth[i-1] && smooth[i]>smooth[i+1] &&
           smooth[i]-Math.min(...smooth.slice(Math.max(0,i-4),Math.min(smooth.length,i+5)))>=.18*amplitude &&
           (!peaks.length || observed[i].time-observed[peaks.at(-1)].time>=.42))
          peaks.push(i);
      }
      const peakPeriods=peaks.slice(1).map((i,k)=>observed[i].time-observed[peaks[k]].time);
      const peakPeriod=peakPeriods.length?median(peakPeriods):null;
      const peakEvents=peakPeriods.map((d,k)=>[observed[peaks[k]].time,observed[peaks[k+1]].time])
        .filter(([a,b])=>peakPeriod && Math.abs((b-a)-peakPeriod)<=.36*peakPeriod);
      if(peakEvents.length>=2) {
        consistent.push(...peakEvents);
        period=peakPeriod;
      }
    }
    const good=observed.length>=.65*clip.length && amplitude>=.105 && noise!=null &&
      amplitude>5*noise && consistent.length>0;
    return {amplitude,noise,observed:observed.length,period,events:consistent,good};
  }

  function alternating(clip,a,b,legs) {
    const A=legs[a],B=legs[b];
    if(!A.good||!B.good||Math.abs(A.period-B.period)>.38*Math.max(A.period,B.period))return false;
    const pairs=clip.filter(s=>s.visible[a]&&s.visible[b]);
    if(pairs.length<12)return false;
    const mean=j=>average(pairs.map(s=>s.relative[j]));
    const x=mean(a),y=mean(b);
    const cov=average(pairs.map(s=>(s.relative[a]-x)*(s.relative[b]-y)));
    const rms=(j,m)=>Math.sqrt(average(pairs.map(s=>(s.relative[j]-m)**2)));
    return cov<-.2*rms(a,x)*rms(b,y);
  }

  function evaluate(clip,mode,gap) {
    const first=clip[0],last=clip.at(-1),sec=last.time-first.time;
    const travel=first.dir*(last.center-first.center)/median(clip.map(s=>s.height));
    let covered=0,missing=0,largest=0;
    for(let i=0;i<clip.length;i++) {
      const s=clip[i],dt=i?s.time-clip[i-1].time:0;
      if(s.usable && clip[i-1]?.usable)covered+=Math.min(dt,gap);
      else if(i && (s.usable||clip[i-1].usable))covered+=dt/2;
      missing+=dt;
      largest=Math.max(largest,missing);
      if(s.usable)missing=0;
    }
    const fraction=sec?covered/sec:0;
    const legs=feet.map((_,j)=>signal(clip,j,gap));
    const pairs=[[0,1],[2,3]].filter(([a,b])=>alternating(clip,a,b,legs));
    const cycles=legs.map(l=>l.good?l.events.length:0);
    const reasons=[];
    if(sec<2.92)reasons.push('short');
    if(largest>gap+1e-6)reasons.push('gap');
    if(fraction<.73 || clip.filter(s=>s.usable).length<sec*6)reasons.push('quality');
    if(!pairs.some(([a,b])=>Math.max(cycles[a],cycles[b])>=2))reasons.push('steps');
    if(mode==='static'&&travel<1.05)reasons.push('travel');
    const bg=clip.slice(1).map(s=>s.bg);
    // Bound accumulated registration uncertainty, even if every pair passed locally.
    const drift=bg.length && bg.every(m=>m?.ok)
      ? Math.sqrt(bg.reduce((sum,m)=>sum+m.error**2+1,0)) : null;
    const ground=drift!=null && drift<.08*median(clip.map(s=>s.height));
    return {from:first.time,to:last.time,track:first.track,dir:first.dir,sec,travel,
      fraction,maxGap:largest,legs,pairs,cycles,reasons,ground,drift,
      groundTravel:ground?first.dir*(last.center-first.center-bg.reduce((t,m)=>t+m.dx,0))/median(clip.map(s=>s.height)):null};
  }

  function analyse(samples,mode,gap=maxGap) {
    prepare(samples,gap);
    const segments=[];
    let group=[];
    function finish(){
      if(!group.length)return;
      for(let i=0;i<group.length;i++){
        let end=group.length-1;
        while(end>i&&group[end].time-group[i].time>6.6)end--;
        if(i && group[end].time-group[i].time<2.92)break;
        const result=evaluate(group.slice(i,end+1),mode,gap);
        segments.push(result);
      }
      group=[];
    }
    let lastGood;
    for(const s of samples) {
      if(!s.track || (group.length && s.track!==group[0].track)) {finish();lastGood=null}
      if(!s.usable) {if(group.length)group.push(s);continue}
      if(lastGood && s.time-lastGood.time>gap+1e-6) {
        finish();s.reasons.push('gap');
      }
      group.push(s);lastGood=s;
    }
    finish();
    const ranked=segments.filter(r=>!r.reasons.length).sort((a,b)=>{
      const pairDelta=b.pairs.length-a.pairs.length;
      if(pairDelta)return pairDelta;
      const cyclesA=a.cycles.reduce((sum,n)=>sum+n,0),cyclesB=b.cycles.reduce((sum,n)=>sum+n,0);
      if(cyclesB!==cyclesA)return cyclesB-cyclesA;
      const minA=Math.min(...a.cycles),minB=Math.min(...b.cycles);
      if(minB!==minA)return minB-minA;
      return b.sec*b.fraction-a.sec*a.fraction;
    });
    return {best:ranked[0]||null,ranked,segments};
  }
  return {analyse,orient,feet,names};
})();
if(typeof module!=='undefined')module.exports=Gait;
