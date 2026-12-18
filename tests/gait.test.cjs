const {test}=require('node:test');
const assert=require('node:assert/strict');
const Gait=require('../gait.js');

function walk({fps=15,dir=1,speed=0,steps=true,seconds=4,jitter=0}={}){
  return Array.from({length:Math.floor(fps*seconds)+1},(_,i)=>{
    const time=i/fps+jitter*Math.sin(i*2);
    const center=320+dir*speed*(time-seconds/2);
    const pp=Array.from({length:17},()=>[center,110,.9]);
    pp[2][0]+=100*dir;pp[4][0]-=98*dir;
    for(const k of [5,8,11,14])pp[k][0]+=(k<10?60:-60)*dir;
    Gait.feet.forEach((k,j)=>{
      const phase=2*Math.PI*time/1.07+j*Math.PI+(j>=2?.6:0);
      const dx=steps?(j===1?14:22)*Math.sin(phase):0;
      pp[k]=[center+dir*((j<2?60:-60)+dx),218,.88];
    });
    const b={cx:center,cy:150,x:center-110,y:75,w:220,h:150,score:.9};
    return {...Gait.orient(pp,{b,back:()=>80}),time};
  });
}
test('A: stationary camera, actual steps and sufficient travel in both directions',()=>{
  for(const dir of [-1,1]){
    const r=Gait.analyse(walk({speed:60,dir}),'static').best;
    assert.ok(r.travel>1.05);assert.ok(r.cycles.every(k=>k>=2));
  }
});
test('B: following, time jitter, uneven amplitudes, 10–30 fps, both directions',()=>{
  for(const fps of [10,15,24,30])for(const dir of [-1,1]){
    const r=Gait.analyse(walk({fps,dir,jitter:.006}),'follow').best;
    assert.equal(Math.abs(r.travel),0);assert.equal(r.groundTravel,null);
    assert.equal(r.pairs.length,2);
  }
  assert.equal(Gait.analyse(walk(),'static').best,null);
});
test('C: common camera shift, zoom-independent jitter and no alternating legs',()=>{
  for(const mode of ['static','follow']){
    const s=walk({speed:60,steps:false});
    for(const [i,r] of s.entries())for(const leg of Gait.feet)r.pp[leg][0]+=Math.sin(i*.4)*1.2;
    assert.equal(Gait.analyse(s,mode).best,null);
    for(const [i,r] of s.entries())for(const leg of Gait.feet)r.pp[leg][0]+=Math.sin(i*.4)*22;
    assert.equal(Gait.analyse(s,mode).best,null);
  }
});
test('D: only one internal, short occlusion is recovered, without changing raw points',()=>{
  const s=walk();
  for(const i of [0,20,21,60])s[i].visible[0]=false;
  const raw=structuredClone(s[20].pp);
  const {best}=Gait.analyse(s,'follow');
  assert.ok(best);assert.equal(best.legs[0].observed,57);
  assert.deepEqual(s[20].pp,raw);assert.equal(s[20].usable,true);
  assert.deepEqual(s[20].recovered.map(Boolean),[true,false,false,false]);
  for(const i of [0,60])assert.equal(s[i].recovered[0],null);
  const limited=walk();limited[20].visible[0]=false;
  Gait.analyse(limited,'follow',.11);
  assert.equal(limited[20].recovered[0],null);
});
test('E: no interpolation or segment across an identity, turn, time or visibility break',()=>{
  for(const change of ['animal','turn','lost','time','many']){
    const s=walk();
    for(const r of s.slice(30)){
      if(change==='animal')r.animalId='B';
      if(change==='turn')r.dir=-1;
      if(change==='time')r.time+=.4;
    }
    if(change==='lost')for(const r of s.slice(27,33))r.visible.fill(false);
    if(change==='many')s[30]={time:2,error:'many'};
    s[29].visible[0]=false;
    assert.equal(Gait.analyse(s,'follow').best,null,change);
    assert.equal(s[29].recovered[0],null);
  }
});
test('Possible near/far swap is flagged and excluded from interpolation',()=>{
  const s=walk();
  [s[4].pp[7],s[4].pp[10]]=[s[4].pp[10],s[4].pp[7]];
  Gait.analyse(s,'follow');
  assert.ok(s[4].reasons.includes('swap'));
  assert.equal(s[4].recovered[0],null);
});
test('A long gap in a single hoof is never filled',()=>{
  const s=walk();
  for(const r of s.slice(13,28))r.visible[0]=false;
  Gait.analyse(s,'follow');
  assert.ok(s.slice(13,28).every(r=>r.recovered[0]===null));
});
test('Stationary cow with a single abrupt leg movement has no repeated steps',()=>{
  const s=walk({steps:false});
  s[15].pp[7][0]+=40;
  assert.equal(Gait.analyse(s,'follow').best,null);
});
test('Window ranking keeps both leg pairs and does not discard a cycle that starts mid-stride',()=>{
  const s=walk({speed:0,seconds:6});
  const r=Gait.analyse(s,'follow').best;
  assert.ok(r);
  assert.equal(r.pairs.length,2);
  assert.ok(r.cycles.reduce((a,b)=>a+b,0)>=6);
});
