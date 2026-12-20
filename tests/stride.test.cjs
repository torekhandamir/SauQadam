const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs');
const stride=require('../stride.js');
require('../weights.js');
const model=globalThis.strideWeights;
function walk(hz=30){
  return Array.from({length:5*hz},(_,i)=>{
    const t=i/hz, phase=2*Math.PI*t, f=35*Math.sin(phase), r=33*Math.cos(phase);
    return {t,x:[150+f,150-f,50+r,50-r]};
  });
}
test('Pair features ignore pan, scale, direction and a consistent limb exchange',()=>{
  const a=walk(), ref=stride.extract(a).features;
  assert.equal(ref[0],1);assert.equal(ref[1],1);
  for(const rows of [walk(15),a.map(({t,x})=>({t,x:x.map(v=>-v*3+500*t)})),
    a.map(({t,x:[a,b,c,d]})=>({t,x:[b,a,c,d]}))]){
    const actual=stride.extract(rows).features;
    actual.forEach((v,i)=>assert.ok(Math.abs(v-ref[i])<1e-10));
  }
});
test('Short gaps are bounded, missing legs, reversed time and still frames are rejected',()=>{
  const rows=walk(15);
  rows[4].x[1]=null;
  assert.equal(stride.extract(rows).features[0],1);
  for(const row of rows.slice(10,60))row.x[1]=null;
  assert.equal(stride.extract(rows).error,'visibility');
  assert.equal(stride.extract(walk().reverse()).error,'short');
  assert.equal(stride.extract(walk().map(({t})=>({t,x:[100+t,120+t,5+t,20+t]}))).error,'motion');
  assert.equal(stride.extract(walk().map(({t,x})=>({t,x:t>2?x.map(v=>-v):x}))).error,'orientation');
});
test('No default prediction for missing weights, incompatible features or an outlier',()=>{
  const data=stride.extract(walk()),pass={from:0,to:5};
  for(const [m,d,reason] of [[null,data,'model'],[{...model,schema:'old'},data,'model'],
    [model,{features:[NaN]},'missing'],[model,{features:data.features.map(v=>v+50)},'range']]){
    const r=stride.classify(m,d,pass);
    assert.equal(r.reason,reason);assert.equal(r.score,null);assert.equal(r.classifier_called,false);
  }
});
test('Fresh JS process matches all available sklearn scores', {skip:!fs.existsSync('.local/sklearn.json')},()=>{
  const examples=JSON.parse(fs.readFileSync('.local/sklearn.json'));
  assert.equal(examples.length,272);
  const diffs=examples.map(({x,score})=>Math.abs(stride.score(model,x)-score));
  assert.ok(Math.max(...diffs)<1e-10);
});
