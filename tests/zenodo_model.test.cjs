const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {score,part}=require('../zenodo_model.js');
const root=path.join(__dirname,'..');
const wfile=path.join(root,'zenodo_weights.js'),ffile=path.join(__dirname,'fixtures','zenodo_scores.json');
test('Zenodo: JS-оценки совпадают с Python на 40 клипах train',{skip:!fs.existsSync(wfile)||!fs.existsSync(ffile)},()=>{
  new Function(fs.readFileSync(wfile,'utf8'))();
  const w=globalThis.zenodoWeights,fx=JSON.parse(fs.readFileSync(ffile,'utf8'));
  assert.deepEqual(fx.features,w.features);
  fx.rows.forEach((r,i)=>{
    const raw=r.map(v=>v===null?NaN:v);
    const p=w.parts.find(q=>q.name===(fx.part??q.name)&&q.kind!=='cnn_onnx');
    const s=part(p,raw);
    assert.ok(Math.abs(s-fx.scores[i])<1e-9,`${fx.keys[i]}: ${s} vs ${fx.scores[i]}`);
  });
});
test('Zenodo: пропущенный признак заменяется медианой обучения',{skip:!fs.existsSync(wfile)},()=>{
  new Function(fs.readFileSync(wfile,'utf8'))();
  const w=globalThis.zenodoWeights;
  const p=w.parts.find(q=>q.impute);
  if(!p)return;
  const a=part(p,p.impute.slice()),b=part(p,w.features.map(()=>NaN));
  assert.ok(Math.abs(a-b)<1e-12);
});
