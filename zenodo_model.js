// SauQadam: модель хромоты на признаках походки (Zenodo, 39 точек SuperAnimal-Quadruped).
// Веса — zenodo_weights.js (globalThis.zenodoWeights). Признаки считает ml/features.py
// (порядок — weights.features). score(weights, features) -> {score, flag}.
(function(root){
  const f32=Math.fround;
  function tree(nodes,x,cast){let i=0;while(nodes[i][0]>=0){const [j,t,a,b]=nodes[i];i=(cast?f32(x[j]):x[j])<=t?a:b}return nodes[i][1]}
  function part(p,raw){
    const x=raw.map((v,i)=>Number.isFinite(v)?v:p.impute[i]);
    if(p.kind==='logistic'){let z=p.intercept;x.forEach((v,i)=>{z+=p.coef[i]*(v-p.mean[i])/p.scale[i]});return 1/(1+Math.exp(-z))}
    if(p.kind==='forest')return p.trees.reduce((s,t)=>s+tree(t,x,p.float32_split),0)/p.trees.length;
    if(p.kind==='boosting'){let z=p.init;for(const t of p.trees)z+=p.rate*tree(t,x,p.float32_split);return 1/(1+Math.exp(-z))}
    throw Error('Часть модели '+p.kind+' считается через ONNX');
  }
  function score(w,features){
    const raw=Array.isArray(features)?features:w.features.map(k=>features[k]);
    const s=w.parts.reduce((a,p)=>a+part(p,raw),0)/w.parts.length;
    return {score:s,flag:s>=w.threshold};
  }
  const api={score,part};
  if(typeof module!=='undefined')module.exports=api;else root.zenodoModel=api;
})(typeof globalThis!=='undefined'?globalThis:this);
