const {test}=require('node:test');
const assert=require('node:assert/strict');
const {match}=require('../background.js');
function field(shift){
  const grey=new Uint8Array(160*120);
  for(let y=0;y<120;y++)for(let x=0;x<160;x++){
    const dx=shift(y),u=x-dx;
    grey[y*160+x]=Math.floor(127+125*Math.sin(23*u+7*y+u*y*.013));
  }
  return {grey,outside:(x,y)=>x<48||x>112||y<27||y>93};
}
test('Background consensus detects translation outside the excluded rectangle',()=>{
  const r=match(field(()=>0),field(()=>3));
  assert.ok(r.ok);assert.equal(r.dx,12);assert.equal(r.dy,0);
});
test('Flat background, occlusion, or incompatible motion are unavailable',()=>{
  const a=field(()=>0);
  assert.equal(match(a,null),null);
  assert.equal(match(a,field(y=>y<60?-4:4)).ok,false);
  a.grey.fill(42);
  assert.equal(match(a,a).ok,false);
});
