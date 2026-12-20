const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const stride=require('../stride.js');
const root=process.argv[2]||'.baseline/source/data';
function table(file){
  const [head,...lines]=fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
  const keys=head.split(',');
  return lines.map(line=>{
    const cells=line.split(',');
    assert.equal(cells.length,keys.length);
    return Object.fromEntries(keys.map((k,i)=>[k,cells[i]]));
  });
}
const labels=table(path.join(root,'videos_lameness_scores.csv'));
const split=table('classifier/split.csv');
const groups=new Map(), ids=new Set(),sources=new Set();
assert.equal(labels.length,272);
assert.equal(split.length,labels.length);
for(const r of split){
  assert.ok(r.ID&&r.Video&&!ids.has(r.Video));
  ids.add(r.Video);
  const group=r.subset+'-'+r.validation_fold;
  assert.ok(!groups.has(r.ID)||groups.get(r.ID)===group);
  groups.set(r.ID,group);
}
const rows=labels.map(({Video,ID,hard_vote})=>{
  const group=split.find(s=>s.Video===Video);
  assert.ok(group&&group.ID===ID&&ids.delete(Video)&&/^[1-5]$/.test(hard_vote));
  const file='videos_keypoints/'+Video+'.csv', frames=table(path.join(root,file));
  const source=frames[0].video;
  assert.ok(source&&!sources.has(source),'Repeated source '+source);
  sources.add(source);
  const points=frames.map(r=>{
    assert.ok(r.video===source&&r.frame!==''&&Number.isInteger(+r.frame));
    return {t:(+r.frame-Number(frames[0].frame))/30,x:['LF','RF','LH','RH'].map(leg=>{
      const key=leg+'Hoof',v=r[key+'_x'];
      return v&&Number.isFinite(+v)&&+r[key+'_likelihood']>=.12?+v:null;
    })};
  });
  const data=stride.extract(points);
  return {sample_id:Video,cow_id:ID,source_video_id:source,source:'T-LEAP',path:file,
    original_label:+hard_vote,label:Number(+hard_vote>1),camera_mode:'fixed',split:group.subset,
    quality_status:data.error||'accepted',fold:+group.validation_fold,...data};
});
const output={schema:stride.schema,features:stride.names,node:process.version,rows};
fs.mkdirSync('.local',{recursive:true});
fs.writeFileSync('.local/stride.json',JSON.stringify(output));
console.log(rows.length,groups.size,rows.reduce((a,r)=>{a[r.quality_status]=(a[r.quality_status]||0)+1;return a},{}));
