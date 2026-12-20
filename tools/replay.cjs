// Run from repository root. Only local assets are served by Playwright.
const {chromium}=require('playwright');
const fs=require('node:fs'),path=require('node:path');
const [mode,...files]=process.argv.slice(2);
const old=mode==='baseline';
const origin='http://127.0.0.1:8174';
if(!['baseline','follow','static'].includes(mode)||!files.length)
  throw Error('Usage: node tools/replay.cjs baseline|static|follow clip.mp4 [...]');
async function run(){
 const browser=await chromium.launch({channel:process.env.BROWSER || 'msedge'});
 try {
 const page=await browser.newPage();
 const errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 await page.route('**/*',route=>{
   const u=new URL(route.request().url());
   if(u.origin===origin && /^\/(?:\.baseline\/team\/MalAI_Video\.html|index\.html|[a-z]+\.(?:js|css)|models\/[\w.-]+)$/.test(u.pathname))
     return route.fulfill({path:u.pathname.slice(1)});
   if(old&&['cdn.jsdelivr.net','huggingface.co'].includes(u.hostname)){
     const name=path.posix.basename(u.pathname);
     if(!/^[\w.-]+\.(?:js|wasm|mjs|onnx)$/.test(name))return route.abort();
     return route.fulfill({path:'models/'+name,headers:{'Access-Control-Allow-Origin':'*'},
       contentType:/m?js$/.test(name)?'text/javascript':name.endsWith('wasm')?'application/wasm':'application/octet-stream'});
   }
   return route.abort();
 });
 await page.goto(origin+(old?'/.baseline/team/MalAI_Video.html':'/index.html'));
 await page.evaluate(old=>{
   const original=infer;window.calls=0;
   infer=(...args)=>{calls++;return original(...args)};
   if(old){
     const locate=detect;
     detect=out=>{let d=locate(out);window.box=d.b;return d};
     const analyse=analyseFrame;
     analyseFrame=async(...args)=>({...await analyse(...args),box:window.box});
   }
 },old);
 if(!old)await page.selectOption('#camera',mode);
 fs.mkdirSync('.local',{recursive:true});
 for(const file of files){
   errors.length=0;
   const stem='.local/'+mode+'-'+path.parse(file).name;
   await page.evaluate(()=>{window.calls=0;window.before=runID});
   await page.setInputFiles('#videoInput',file);
   await page.waitForFunction(()=>runID>window.before&&!analysis,null,{timeout:900000});
   const data=await page.evaluate(old=>{
     vid.pause();
     const hist={};for(const s of samples)if(s.error)hist[s.error]=(hist[s.error]||0)+1;
     const info={answer:$('vConclusion').textContent,message:$('vStatus').textContent,frames:samples.length,
       detected:samples.filter(s=>s.box).length,usable:samples.filter(s=>old?s.row:s.usable).length,hist,calls,
       sec:chosen?.sec,travel:chosen?.travel,cycles:chosen?.cycles};
     if(!old){
       info.legacyCalls=calls;
       info.calls=Number(!!lastPrediction?.classifier_called);
       info.prediction=lastPrediction;
       info.extractor='yolov8n-seg+rtmpose-m-ap10k-256/15hz-v1';
     }
     return {info,samples,frames:old?null:frameCSV(),segments:old?null:segmentCSV()};
   },old);
   data.info.errors=errors.slice();
   console.log(file,data.info);
   fs.writeFileSync(stem+'.json',JSON.stringify(data));
   if(!old){
     fs.writeFileSync(stem+'-frames.csv',data.frames);
     fs.writeFileSync(stem+'-segments.csv',data.segments);
   }
   if(!data.samples.length)throw Error('No frames: '+data.info.message);
 }
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
