// SauQadam. COCO class 19, YOLOv8n-seg and RTMPose-m AP-10K.
const visionFiles=[
 ['yolov8n-seg.onnx','https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/yolov8n-seg.onnx','9373c971598d799b54e6911e5a665b99653eb0be611471c28ae9dc3676a6a995'],
 ['rtmpose-m_ap10k_256.onnx','https://huggingface.co/hr16/UnJIT-DWPose/resolve/main/rtmpose-m_ap10k_256.onnx','1cfd1c86e0d9e5d5f95178bcd95ee9a4e8386a624cd3c57519f27ff58cac7f28']
];
const sessions=[],localWeights=[],cdns=[...(location.protocol.startsWith('http')?[new URL('models/',location.href).href]:[]),'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/','https://unpkg.com/onnxruntime-web@1.20.1/dist/'];
async function runtime(){
 if(window.ort)return;
 for(const base of cdns){
  try{await new Promise((ok,fail)=>{let script=document.createElement('script');script.src=base+'ort.min.js';script.onload=ok;script.onerror=fail;let id=setTimeout(()=>{script.remove();fail()},20000);script.onload=()=>{clearTimeout(id);ok()};document.head.append(script)});
    if(!window.ort)continue;ort.env.wasm.wasmPaths=base;ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;return
  }catch(e){}
 }
 throw Error('Браузер не загрузил ONNX Runtime. Проверьте доступ к jsDelivr или unpkg и откройте файл в Chrome.');
}
async function loadModels(progress,signal){
 progress('Подготовка движка ONNX…');await runtime();
 for(let i=0;i<2;i++){
  if(sessions[i])continue;
  const [file,url,hash]=visionFiles[i],label=i?'Скелет животного':'Поиск коровы';
  progress(label+' · загрузка '+(i+1)+' из 2');
  let data;
  try{
   if(localWeights[i])data=await localWeights[i].arrayBuffer();
   else {
    const options={signal,credentials:'omit',referrerPolicy:'no-referrer'};
    let resp;
    if(location.protocol.startsWith('http'))resp=await fetch('models/'+file,options).catch(()=>null);
    if(!resp?.ok)resp=await fetch(url,options);
    if(!resp.ok)throw Error('HTTP '+resp.status);
    data=await resp.arrayBuffer()
   }
   if(crypto.subtle){
    const actual=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),v=>v.toString(16).padStart(2,'0')).join('');
    if(actual!==hash)throw Error('Версия файла отличается от проверенной')
   }
  }catch(e){if(signal.aborted)throw e;throw Error('Не удалось загрузить '+file+'. Откройте «Загрузка моделей вручную» и выберите файлы по ссылкам. '+e.message)}
  progress(label+' · подготовка модели');
  sessions[i]=await ort.InferenceSession.create(new Uint8Array(data),{executionProviders:['wasm'],graphOptimizationLevel:'all'});
 }
}
function mkCtx(w,h){
 let can=document.createElement('canvas');can.width=w;can.height=h;return can.getContext('2d',{willReadFrequently:true})
}
function frameInput(ctx,isPose){
 let {width:w,height:h}=ctx.canvas,n=w*h,a=ctx.getImageData(0,0,w,h).data,out=new Float32Array(n*3);
 for(let j=0,k=0;j<n;j++,k+=4){
  out[j]=isPose?(a[k]-123.675)/58.395:a[k]/255;
  out[j+n]=isPose?(a[k+1]-116.28)/57.12:a[k+1]/255;
  out[j+2*n]=isPose?(a[k+2]-103.53)/57.375:a[k+2]/255
 }
 return new ort.Tensor('float32',out,[1,3,h,w])
}
async function runNet(session,ctx,pose){
 const t=frameInput(ctx,pose);try{return await session.run({[session.inputNames[0]]:t})}finally{t.dispose?.()}
}
function dispose(result){Object.values(result).forEach(t=>t.dispose?.())}
function detect(outputs){
 let det=Object.values(outputs).find(o=>o.dims.length===3&&o.dims[1]===116),
     mask=Object.values(outputs).find(o=>o.dims.length===4&&o.dims[1]===32);
 if(!det||!mask)throw Error('Неверный формат модели сегментации');
 let [,chs,n]=det.dims,a=det.data,boxes=[];
 for(let i=0;i<n;i++){
  let score=a[23*n+i];if(score<.32)continue;
  let best=true;for(let j=4;j<84;j++)if(a[j*n+i]>score){best=false;break}
  if(!best)continue;
  let cx=a[i],cy=a[i+n],w=a[i+2*n],h=a[i+3*n];
  if(w<60||h<40)continue;
  boxes.push({cx,cy,w,h,x:cx-w/2,y:cy-h/2,i,score})
 }
 boxes.sort((u,v)=>v.score-u.score);
 if(!boxes.length)return {error:'empty'};
 const b=boxes[0];
 for(let q of boxes.slice(1)){
  let area=Math.max(0,Math.min(b.x+b.w,q.x+q.w)-Math.max(b.x,q.x))*Math.max(0,Math.min(b.y+b.h,q.y+q.h)-Math.max(b.y,q.y));
  if(area/(b.w*b.h+q.w*q.h-area)<.38&&q.score>.4&&q.w*q.h>.16*b.w*b.h)return {error:'many',box:b}
 }
 let [,channels,mh,mw]=mask.dims,plane=mh*mw,weights=Array.from({length:channels},(_,k)=>a[(84+k)*n+b.i]),data=mask.data;
 function top(x){
  let xx=bound(Math.floor(x*mw/640),0,mw-1);
  for(let yy=Math.max(0,Math.floor(b.y*mh/480));yy<Math.min(mh-1,(b.y+.52*b.h)*mh/480);yy++){
   let j=yy*mw+xx,s=0,u=0;
   for(let k=0;k<channels;k++,j+=plane){s+=weights[k]*data[j];u+=weights[k]*data[j+mw]}
   if(s>0&&u>0)return (yy+.5)*480/mh
  }
  return NaN
 }
 const back=x=>{let points=[-2,-1,0,1,2].map(d=>top(x+d*640/mw)).filter(Number.isFinite);return points.length>=3?med(points):NaN};
 return {b,back}
}
function decodePose(res,crop){
 let vals=Object.values(res),xx=res.simcc_x||vals[0],yy=res.simcc_y||vals[1];
 if(!xx||!yy||xx.dims.at(-2)!==17||yy.dims.at(-2)!==17)throw Error('Модель позы не вернула 17 точек AP-10K');
 function peak(out,i){let n=out.dims.at(-1),a=out.data,off=i*n,k=0;for(let j=1;j<n;j++)if(a[off+j]>a[off+k])k=j;return [k/n,a[off+k]]}
 return Array.from({length:17},(_,i)=>{let [x,s]=peak(xx,i),[y,t]=peak(yy,i);return [crop.x+x*crop.w,crop.y+y*crop.h,Math.min(s,t)]})
}
async function analyseFrame(source,poseCtx){
 phase='detector';
 const res=await runNet(sessions[0],source,false);
 try{
  const det=detect(res);if(det.error)return det;
  const {b}=det,sz=Math.max(b.w,b.h)*1.24,crop={x:b.cx-sz/2,y:b.cy-sz/2,w:sz,h:sz};
  poseCtx.fillStyle='#000';poseCtx.fillRect(0,0,256,256);
  poseCtx.drawImage(source.canvas,crop.x,crop.y,sz,sz,0,0,256,256);
  phase='pose';
  const v=await runNet(sessions[1],poseCtx,true);
  try{return Gait.orient(decodePose(v,crop),det)}finally{dispose(v)}
 }finally{dispose(res)}
}
