// Loopback only. Do not expose recordings, research files or Git metadata.
const fs=require('node:fs');
const path=require('node:path');
const http=require('node:http');
const entries=new Set(['index.html','demo.html','styles.css','site.css','app.js','examples/healthy-n2.mp4','examples/lame-l3.mp4','examples/healthy-n2.jpg','examples/lame-l3.jpg','data.js','classifier.js','demo.js',
  'vision.js','background.js','gait.js','stride.js','weights.js','diagnostics.js','video.js','server_client.js','config.js','models/ort.min.js',
  'models/ort-wasm-simd-threaded.wasm','models/ort-wasm-simd-threaded.mjs',
  'models/yolov8n-seg.onnx','models/rtmpose-m_ap10k_256.onnx']);
const mime={html:'text/html',css:'text/css',js:'text/javascript',mjs:'text/javascript',wasm:'application/wasm',mp4:'video/mp4',jpg:'image/jpeg'};
function server(){
  return http.createServer((req,res)=>{
    const name=req.url.split('?')[0].slice(1)||'index.html';
    if(name==='favicon.ico')return res.writeHead(204).end();
    const file=path.join(__dirname,'..',name);
    if(!entries.has(name)||!fs.existsSync(file))return res.writeHead(404).end();
    res.writeHead(200,{'Content-Type':mime[name.split('.').at(-1)]||'application/octet-stream',
      'Content-Length':fs.statSync(file).size,'Cache-Control':'no-cache'});
    fs.createReadStream(file).on('error',()=>res.destroy()).pipe(res);
  });
}
module.exports=server;
if(require.main===module)server().listen(8080,'127.0.0.1',()=>console.log('SauQadam  http://127.0.0.1:8080'));
