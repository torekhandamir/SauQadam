// SauQadam: статическая страница для Vercel в .local/sauqadam.
// node tools/build_web.cjs --server https://адрес-сервера   (или --server off — только браузерный режим)
// Затем: vercel deploy .local/sauqadam --prod --yes
// Веса моделей браузерного режима в сборку не входят: vision.js берёт их с Hugging Face
// и проверяет sha256, ONNX Runtime — с jsDelivr или unpkg.
const fs=require('node:fs');
const path=require('node:path');
const root=path.join(__dirname,'..');
const out=path.join(root,'.local','sauqadam');   // имя папки = имя проекта Vercel
const arg=k=>{const i=process.argv.indexOf(k);return i>0?process.argv[i+1]:undefined};
const server=(arg('--server')||process.env.SAUQADAM_SERVER||'').replace(/\/$/,'');
if(server!=='off'&&!/^https:\/\/[a-z0-9.-]+$/i.test(server)){
 console.error('Укажите адрес сервера: node tools/build_web.cjs --server https://... или --server off');
 process.exit(1);
}
const files=['index.html','demo.html','styles.css','site.css','app.js','examples/healthy-n2.mp4','examples/lame-l3.mp4','examples/healthy-n2.jpg','examples/lame-l3.jpg','data.js','classifier.js','demo.js','vision.js','background.js',
 'gait.js','stride.js','weights.js','diagnostics.js','video.js','server_client.js','config.js','LICENSE'];
// очистить сборку, но оставить привязку к проекту Vercel (.vercel)
fs.mkdirSync(out,{recursive:true});
for(const f of fs.readdirSync(out))if(f!=='.vercel')fs.rmSync(path.join(out,f),{recursive:true,force:true});
for(const f of files){fs.mkdirSync(path.dirname(path.join(out,f)),{recursive:true});fs.copyFileSync(path.join(root,f),path.join(out,f))}
const cfg=path.join(out,'config.js');
const src=fs.readFileSync(cfg,'utf8');
if(!/remoteServer:'[^']*'/.test(src))throw Error('config.js: не найдено remoteServer');
fs.writeFileSync(cfg,src.replace(/remoteServer:'[^']*'/,'remoteServer:'+JSON.stringify(server==='off'?'':server)));
// connect-src не ограничиваем: адрес сервера можно сменить параметром ?server=
fs.writeFileSync(path.join(out,'vercel.json'),JSON.stringify({
 cleanUrls:true,
 headers:[{source:'/(.*)',headers:[
  {key:'Cache-Control',value:'public, max-age=0, must-revalidate'},
  {key:'X-Content-Type-Options',value:'nosniff'},
  {key:'Referrer-Policy',value:'no-referrer'}]}]
},null,1));
console.log('Собрано',files.length,'файлов в',out,'· сервер',server);
