// Store verified downloads locally. Never overwrite unrecognized files.
const fs=require('node:fs');
const path=require('node:path');
const crypto=require('node:crypto');
const {execFileSync}=require('node:child_process');
const cdn='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const manifest=[
  ['yolov8n-seg.onnx','https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/', '9373c971598d799b54e6911e5a665b99653eb0be611471c28ae9dc3676a6a995'],
  ['rtmpose-m_ap10k_256.onnx','https://huggingface.co/hr16/UnJIT-DWPose/resolve/main/', '1cfd1c86e0d9e5d5f95178bcd95ee9a4e8386a624cd3c57519f27ff58cac7f28'],
  ['ort.min.js',cdn,'be6e560b64c03c99252eedc0e1989e9e51e44d9f191e7655c9bf011bf9f576c8'],
  ['ort-wasm-simd-threaded.mjs',cdn,'745eb7c0ce6f18a6aa521971b2877babc7ffb27eecb58ab3bc6e5ef4692672e8'],
  ['ort-wasm-simd-threaded.wasm',cdn,'207d02be4591c156b0a98f024f3d58005b5b04c92274d759fb390338c63559ea'],
  // 1D-CNN модели Zenodo для сервера (шаг 2, ml/export.py): в git не хранится, выложена в релиз GitHub
  ['zenodo_cnn30_aug.onnx','https://github.com/torekhandamir/SauQadam/releases/download/model-v1/','79b73bd93620ef5125f8262cdd962f1f224295a497ada7b087f9c622c78813c0']
];
const dir=path.join(__dirname,'..','models');
fs.mkdirSync(dir,{recursive:true});
for(const [name,base,expected] of manifest){
  const file=path.join(dir,name);
  const temp=fs.existsSync(file)?file:file+'.part';
  if(temp!==file)execFileSync('curl',['-fSL','--retry','2',base+name,'-o',temp],{stdio:'inherit'});
  const actual=crypto.createHash('sha256').update(fs.readFileSync(temp)).digest('hex');
  if(actual!==expected)throw Error('Unexpected checksum: '+temp);
  if(temp!==file)fs.renameSync(temp,file);
  console.log('Verified',name);
}
