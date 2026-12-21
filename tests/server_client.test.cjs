// SauQadam: клиент сервера (server_client.js) — пробуждение онлайн-сервера и длинный опрос задачи.
// Запуск: node --test tests/*.test.cjs
const test=require('node:test');
const assert=require('node:assert');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const root=path.join(__dirname,'..');
const src=f=>fs.readFileSync(path.join(root,f),'utf8');

// страница в «браузере»: fetch подменён, config.js — как после tools/build_web.cjs --server
function page(href,fetch,cfg={},extra={}){
 const u=new URL(href);
 const ctx={...extra,location:{href,protocol:u.protocol,hostname:u.hostname,port:u.port,search:u.search},fetch,
  setTimeout,clearTimeout,setInterval,clearInterval,AbortSignal,URLSearchParams,FormData,Blob,URL,Error,Promise};
 vm.createContext(ctx);
 vm.runInContext(src('config.js').replace(/remoteServer:'[^']*'/,"remoteServer:'https://sq.run.app'"),ctx);
 Object.assign(ctx.SAUQADAM_CONFIG,cfg);
 vm.runInContext(src('server_client.js'),ctx);
 return ctx.SauServer
}
const json=(body,status=200)=>({ok:status<300,status,json:async()=>body,text:async()=>JSON.stringify(body)});
const later=(ms,v)=>new Promise(ok=>setTimeout(()=>ok(v),ms));
const HEALTH={ok:true,max_mb:30,max_seconds:30};

test('онлайн: страница сразу будит сервер, available() ждёт тот же запрос',async()=>{
 const calls=[];
 const S=page('https://sauqadam.vercel.app/',async(url)=>{calls.push(url);return later(300,json(HEALTH))});
 assert.deepStrictEqual(calls,['https://sq.run.app/api/health']);     // запрос ушёл при загрузке
 const seconds=[];
 const r=await S.available(s=>seconds.push(s));
 assert.equal(r.ok,true);assert.equal(r.remote,true);assert.equal(r.max_mb,30);
 assert.equal(calls.length,1);                                          // второго запроса не было
});

test('онлайн: 503 от Google во время запуска — спросить снова, а не уходить в браузер',async()=>{
 let n=0;
 const S=page('https://sauqadam.vercel.app/',async()=>++n===1?json({},503):json(HEALTH));
 const seconds=[];
 const r=await S.available(s=>seconds.push(s));
 assert.equal(r.ok,true);assert.equal(n,2);
 assert.ok(seconds.length>=1,'пока ждём, страница получает секунды для сообщения');
});

test('онлайн: Space просыпается и отдаёт HTML — подождать и спросить снова',async()=>{
 let n=0;
 const html={ok:true,status:200,headers:{get:()=>'text/html; charset=utf-8'},json:async()=>{throw SyntaxError('HTML')}};
 const S=page('https://sauqadam.vercel.app/',async()=>++n===1?html:json(HEALTH));
 const r=await S.available();
 assert.equal(r.ok,true);assert.equal(n,2);
});

test('онлайн: Space на паузе — сразу браузерный режим, без ожидания',async()=>{
 let n=0;
 const paused={ok:false,status:503,headers:{get:()=>'text/html; charset=utf-8'},text:async()=>'The space is paused, ask a maintainer to restart it'};
 const S=page('https://sauqadam.vercel.app/',async()=>{n++;return paused});
 const t=Date.now(),r=await S.available();
 assert.equal(r.ok,false);assert.equal(r.reason,'онлайн-сервер выключен');
 assert.ok(Date.now()-t<1000);assert.equal(n,1);
});

test('онлайн: нет связи или сервер выключен — сразу ответ для перехода в браузер',async()=>{
 let n=0;
 const S=page('https://sauqadam.vercel.app/',async()=>{n++;throw TypeError('Failed to fetch')});
 const t=Date.now(),r=await S.available();
 assert.equal(r.ok,false);assert.equal(r.reason,'нет связи с сервером');
 assert.ok(Date.now()-t<1000);assert.equal(n,1);
 const off=await page('https://sauqadam.vercel.app/?server=off',async()=>assert.fail('fetch при ?server=off')).available();
 assert.equal(off.ok,false);assert.equal(off.none,true);
});

test('онлайн: сервер не ответил за healthTimeoutMs — переход в браузер',async()=>{
 const S=page('https://sauqadam.vercel.app/',(url,o)=>new Promise((_,fail)=>o.signal.addEventListener('abort',()=>fail(o.signal.reason))),{healthTimeoutMs:300});
 const r=await S.available();
 assert.equal(r.ok,false);assert.match(r.reason,/не ответил/);
});

test('локально: страница не будит сервер при загрузке, ждёт 1,5 с',async()=>{
 const calls=[];
 const S=page('http://127.0.0.1:8080/',async(url)=>{calls.push(url);return json(HEALTH)});
 assert.equal(calls.length,0);
 assert.equal((await S.available()).ok,true);
 assert.deepStrictEqual(calls,['http://127.0.0.1:8765/api/health']);
});

test('анализ: задача опрашивается длинными запросами ?wait=1',async()=>{
 const calls=[];let polls=0;
 const S=page('https://sauqadam.vercel.app/',async(url,o)=>{
  calls.push((o?.method||'GET')+' '+url);
  if(url.endsWith('/api/health'))return json(HEALTH);
  if(o?.method==='POST')return json({id:'j1'});
  return ++polls<3?json({state:'running',stage:'Ставлю точки…',progress:.5,elapsed_s:3}):json({state:'done',result:{score:2}})
 });
 const stages=[];
 const t=Date.now();
 const r=await S.analyse(new Blob(['x']),{progress:s=>stages.push(s)});
 assert.deepStrictEqual(r,{score:2});
 assert.deepStrictEqual(calls.filter(c=>c.includes('/api/jobs')),['POST https://sq.run.app/api/jobs',
  ...Array(3).fill('GET https://sq.run.app/api/jobs/j1?wait=1')]);
 assert.ok(stages.includes('Ставлю точки… · 3 с'));
 assert.ok(Date.now()-t>=1900,'старый сервер без ?wait отвечает сразу — между опросами пауза 1 с');
});

test('анализ: с upload видео уходит через XMLHttpRequest, страница получает настоящую долю отправки и «принято»',async()=>{
 const sent=[];
 class XHR{
  constructor(){this.upload={};this.status=0;this.responseText=''}
  open(m,u){this.m=m;this.u=u}
  abort(){this.onabort?.()}
  send(body){sent.push(this.m+' '+this.u);
   setTimeout(()=>{for(const l of [25,75,100])this.upload.onprogress?.({lengthComputable:true,loaded:l,total:100});
    this.status=200;this.responseText=JSON.stringify({id:'j2'});this.onload()},10)}
 }
 let polls=0;
 const S=page('https://sauqadam.vercel.app/',async(url,o)=>{
  if(url.endsWith('/api/health'))return json(HEALTH);
  assert.notEqual(o?.method,'POST','POST должен идти через XMLHttpRequest');
  return ++polls<2?json({state:'running',stage:'Ищу корову…',progress:.05,elapsed_s:1}):json({state:'done',result:{score:7}})
 },{},{XMLHttpRequest:XHR});
 const up=[],jobs=[];
 const r=await S.analyse(new Blob(['x']),{upload:f=>up.push(f),progress:(s,f,j)=>j&&jobs.push(j.state)});
 assert.deepStrictEqual(r,{score:7});
 assert.deepStrictEqual(sent,['POST https://sq.run.app/api/jobs']);
 assert.deepStrictEqual(up,[.25,.75,1]);
 assert.deepStrictEqual(jobs,['accepted','running']);
});

test('анализ: сервер отказал при отправке через XMLHttpRequest — понятная ошибка, без зависания',async()=>{
 class XHR{constructor(){this.upload={}}open(){}abort(){}send(){setTimeout(()=>{this.status=413;this.responseText=JSON.stringify({detail:'файл больше 30 МБ'});this.onload()},5)}}
 const S=page('https://sauqadam.vercel.app/',async()=>json(HEALTH),{},{XMLHttpRequest:XHR});
 await assert.rejects(S.analyse(new Blob(['x']),{upload:()=>{}}),e=>e.code==='rejected'&&/30 МБ/.test(e.message));
});
