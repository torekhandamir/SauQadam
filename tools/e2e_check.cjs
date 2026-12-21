// SauQadam: проверка всего пути через страницу (Playwright + Edge/Chromium).
// node tools/e2e_check.cjs АДРЕС_СТРАНИЦЫ видео1.mp4 [видео2.mp4 ...] [--example healthy-n2] [--shot папка]
// Пример онлайн: node tools/e2e_check.cjs https://sauqadam.vercel.app --example healthy-n2 --example lame-l3
// Для каждого ролика или примера печатает JSON: режим (сервер или браузер), балл, уровень, этапы прогресса,
// как их видел человек (с долей и временем), и время от выбора до ответа.
const {chromium}=require('playwright');
const args=process.argv.slice(2);
const take=k=>{const out=[];for(let i;(i=args.indexOf(k))>=0;)out.push(args.splice(i,2)[1]);return out};
const shot=take('--shot')[0],examples=take('--example');
const [url,...videos]=args;
(async()=>{
 const b=await chromium.launch({channel:process.env.PW_CHANNEL||'msedge'});
 for(const [kind,v] of [...videos.map(v=>['file',v]),...examples.map(e=>['example',e])]){
  const p=await b.newPage({viewport:{width:1280,height:1100}}),errs=[],seen=[];
  p.on('pageerror',e=>errs.push(e.message));
  await p.goto(url,{waitUntil:'load'});
  await p.exposeFunction('sqSeen',s=>{if(seen.at(-1)!==s)seen.push(s)});
  // этапы: подпись под полосой + доля (или «без процентов») + заметка; и строка статуса браузерного режима
  await p.evaluate(()=>{let last='';const t0=performance.now(),get=()=>{const bar=$('bar');
   const k=$('barText').textContent+' · '+(bar.classList.contains('indet')?'без процентов':(bar.getAttribute('aria-valuenow')||0)+'%')+
    ($('runNote').textContent?' · '+$('runNote').textContent:'');
   if(k!==last&&$('barText').textContent){last=k;sqSeen(((performance.now()-t0)/1000).toFixed(1)+' с: '+k)}};
   new MutationObserver(get).observe($('run'),{childList:true,characterData:true,subtree:true,attributes:true});
   new MutationObserver(()=>sqSeen('браузер: '+$('vStatus').textContent.replace(/Кадр \d+ из \d+.*/,'Кадр …')))
    .observe($('vStatus'),{childList:true,characterData:true,subtree:true})});
  const t0=Date.now();
  if(kind==='file')await p.setInputFiles('#videoInput',v);else await p.click(`[data-example="${v}"]`);
  await p.waitForFunction(()=>!$('result').hidden||!$('fail').hidden||(!$('browser').hidden&&$('stopClip').hidden&&!/Подготовка|Отслеживание/.test($('vConclusion').textContent)),null,{timeout:900000});
  const out=await p.evaluate(()=>({mode:!$('result').hidden?'сервер':!$('browser').hidden?'браузер':'ошибка',
   verdict:!$('result').hidden?$('vText').textContent:!$('browser').hidden?$('vConclusion').textContent:$('failTitle').textContent,
   score:$('resScore').textContent||null,confidence:$('resConf').textContent||null,quality:$('resQual').textContent||null,
   features:[...document.querySelectorAll('#feats .f-name')].map(e=>e.textContent),
   steps:[...document.querySelectorAll('#steps li')].map(l=>l.firstChild.textContent+(l.lastChild.textContent?' '+l.lastChild.textContent:'')),
   timing:$('resTiming').textContent,notice:$('vNotice').hidden?'':$('vNotice').textContent}));
  out.video=kind==='file'?v.split(/[\\/]/).pop():'пример '+v;out.wall_s=+((Date.now()-t0)/1000).toFixed(1);out.seen=seen;out.errors=errs;
  console.log(JSON.stringify(out,null,1));
  if(shot)await p.screenshot({path:`${shot}/${out.video.replace(/[^\w.-]+/g,'_')}.png`,fullPage:true});
  await p.close();
 }
 await b.close();
})().catch(e=>{console.error(e);process.exit(1)});
