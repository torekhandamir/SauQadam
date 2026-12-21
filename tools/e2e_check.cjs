// SauQadam: проверка всего пути через страницу (Playwright + Edge/Chromium).
// node tools/e2e_check.cjs АДРЕС_СТРАНИЦЫ видео1.mp4 [видео2.mp4 ...] [--shot папка]
// Пример онлайн: node tools/e2e_check.cjs https://sauqadam.vercel.app "data/.../N (2).mp4"
// Для каждого ролика печатает JSON: вывод страницы, режим (сервер или браузер), этапы прогресса и время.
const {chromium}=require('playwright');
const args=process.argv.slice(2),i=args.indexOf('--shot'),shot=i>=0?args.splice(i,2)[1]:null;
const [url,...videos]=args;
(async()=>{
 const b=await chromium.launch({channel:process.env.PW_CHANNEL||'msedge'});
 for(const v of videos){
  const p=await b.newPage({viewport:{width:1280,height:1100}}),errs=[],stages=new Set();
  p.on('pageerror',e=>errs.push(e.message));
  await p.goto(url,{waitUntil:'load'});
  await p.exposeFunction('sqStage',s=>stages.add(s.replace(/ · \d+ с$/,'').replace(/… \d+ с$/,'…').replace(/Кадр \d+ из \d+.*/,'').trim()));
  await p.evaluate(()=>new MutationObserver(()=>sqStage(document.getElementById('vStatus').textContent))
   .observe(document.getElementById('vStatus'),{childList:true,characterData:true,subtree:true}));
  await p.setInputFiles('#videoInput',v);
  const t0=Date.now();
  await p.waitForFunction(()=>document.getElementById('stopClip').hidden&&!['Подготовка','Сервер просыпается','Анализ на сервере','Отслеживание позы'].includes(document.getElementById('vConclusion').textContent),null,{timeout:900000});
  const out=await p.evaluate(()=>({conclusion:$('vConclusion').textContent,status:$('vStatus').textContent,
   notice:$('vNotice').hidden?'':$('vNotice').textContent,mode:$('scoreCard').hidden?'браузер':'сервер',
   card:$('scoreCard').hidden?'':$('scoreCard').querySelector('.sq-title')?.textContent}));
  out.video=v.split(/[\\/]/).pop();out.wall_s=+((Date.now()-t0)/1000).toFixed(1);out.stages=[...stages];out.errors=errs;
  console.log(JSON.stringify(out));
  if(shot)await p.screenshot({path:`${shot}/${out.video.replace(/[^\w.-]+/g,'_')}.png`,fullPage:true});
  await p.close();
 }
 await b.close();
})().catch(e=>{console.error(e);process.exit(1)});
