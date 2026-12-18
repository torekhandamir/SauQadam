const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const server=require('../tools/serve.cjs')();
async function main(){
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const origin='http://127.0.0.1:'+server.address().port;
 const browser=await chromium.launch({channel:process.env.BROWSER||'msedge'});
 try{
  fs.mkdirSync('.local',{recursive:true});
  const page=await browser.newPage(),errors=[],external=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/*',route=>{
    const url=new URL(route.request().url());
    if(url.origin===origin)return route.continue();
    external.push(url.hostname);return route.abort();
  });
  await page.goto(origin);
  for(const width of [1440,820,390,320]){
    await page.setViewportSize({width,height:920});
    const fits=()=>page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth);
    assert.ok(await fits(),'video overflow '+width);
    await page.screenshot({path:'.local/ui-'+width+'.png',fullPage:true});
    await page.check('#debug');
    await page.selectOption('#camera','static');
    await page.selectOption('#camera','follow');
    await page.click('#tabDemo');
    await page.setInputFiles('#file','classifier/example.csv');
    await page.waitForFunction(()=>$('animal').textContent==='Свой проход');
    await page.click('#go');
    assert.equal(await page.textContent('#score'),'0,693');
    assert.ok(await fits(),'demo overflow '+width);
    await page.click('[data-v="140"]');await page.click('#go');await page.click('#reveal');
    assert.match(await page.textContent('#result'),/Пропуск/);
    await page.click('#batch');
    assert.match(await page.textContent('#metrics'),/48 из 54/);
    assert.ok(await fits(),'batch overflow '+width);
    await page.click('#tabVideo');
    await page.uncheck('#debug');
  }
  await page.check('#debug');
  await page.setInputFiles('#videoInput',{name:'bad.mp4',mimeType:'video/mp4',buffer:Buffer.from('bad')});
  await page.waitForFunction(()=>$('vStatus').textContent.includes('Чтение видео'));
  if(process.argv[2]){
    await page.setInputFiles('#videoInput',process.argv[2]);
    await page.waitForFunction(()=>phase==='done'&&!analysis,null,{timeout:240000});
    const stats=await page.evaluate(()=>({frames:samples.length,detected:samples.filter(s=>s.box).length,info:$('debugSummary').textContent}));
    console.log(stats);
    assert.ok(stats.frames>0);
    await page.click('#vMode');
    if(stats.detected>0){
      await page.evaluate(()=>vid.pause());
      await page.screenshot({path:'.local/result.png',fullPage:true});
      if(await page.isVisible('#vSegment')){
        await page.click('#vSegment');
        await page.selectOption('#camera','static');
        await page.selectOption('#camera','follow');
        assert.equal(await page.textContent('#vConclusion'),'Походка видна');
        assert.equal(await page.textContent('#vBadge'),'Нельзя оценить');
        const download=page.waitForEvent('download');
        await page.click('#segments');
        assert.equal((await download).suggestedFilename(),'SauQadam_segments.csv');
      }
    }
    const download=page.waitForEvent('download');
    await page.click('#frames');
    assert.equal((await download).suggestedFilename(),'SauQadam_frames.csv');
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  }
  await page.goto(origin+'/demo.html');await page.click('#go');
  assert.equal(await page.textContent('#score'),'0,693');
  await page.evaluate(()=>{infer=()=>{throw Error('test')}});
  await page.click('#go');
  assert.equal(await page.textContent('#conclusion'),'Нельзя оценить');
  assert.match(await page.textContent('#note'),/Ошибка классификатора/);
  assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
  console.log('Passed: 1440, 820, 390, 320 px; demo, CSV, decode errors, no external requests.');
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>server.close());
