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
    // разрешены: шрифты страницы (Google Fonts) и проверка локального сервера анализа 127.0.0.1:8765 (он не запущен)
    if(!/^fonts\.(googleapis|gstatic)\.com$/.test(url.hostname)&&url.origin!=='http://127.0.0.1:8765')external.push(url.hostname);return route.abort();
  });
  await page.goto(origin);
  const fits=()=>page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth);
  for(const width of [1440,820,390,375,320]){
    await page.setViewportSize({width,height:920});
    assert.ok(await fits(),'page overflow '+width);
    await page.screenshot({path:'.local/ui-'+width+'.png',fullPage:true});
  }
  // локальный сервер анализа не запущен: страница сообщает об этом и переходит в браузерный режим
  await page.waitForFunction(()=>$('srvState').dataset.s==='off');
  await page.goto(origin+'/demo.html');
  for(const width of [1440,820,390,320]){
    await page.setViewportSize({width,height:920});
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
  }
  await page.goto(origin);await page.setViewportSize({width:1440,height:920});
  await page.setInputFiles('#videoInput',{name:'bad.mp4',mimeType:'video/mp4',buffer:Buffer.from('bad')});
  await page.waitForFunction(()=>!$('fail').hidden);
  assert.match(await page.textContent('#failTitle'),/Не удалось прочитать видео/);
  // Locally captured, versioned poses are optional. Recheck the rendered verdict
  // and rejection messages against the real file-picker runs when available.
  for(const file of fs.readdirSync('.local').filter(p=>/^pose-.*\.json$/.test(p))){
    const cache=JSON.parse(fs.readFileSync('.local/'+file));
    if(cache.extractor!=='yolov8n-seg+rtmpose-m-ap10k-256/15hz-v1')continue;
    const expected=JSON.parse(fs.readFileSync('.local/'+file.replace('pose-','ui-')));
    if(expected.reason==='model'||expected.model_version!==await page.evaluate(()=>strideWeights.version))continue;
    const current=await page.evaluate(rows=>{
      clearResult();
      samples=rows;
      summarize();
      const result={...lastPrediction,headline:$('vConclusion').textContent,detail:$('vWarnings').textContent};
      clearResult();
      return result;
    },cache.samples);
    for(const key of ['score','features','decision','classifier_called','reason','headline','cycles'])
      assert.deepEqual(current[key],expected[key],file+' '+key);
    if(current.reason==='range')assert.match(current.detail,/Допустимые границы модели/);
    assert.ok(await page.evaluate(()=>!lastPrediction&&$('journal').disabled&&$('observations').hidden));
  }
  if(process.argv[2]){
    await page.setInputFiles('#videoInput',process.argv[2]);
    await page.waitForFunction(()=>!$('browser').hidden,null,{timeout:30000});
    await page.waitForFunction(()=>/в браузере/.test($('vNotice').textContent),null,{timeout:30000});
    await page.check('#debug');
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
        const log=await page.evaluate(()=>lastPrediction);
        assert.equal(log.classifier_called,log.decision!=='abstain');
        assert.match(await page.textContent('#vConclusion'),/Модель|Нельзя оценить|Ошибка загрузки/);
        assert.match(await page.textContent('#vBadge'),/из/);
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
  console.log('Passed: 1440, 820, 390, 375, 320 px; page, CSV, decode errors, no external requests except fonts.');
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>server.close());
