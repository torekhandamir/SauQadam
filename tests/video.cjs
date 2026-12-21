// Runs the real file picker against the same loopback server as start.bat.
const {chromium}=require('playwright');
const assert=require('node:assert/strict'), fs=require('node:fs');
const server=require('../tools/serve.cjs')();
async function main(){
  const [id,...files]=process.argv.slice(2);
  assert.ok(/^[a-z0-9-]+$/.test(id)&&files.length);
  fs.mkdirSync('.local',{recursive:true});
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const origin='http://127.0.0.1:'+server.address().port;
  const browser=await chromium.launch({channel:process.env.BROWSER||'msedge'});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:980}});
    const errors=[];
    page.on('pageerror',err=>{errors.push(err.message);console.error(err.message)});
    await page.route('**/*',route=>{
      const u=new URL(route.request().url());
      if(u.origin!==origin)return route.abort();   // шрифты тоже: страница работает и без них
      if(process.env.NO_WEIGHTS&&u.pathname==='/weights.js')return route.fulfill({status:404,body:''});
      return route.continue();
    });
    await page.goto(origin);
    await page.evaluate(()=>{infer=()=>{throw Error('Legacy classifier invoked')}});
    for(const [i,file] of files.entries()){
      const started=Date.now(),key=id+'-'+(i+1);
      // локальный сервер анализа не запущен — страница уходит в браузерный режим (video.js)
      await page.setInputFiles('#videoInput',process.env.RENAME?{
        name:'renamed.mp4',mimeType:'video/mp4',buffer:fs.readFileSync(file)}:file);
      await page.waitForFunction(()=>analysis,null,{timeout:30000});
      assert.ok(await page.evaluate(()=>lastPrediction===null&&$('observations').hidden));
      await page.waitForFunction(()=>!analysis&&lastPrediction!==null,null,{timeout:900000});
      const record=await page.evaluate(()=>{
        vid.pause();
        return {...lastPrediction,frames:samples.length,
          usable:samples.filter(s=>s.usable).length,headline:$('vConclusion').textContent,
          observations:$('observations').textContent,detail:$('vWarnings').textContent};
      });
      record.elapsed_s=(Date.now()-started)/1000;
      fs.writeFileSync('.local/pose-'+key+'.json',JSON.stringify(await page.evaluate(()=>
        ({extractor:'yolov8n-seg+rtmpose-m-ap10k-256/15hz-v1',samples}))));
      fs.writeFileSync('.local/ui-'+key+'.json',JSON.stringify(record,null,2));
      console.log(key,record.headline,record.reason,record.score,record.frames,record.elapsed_s);
      assert.ok(record.frames>0,record.detail);
      if(process.env.NO_WEIGHTS){
        assert.equal(record.reason,'model');
        assert.equal(record.classifier_called,false);
        assert.equal(record.score,null);
      }
      if(record.classifier_called)assert.ok(record.features&&Number.isFinite(record.score));
      if(record.start_s!=null){
        await page.click('#vSegment');
        await page.waitForFunction(()=>!vid.paused&&vid.currentTime>=chosen.from&&vid.currentTime<chosen.to);
        await page.evaluate(()=>vid.pause());
      }
      await page.screenshot({path:'.local/ui-'+key+'.png',fullPage:true});
      await page.check('#debug');
      const download=page.waitForEvent('download');
      await page.click('#journal');
      const actual=JSON.parse(fs.readFileSync(await (await download).path(),'utf8'));
      assert.deepEqual(actual.features,record.features);
      assert.equal(actual.score,record.score);
      for(const width of [390,320,1440]){
        await page.setViewportSize({width,height:980});
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'overflow '+width);
      }
      await page.uncheck('#debug');
    }
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>server.close());
