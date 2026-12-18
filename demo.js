const $=id=>document.getElementById(id),ctx=$('view').getContext('2d');
let current,index=0,playing=true,last=0,answer=null,geo=[];
const fmt=x=>x.toFixed(3).replace('.',',');
function select(c){
 current=c;index=0;last=0;answer=null;
 document.querySelectorAll('[data-v]').forEach(b=>b.classList.toggle('sel',b.dataset.v===c.v));
 $('animal').textContent=c.id?'Корова №'+c.id+'   /   '+c.v:'Свой проход';
 $('source').textContent=c.extra?'17 точек · 30 кадров/с':'9 точек · схема';
 $('note').textContent='';$('score').textContent='—';$('dot').hidden=true;$('result').hidden=true;$('reveal').disabled=true;$('reveal').hidden=!c.grade;
 $('conclusion').textContent='Ожидает анализа';$('conclusion').style.color='';$('seek').max=c.rows.length-1;
 const h=med(c.rows.flatMap(r=>[r[1],r[3],r[5],r[7]]))-med(c.rows.map(r=>r[17])),base=med(c.rows.map(r=>r[17]));
 geo=c.rows.map((r,i)=>{let vals=r.concat(c.extra?c.extra[i]:[]),a=[];for(let j=0;j<vals.length;j+=2)a.push([318+(vals[j]-r[16])*233/h,62+(vals[j+1]-base)*233/h]);return a});
 geo=geo.map((a,i)=>a.map((pt,j)=>[0,1].map(k=>med([-2,-1,0,1,2].map(t=>geo[bound(i+t,0,geo.length-1)][j][k])))));
 paint()
}
function paint(){
 const g=geo[index];ctx.setTransform(2,0,0,2,0,0);ctx.clearRect(0,0,680,355);
 function path(pts,color,w=1){ctx.strokeStyle=color;ctx.lineWidth=w;ctx.beginPath();pts.forEach(([x,y],j)=>j?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke()}
 for(let j=0;j<680;j+=38)path([[j,15],[j,329]],'#1b3534');
 for(let j=25;j<335;j+=38)path([[0,j],[680,j]],'#1b3534');
 path([[0,307],[680,307]],'#57726e',1.3);
 ctx.lineCap=ctx.lineJoin='round';
 const mint='#62efc6',blue='#82acff',gold='#fcd677';
 function line(ids,color){path(ids.map(j=>g[j]),color,4);for(const j of ids){ctx.beginPath();ctx.arc(...g[j],5.7,0,7);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#102828';ctx.lineWidth=2;ctx.stroke()}}
 for(let j of [3,1,2,0]){let color=j%2?blue:mint;let tr=geo.slice(Math.max(0,index-12),index+1).map(a=>a[j]);path(tr,color+'77',2.7);line(current.extra?[j<2?6:7,10+j*2,9+j*2,j]:[j<2?6:7,j],color)}
 line([7,8,6,5,4],gold);
 ctx.font='16px Arial';ctx.fillStyle='#c4d9d4';ctx.fillText('Спина',g[8][0]-24,g[8][1]-18);ctx.fillText('Нос',g[4][0]+13,g[4][1]+4);
 $('seek').value=index;$('frame').textContent=(index+1)+' / '+geo.length;
}
function tick(t){if(playing&&geo.length){if(!last)last=t;const ms=1000/(30*Number($('rate').value)),q=Math.floor((t-last)/ms);if(q>0){last+=q*ms;index=(index+q)%geo.length;paint()}}requestAnimationFrame(tick)}
function pause(v){playing=v;last=0;$('play').textContent=v?'Пауза':'Пуск'}
$('play').onclick=()=>pause(!playing);$('seek').oninput=e=>{pause(false);index=Number(e.target.value);paint()};
document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>{select(cases.find(c=>c.v===b.dataset.v));pause(true)});
$('upload').onclick=()=>$('file').click();
$('file').onchange=async e=>{let f=e.target.files[0];if(!f)return;try{if(f.size>2000000)throw Error('Размер CSV ограничен 2 МБ.');let rows=parseCSV(await f.text());infer(rows);select({rows});pause(true)}catch(err){$('note').textContent='Файл не загружен. '+err.message+' На экране остался предыдущий проход.'}e.target.value=''};
$('go').onclick=()=>{
  $('result').hidden=true;
  try{
    answer=infer(current.rows);
    $('dot').hidden=false;
    $('dot').style.left=answer.score*100+'%';
    $('conclusion').textContent=answer.flag?'Обнаружены признаки нарушения походки':'Явных признаков не обнаружено';
    $('conclusion').style.color=answer.flag?'#ad510b':'#087158';
    $('score').textContent=fmt(answer.score);
    $('reveal').disabled=false;
  }catch(err){
    answer=null;
    $('dot').hidden=true;
    $('reveal').disabled=true;
    $('score').textContent='—';
    $('conclusion').textContent='Нельзя оценить';
    $('note').textContent='Ошибка классификатора. '+err.message;
  }
};
$('reveal').onclick=()=>{let ok=answer.flag===(current.grade>=2);$('result').hidden=false;$('result').style.background=ok?'#e6f6ec':'#ffedd8';$('result').textContent='Разметка '+current.grade+' из 4. '+(ok?'Модель и разметка совпали.':answer.flag?'Ложная тревога.':'Пропуск. Модель не отметила отклонение.')};
$('batch').onclick=()=>{let res=assess(),good=res.filter(r=>r.ok).length,fp=res.filter(r=>!r.ok&&r.flag).length,fn=res.length-good-fp;
 $('metrics').textContent='Верно '+good+' из '+res.length+' ('+(100*good/res.length).toFixed(1).replace('.',',')+'%). Ложных тревог — '+fp+'. Пропусков — '+fn+'.';
 $('report').innerHTML='<table><thead><tr><th>Проход</th><th>Корова</th><th>Балл</th><th>Разметка</th><th>Итог</th></tr></thead><tbody>'+res.map(r=>'<tr class="'+(r.ok?'':'err')+'"><td>'+r.v+'</td><td>'+r.id+'</td><td>'+fmt(r.score)+'</td><td>'+r.grade+'</td><td>'+(r.ok?r.flag?'Осмотр':'Без сигнала':r.flag?'Ложная тревога':'Пропуск')+'</td></tr>').join('')+'</tbody></table>';
 $('details').open=true;$('details').scrollIntoView({behavior:'smooth',block:'start'})};
select(cases.find(c=>c.v==='016'));requestAnimationFrame(tick);
