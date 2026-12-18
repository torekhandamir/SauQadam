// Sparse block flow with consensus translation. Keep only two downsampled frames.
const Background = (() => {
  const scale=4, w=160, h=120;
  function capture(source, box, layout) {
    if(!box)return null;
    const ctx=mkCtx(w,h);
    ctx.drawImage(source.canvas,0,0,w,h);
    const rgba=ctx.getImageData(0,0,w,h).data;
    const grey=new Uint8Array(w*h);
    for(let i=0;i<grey.length;i++)grey[i]=(rgba[4*i]+2*rgba[4*i+1]+rgba[4*i+2])/4;
    function outside(x,y) {
      x*=scale;y*=scale;
      return x>layout.x+12 && y>layout.y+12 && x<layout.x+layout.w-12 && y<layout.y+layout.h-12 &&
        (Math.abs(x-box.cx)>box.w/2+16 || Math.abs(y-box.cy)>box.h/2+16);
    }
    return {grey,outside};
  }

  function match(a,b) {
    if(!a||!b)return null;
    const matches=[];
    for(let y=9;y<h-9;y+=10)for(let x=9;x<w-9;x+=10) {
      if(!a.outside(x,y))continue;
      const i=y*w+x;
      let energy=0;
      for(let r=-2;r<=2;r++)for(let c=-2;c<=2;c++)energy+=Math.abs(a.grey[i+r*w+c]-a.grey[i]);
      if(energy<225)continue;
      let best=Infinity,second=Infinity,flow;
      for(let dy=-6;dy<=6;dy++)for(let dx=-6;dx<=6;dx++) {
        if(!b.outside(x+dx,y+dy))continue;
        let error=0;
        for(let r=-2;r<=2&&error<second;r++)for(let c=-2;c<=2;c++){
          const j=i+r*w+c;
          error+=Math.abs(a.grey[j]-b.grey[j+dy*w+dx]);
        }
        if(error<best){second=best;best=error;flow={x,y,dx,dy}}
        else if(error<second)second=error;
      }
      if(best<325 && best<.84*second && Math.abs(flow.dx)<6 && Math.abs(flow.dy)<6)matches.push(flow);
    }
    let inliers=[];
    for(const p of matches) {
      const group=matches.filter(q=>Math.hypot(p.dx-q.dx,p.dy-q.dy)<=1);
      if(group.length>inliers.length)inliers=group;
    }
    const count=matches.length,ratio=count?inliers.length/count:0;
    const cells=new Set(inliers.map(p=>Math.floor(p.x/40)+4*Math.floor(p.y/40))).size;
    if(!inliers.length)return {count,ratio,cells,ok:false};
    const avg=values=>values.reduce((a,b)=>a+b,0)/values.length;
    const dx=avg(inliers.map(p=>p.dx))*scale,dy=avg(inliers.map(p=>p.dy))*scale;
    const error=avg(inliers.map(p=>Math.hypot(p.dx*scale-dx,p.dy*scale-dy)));
    const spread=axis=>Math.max(...inliers.map(p=>p[axis]))-Math.min(...inliers.map(p=>p[axis]));
    const ok=inliers.length>=10 && cells>=4 && spread('x')>=50 && spread('y')>=35 && ratio>=.72 && error<2;
    return {count,ratio,cells,dx,dy,error,ok};
  }
  return {capture,match};
})();
if(typeof module!=='undefined')module.exports=Background;
