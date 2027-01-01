// All series here are stop endpoints or differences. There is no telemetry import.
(()=>{
const $=s=>document.getElementById(s), NS='http://www.w3.org/2000/svg';
const data=JSON.parse($('traces').textContent);
const svg=$('trace'), XA=72, XB=946, YA=26, YB=286, width=(XB-XA)/122;
function node(tag,attrs,txt){
  const n=document.createElementNS(NS,tag);
  for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
  if(txt!==undefined) n.textContent=txt;
  svg.appendChild(n);
  return n;
}
function line(x,y,u,v,color,extra={}){
  return node('line',{x1:x,y1:y,x2:u,y2:v,stroke:color,...extra});
}
const X=j=>XA+(j-1)*width;
const signed=x=>(x>0?'+':'')+x.toFixed(2);
let cursor=1;
function draw(){
  svg.replaceChildren();
  const phase=$('phase').value, k=$('metric').value;
  const label=$('compare').value.split('-');
  const d=data[$('block').value][phase][k];
  function val(a){
    if(a==='O')return d.P0.map((x,i)=>(x+d.P1[i])/2);
    if(a==='T')return d.P2a.map((x,i)=>(x+d.P2b[i])/2);
    return d[a];
  }
  const a=val(label[0]),b=val(label[1]),v=a.map((x,i)=>(x-b[i])*1000);
  const cumul=v.map((s=>x=>s+=x)(0));
  const seq=$('kind').value==='sum'?cumul:v;
  const max=Math.max(.0001,...seq.map(Math.abs))*1.05;
  const y=t=>(YA+YB)/2-.5*t/max*(YB-YA);
  node('rect',{x:X(42)-width/2,y:YA,width:41*width,height:YB-YA,fill:'#f1f5f7'});
  for(const f of [1,.5,0,-.5,-1]){
    line(XA,y(f*max),XB,y(f*max),f===0?'#4d6274':'#dce6e7');
    node('text',{x:XA-10,y:y(f*max)+5,'text-anchor':'end'},(f*max).toFixed(max>10?0:2));
  }
  for(const j of [1,21,41,62,82,103,123]){
    node('text',{x:X(j),y:YB+22,'text-anchor':'middle'},j);
  }
  node('text',{x:XA,y:15},'差（ms）');
  node('text',{x:XB,y:15,'text-anchor':'end'},'＋ 先の条件ほど長い');
  node('text',{x:XB,y:YB+45,'text-anchor':'end'},'確定番号');
  node('polyline',{points:seq.map((s,i)=>X(i+1)+','+y(s)).join(' '),fill:'none','stroke-width':2,stroke:'#155a79'});
  for(let j=1;j<=123;j++)node('circle',{cx:X(j),cy:y(seq[j-1]),r:2.6,fill:seq[j-1]>0?'#b94a27':'#08766b'});
  const pointer=line(0,YA,0,YB,'#102a38',{'stroke-dasharray':'4,3'});
  function at(j){
    cursor=Math.max(1,Math.min(123, j));
    const i=cursor-1;
    pointer.setAttribute('x1',X(cursor));pointer.setAttribute('x2',X(cursor));
    $('tip').textContent='第 '+cursor+' 確定　'+label[0]+' '+(1000*a[i]).toFixed(2)+'　'+label[1]+' '+(1000*b[i]).toFixed(2)+'　差 '+signed(v[i])+'　累積差 '+signed(cumul[i])+' ms';
    $('j').value=cursor;
  }
  svg.onpointermove=e=>{
    const m=svg.getScreenCTM();
    if(m)at(Math.round(((e.clientX-m.e)/m.a-XA)/width)+1);
  };
  $('j').oninput=e=>at(+e.target.value);
  at(cursor);
}
for(const k of ['block','compare','phase','metric','kind'])$(k).addEventListener('change',draw);
draw();
})();
