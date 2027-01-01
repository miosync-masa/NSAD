const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
const clocks={N:"操作数",H:"ℋ",D:"𝒟",bytes:"論理バイト",CPU:"確定内 CPU",process:"全処理 CPU"};
const colors={early:"#2461a7",even:"#5c7590",late:"#997d52",middle:"#d1401f",ramp:"#008172",repeat:"#8255ae"};
const paths={early:"前方",even:"均等",late:"後方",middle:"中央",ramp:"漸増",repeat:"1種類"};
const avg=v=>v.reduce((a,b)=>a+b,0)/v.length;
const sx=x=>60+x*770, sy=(v,m)=>272-v/m*250;
let clock='N';
function draw(){
 const arm=$('#arm').value,mode=$('#mode').value,rep=$('#rep').value,only=$('#only').checked;
 let data=raw.filter(t=>t.a==arm&&(rep=="all"||t.r==rep)&&(!only||['middle','ramp'].includes(t.p)));
 const curves=data.map(t=>{
 const u=t[clock], sum=u.reduce((a,b)=>a+b,0), y=t.y,scale=mode=="level"?1:avg(y);let left=0;
 const dots=u.map((d,j)=>{let x=(left+d*.5)/sum;left+=d;return [x,y[j]/scale,y[j],j+1,left];});
 return {dots,key:t.p,r:t.r}
 });
 let hi=1.07*Math.max(...curves.flatMap(c=>c.dots.map(d=>d[1])));
 let out='<svg viewBox="0 0 850 316" role="img" aria-label="確定位置ごとの停止波形">';
 for(let i=0;i<=5;i++){
 let y=sy(hi*i/5,hi),x=sx(i/5);
 out+='<path d="M60 '+y+' H830 M'+x+' 22 V272" stroke="#d9e3e6" fill="none"/><text x="51" y="'+(y+4)+'" text-anchor="end">'+(hi*i/5).toFixed(hi<5?2:1)+'</text><text x="'+x+'" y="298" text-anchor="middle">'+20*i+'%</text>';
 }
 if(mode!='level')out+='<path d="M60 '+sy(1,hi)+' H830" stroke="#566b7c" stroke-dasharray="4 6"/>';
 for(const c of curves){
 let hue=colors[c.key],pts=c.dots.map(d=>sx(d[0])+','+sy(d[1],hi)).join(' ');
 out+='<polyline fill="none" stroke="'+hue+'" opacity="'+(rep=='all'?0.44:0.87)+'" stroke-width="1.6" stroke-linejoin="round" points="'+pts+'"/>';
 }
 for(const c of curves) for(const [x,y,t,j,v] of c.dots){
 const msg=paths[c.key]+'・反復'+c.r+'　#'+j+'　'+t.toFixed(3)+' ms　'+clocks[clock]+' 累積 '+v.toLocaleString('ja-JP',{maximumFractionDigits:5});
 out+='<circle cx="'+sx(x)+'" cy="'+sy(y,hi)+'" r="3.5" fill="'+colors[c.key]+'" fill-opacity=".08" data-msg="'+msg+'"><title>'+msg+'</title></circle>';
 }
 $('#graph').innerHTML=out+'</svg>';
 $('#hints').textContent='横軸は'+clocks[clock]+'の終端までの進捗（各区間中央）。縦軸は'+(mode=='level'?'確定停止 ms。':'停止時間 ÷ 走行内平均。破線は1。');
 $('#tip').textContent='点に触れると確定番号・停止時間・区間終了時の時計位置を表示';
 $('#legend').innerHTML=Object.entries(paths).filter(([k])=>curves.some(c=>c.key==k)).map(([k,x])=>'<span style="color:'+colors[k]+'">● '+x+'</span>').join('　');
 all('circle').forEach(e=>['pointerover','click'].forEach(ev=>e.addEventListener(ev,()=>$('#tip').textContent=e.dataset.msg)));
 all('button').forEach(b=>b.setAttribute("aria-pressed",b.dataset.k==clock));
}
$('#pick').innerHTML=Object.entries(clocks).map(([k,v])=>'<button data-k="'+k+'">'+v+'</button>').join('');
all('button').forEach(b=>b.onclick=()=>{clock=b.dataset.k;draw()});
all('select,input').forEach(e=>e.onchange=draw);
draw()
