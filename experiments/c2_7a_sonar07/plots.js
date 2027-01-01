"use strict";
const get=id=>document.getElementById(id);
const colors=['#007d70','#c8561c','#5e4eb2'];
const fmt=x=>x.toLocaleString('en-US',{maximumFractionDigits:3});
function plot(traces, field,mode,cum,axis,title) {
 const lines=traces.map(tr=>{let tot=0;return tr.map((r,j)=>{
    let v=(field==0?r[1]:field==1?r[2]:r[1]-r[2])/1e9;
    let pred=field==0?r[3]:field==1?r[4]:r[3]-r[4];
    v=mode==='res'?v-pred:mode==='fit'?pred:v;
    tot+=v;return [axis==='j'?j+1:r[0],cum?tot:v,j+1];
 })});
 const pts=lines.flat(),xs=pts.map(t=>t[0]),ys=pts.map(t=>t[1]);
 const xlo=Math.min(...xs),xhi=Math.max(...xs),lo=Math.min(0,...ys),hi=Math.max(0,...ys);
 const x=v=>xhi===xlo?268:61+(v-xlo)*408/(xhi-xlo), y=v=>218-177*(v-lo)/(hi-lo||1);
 let s='<svg viewBox="0 0 494 268" role="img" aria-label="'+title+'"><text x="5" y="17">'+title+'　秒</text>';
 for(let i=0;i<5;i++){
   let k=lo+(hi-lo)*i/4;
   s+='<line x1="61" x2="469" y1="'+y(k)+'" y2="'+y(k)+'" stroke="#dce6ea"/><text x="54" y="'+(y(k)+4)+'" text-anchor="end">'+fmt(k)+'</text>'
 }
 s+='<line x1="61" x2="469" y1="'+y(0)+'" y2="'+y(0)+'" stroke="#617480"/>';
 lines.forEach((l,i)=>{
   const c=colors[i%3];
   if(xhi!==xlo)s+='<polyline fill="none" stroke="'+c+'" stroke-width="1.4" points="'+l.map(([a,b])=>x(a).toFixed(2)+','+y(b).toFixed(2)).join(' ')+'"/>';
   s+='<g fill="'+c+'" fill-opacity="'+(xlo===xhi?.4:.08)+'">'+l.map(([a,b,j])=>'<circle cx="'+x(a).toFixed(2)+'" cy="'+y(b).toFixed(2)+'" r="2.2"><title>#'+j+' · '+b.toFixed(6)+' s</title></circle>').join('')+'</g>';
 });
 for(let k of new Set([xlo,Math.round((xlo+xhi)/2),xhi]))s+='<text x="'+x(k)+'" y="239" text-anchor="middle">'+fmt(k)+'</text>';
 return s+'<text x="267" y="264" text-anchor="middle">'+(axis==='j'?'確定番号 j':(xlo===xhi?'累積種類数 K 固定・全点同一横座標':'累積種類数 K'))+'</text></svg>';
}
function group(){
 return records.filter(z=>z.key===get('case').value&&z.arm===get('arm').value);
}
function choose(){
 const run=get('run');run.innerHTML='<option value="0">01〜03 重ね描き</option>';
 group().forEach(r=>run.add(new Option('走行 '+r.rep,r.rep)));
 update();
}
function update(){
 const sel=get('run').value;
 const rs=group().filter(r=>sel==='0'?r.rep<=3:r.rep===Number(sel));
 get('series').innerHTML=rs.map((r,i)=>'<span style="--c:'+colors[i]+'">'+r.id+'</span>').join('');
 const mode=get('mode').value, field=Number(get('field').value);
 let out='';
 for (let a of ['j','K']) for (let c of [false,true]) out+=plot(rs.map(r=>r.data),field,mode,c,a,(c?'累積':'区間')+' · '+get('field').selectedOptions[0].text+' · '+get('mode').selectedOptions[0].text);
 get('plots').innerHTML=out;
}
for(let id of ['case','arm']) get(id).addEventListener('change',choose);
for(let id of ['field','mode','run']) get(id).addEventListener('change',update);
choose();
