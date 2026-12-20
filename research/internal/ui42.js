"use strict";
const $=id=>document.getElementById(id),put=(id,val)=>$(id).textContent=val;
const fmt=(n,d=1)=>Number(n).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}),pct=(x,d=1)=>fmt(100*x,d)+'%',signed=(x,d=1)=>(x>0?'+':'')+fmt(x,d);
const track=(x,color='var(--a)')=>'<div class="track"><i style="width:'+Math.min(100,x*100)+'%;background:'+color+'"></i></div>';
const bar=(s,x,val,c)=>'<div class="line"><span>'+s+'</span><b>'+val+'</b></div>'+track(x,c);
const names={base:'Qwen',prism:'Hexaprism 1.0',full:'Four stages at +1',single:'First stage only at +1',fixed:'Four at +1 without rotation'};
const topics={elementary_mathematics:'Elementary mathematics',high_school_mathematics:'High school mathematics',conceptual_physics:'Conceptual physics',high_school_geography:'Geography',philosophy:'Philosophy',prehistory:'Prehistory',world_religions:'World religions',marketing:'Marketing',sociology:'Sociology *',high_school_physics:'High school physics *',college_mathematics:'College mathematics *',public_relations:'Public relations *'};
const {main,subjects,time:t}=db.results,a=main.base,b=main.prism;
for(const k of ['base','prism']){put(k,pct(main[k].rate,2));put(k+'N',main[k].hits+' correct out of '+b.n)}
put('gap',signed(b.delta_pp,2)+' points');put('net','Net change of '+signed(b.gain-b.loss,0)+' answers out of '+b.n);put('plus',b.gain);put('minus',b.loss);
const n=b.gain+b.loss;
$('balance').innerHTML='<i style="width:'+100*b.gain/(n||1)+'%"></i><i style="background:var(--bad);width:'+100*b.loss/(n||1)+'%"></i>';
put('flips','The choice changed '+b.changed+' times. In '+b.different_wrong+' cases both answers were wrong.');

const R=db.results,C=R.reliability,ci=(a,d=2)=>a.map(v=>signed(v,d)).join(' and ');
put('verdict',R.passed?'The intervention met the success criterion on this sample.':b.p<.05&&b.delta_pp<0?'The prism reduced accuracy on this sample.':'The test did not establish an accuracy gain.');
put('sig','The paired 95% bootstrap interval runs between '+ci(b.ci_pp)+' percentage points. Two-sided exact McNemar test, p = '+fmt(b.p,4)+'.');
put('usage','The controller changed the state on '+R.active+' of 720 questions. On the other '+(720-R.active)+' it chose zero strength.');
put('integrity','Identical scores on all '+R.identity_cases+' neutral checks. Strengths and question counts follow. '+Object.entries(R.strength).map(([v,g])=>signed(+v,2)+' × '+g.n).join('   ·   '));
$('controls').innerHTML=Object.entries(names).map(([k,label])=>{const r=main[k];return '<tr class="'+(k==='prism'?'shadow':'')+'"><td>'+label+'</td><td>'+r.hits+' / '+b.n+'</td><td>'+pct(r.rate,2)+'</td><td>'+(k==='base'?'—':r.gain)+'</td><td>'+(k==='base'?'—':r.loss)+'</td><td>'+(k==='base'?'—':signed(r.delta_pp,2))+'</td></tr>'}).join('');
const labels={test:'First set',replica:'Replication',known:'Known subjects',new:'New subjects'};
$('follow').innerHTML=Object.entries({...R.groups,...R.transfer}).map(([k,r])=>'<tr><td>'+labels[k]+'</td><td>'+r.ref_hits+' / '+r.n+'</td><td>'+r.hits+' / '+r.n+'</td><td>'+r.gain+'</td><td>'+r.loss+'</td><td>'+signed(r.delta_pp,2)+'</td></tr>').join('');
put('followText','The last two rows regroup the same questions by subject. Success required a gain in each set and p below 0.05 across all 720 questions.');
put('details','The learned controller changed the number correct relative to always-on correction by '+signed(R.versus.full.gain-R.versus.full.loss,0)+' answers. At full strength the rotation changed the total by '+signed(R.rotation.gain-R.rotation.loss,0)+' answers relative to zero rotation.');
const maxms=Math.max(t.a,t.b);
$('times').innerHTML=bar('Qwen',t.a/maxms,fmt(t.a)+' ms','var(--b)')+bar('Prism',t.b/maxms,fmt(t.b)+' ms');
put('overhead','Mean time changed by '+signed(t.ms)+' ms ('+signed(t.extra)+'%). The 95% interval runs from '+signed(t.ci_extra[0])+'% to '+signed(t.ci_extra[1])+'%.');
put('direct',(t.faster?'Time decreased on this sample.':t.ci_extra[0]>0?'The prism took longer.':'No speedup was established.')+' All 96 choices match the main study.');
$('confidence').innerHTML=bar('Qwen · raw estimate',a.top_conf,pct(a.top_conf),'var(--b)')+bar('Qwen · calibrated',C.base.p,pct(C.base.p),'var(--amber)')+bar('Qwen · observed accuracy',a.rate,pct(a.rate));
const keys=Object.keys(topics).sort((a,b)=>topics[a].localeCompare(topics[b]));
$('subjects').innerHTML=keys.map(k=>{const r=subjects[k];return '<tr><td>'+topics[k]+'</td><td>'+r.ref_hits+' / 60</td><td>'+r.hits+' / 60</td><td>'+r.gain+'</td><td>'+r.loss+'</td><td>'+signed(r.gain-r.loss,0)+'</td></tr>'}).join('');
$('openTrust').onclick=()=>change('trust');
$('briers').innerHTML=Object.entries(C).map(([k,r])=>'<tr><td>'+names[k]+'</td><td>'+fmt(r.constant,4)+'</td><td>'+fmt(r.raw_brier,4)+'</td><td>'+fmt(r.brier,4)+'</td><td>'+(k==='base'?fmt(r.augmented_brier,4):'—')+'</td></tr>').join('');
const diff=C.base.augmented_vs_cal;
put('extra','Using consensus changed the Brier score relative to calibrated Qwen by '+signed(diff.mean,4)+'. The 95% interval runs between '+ci(diff.ci,4)+'. '+(diff.ci[1]<0?'Error decreased on this sample.':diff.ci[0]>0?'Error increased on this sample.':'The effect of the branch signals remains uncertain.'));
const max=p=>p.indexOf(Math.max(...p)),letter=p=>'ABCD'[max(p)],soft=z=>{let v=z.map(x=>Math.exp(x-Math.max(...z)));return v.map(x=>x/v.reduce((a,b)=>a+b))};
function pairs(p,q,gold=''){
 return '<div class="choices"><span></span><small>Qwen</small><small>Modified</small>'+Array.from('ABCD').map((l,i)=>'<strong class="'+(l===gold?'good':'')+'">'+l+'</strong>'+track(p[i],'var(--b)')+'<span>'+pct(p[i])+'</span>'+track(q[i])+'<span>'+pct(q[i])+'</span>').join('')+'</div>';
}

function risk(){
 const k=$('predictor').value,threshold=+$('cut').value/100;
 const vals=db.cases.map(r=>[r.conf[k],+(letter(k==='prism'?r.prism:r.base)===r.gold)]);
 const chosen=vals.filter(([p])=>p>=threshold),n=chosen.length,ok=chosen.reduce((a,t)=>a+t[1],0);
 put('percent',pct(threshold,0));
 $('coverage').innerHTML=bar('Coverage',n/720,n+' / 720','var(--b)')+bar('Accuracy among accepted answers',n?ok/n:0,n?pct(ok/n):'—');
 let info='';
 if(n){
  const z=1.959964,f=ok/n,a=z*z/n,h=z*Math.sqrt(f*(1-f)/n+a/(4*n)),c=f+a/2;
  info='The 95% interval runs between '+pct((c-h)/(1+a))+' and '+pct((c+h)/(1+a))+'.';
 }
 put('selected',n?ok+' correct and '+(n-ok)+' incorrect.\n'+(720-n)+' for review.\n'+info:'No answers meet this threshold.');
 $('bins').innerHTML=[[0,.4],[.4,.5],[.5,.6],[.6,.7],[.7,1.001]].map(([l,h])=>{
  const v=vals.filter(([p])=>p>=l&&p<h),avg=i=>v.length?pct(v.reduce((a,t)=>a+t[i],0)/v.length):'—';
  return '<tr><td>'+fmt(100*l,0)+'–'+pct(Math.min(h,1),0)+'</td><td>'+v.length+'</td><td>'+avg(0)+'</td><td>'+avg(1)+'</td></tr>'
 }).join('');
}
$('predictor').onchange=risk;$('cut').oninput=risk;risk();
let entries={};let rx=.47,tilt=.67,face=0,list=[],idx=0,row;
let stage=0;
const levels=[12,16,20,24],branches=['Question state','Previous state','State difference','Option states','Previous option states','Option differences'],range=n=>Array.from({length:n},(_,i)=>i);
function change(tab){
 for(const el of document.querySelectorAll('main>section'))el.hidden=el.id!==tab;
 for(const el of document.querySelectorAll('nav button'))el.classList.toggle('on',el.dataset.tab===tab);
 if(tab==='inside')inspect();
 window.scrollTo(0,0);
}
document.querySelectorAll('nav button').forEach(el=>el.onclick=()=>change(el.dataset.tab));
$('browse').onclick=()=>change('inside');
$('topic').innerHTML='<option value="all">All subjects</option>'+keys.map(k=>'<option value="'+k+'">'+topics[k]+'</option>').join('');
$('type').value=b.gain?'gain':b.loss?'loss':'any';
function filter(){
 const kind=$('type').value,s=$('topic').value;
 list=db.cases.filter(r=>{
  if(s!=='all'&&s!==r.subject)return false;
  const u=letter(r.base),v=letter(r.prism);
  return kind==='any'||(kind==='on'&&r.alpha!==0)||(kind==='stop'&&r.alpha===0)||(kind==='same'&&u===v)||(kind==='gain'&&u!==v&&r.gold===v)||(kind==='loss'&&u!==v&&r.gold===u)||(kind==='change'&&u!==v)
 });
 idx=0;inspect();
}
function inspect(){
 $('inspector').hidden=!list.length;$('empty').hidden=!!list.length;
 $('next').disabled=$('prev').disabled=list.length<2;
 $('original').hidden=true;if(!list.length)return;
 row=list[idx];row.gates=row.steps[stage];face=max(row.gates);
 if(entries[row.row]){
  const [question,...opts]=entries[row.row];$('original').hidden=false;
  put('caseText',question+'\n'+opts.map((x,j)=>'ABCD'[j]+'. '+x).join('\n'));
 }
 put('case','Case '+(row.i+1));put('index',(idx+1)+' of '+list.length);
 put('matter',topics[row.subject]);
 const x=soft(row.base),y=soft(row.prism);
 put('summary','Qwen   '+letter(x)+'     →     Prism   '+letter(y)+'\nReference answer   '+row.gold);
 $('probs').innerHTML=pairs(x,y,row.gold);
 put('shift','Selected strength '+signed(row.alpha,2)+'. Calibrated probability for Qwen '+pct(row.conf.base)+', for the prism '+pct(row.conf.prism)+'.');
 put('rowID','MMMLU · IT-IT · row '+row.row+' in the CSV, indexed from zero. '+row.tokens+' input tokens.');
 angles();draw();
}
function angles(){
 if(!row)return;
 row.gates=row.steps[stage];
 const deg=db.rotation[levels[stage]].angles_deg[face];
 put('angles',branches[face]+' · Learned rotation of '+fmt(deg,2)+'°. Relative state change at block '+levels[stage]+' is '+pct(row.rel[stage],2)+'.');
 put('chosen','Branch '+(face+1)+' · weight '+pct(row.gates[face]));
 put('effect',row.alpha===0?'Read only':'Correction active');
 document.querySelectorAll('#stages button').forEach((el,i)=>el.classList.toggle('on',stage===i));
 document.querySelectorAll('#faces button').forEach((el,i)=>el.classList.toggle('on',face===i));
}
$('stages').innerHTML=levels.map((k,j)=>'<button data-idx="'+j+'">Block '+k+'</button>').join('');
document.querySelectorAll('#stages button').forEach(el=>el.onclick=()=>{stage=+el.dataset.idx;angles();draw()});
$('faces').innerHTML=range(6).map((j)=>'<button data-idx="'+j+'">R'+(j+1)+'</button>').join('');
document.querySelectorAll('#faces button').forEach(el=>el.onclick=()=>{face=Number(el.dataset.idx);angles();draw()});
$('type').onchange=$('topic').onchange=filter;
$('next').onclick=()=>{idx=(idx+1)%list.length;inspect()};$('prev').onclick=()=>{idx=(idx+list.length-1)%list.length;inspect()};
let targets=[];
function draw(){
 if(!row||$('inside').hidden||$('inspector').hidden)return;
 const can=$('scene'),ctx=can.getContext('2d'),w=can.clientWidth,h=can.clientHeight,dpr=Math.min(2,window.devicePixelRatio||1);
 can.width=w*dpr;can.height=h*dpr;ctx.scale(dpr,dpr);ctx.translate(w/2,h/2);
 const R=Math.min(w*.293,h*.38),xyz=(j,r,y)=>[Math.cos(j*Math.PI/3+rx)*r,Math.sin(j*Math.PI/3+rx)*r,y];
 function point([x,z,y]){const k=4/(4+(z*Math.cos(tilt)-y*Math.sin(tilt))*.49);return [x*R*k,(z*Math.sin(tilt)+y*Math.cos(tilt))*R*k]}
 function seg(p,q,c,width=1){ctx.beginPath();ctx.moveTo(...point(p));ctx.lineTo(...point(q));ctx.strokeStyle=c;ctx.lineWidth=width;ctx.stroke()}
 function dot(p,r,c){const [x,y]=point(p);ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=c;ctx.shadowColor=c;ctx.shadowBlur=15;ctx.fill();ctx.shadowBlur=0}
 const center=[0,0,0];targets=[];
 for(const j of range(6)){
  for(const y of [-.38,.38])seg(xyz(j,1,y),xyz(j+1,1,y),'#426482');
  seg(xyz(j,1,-.38),xyz(j,1,.38),'#55799b');
  seg(xyz(j,1,0),center,j===face?'#60ebcd':'#73b3ff',.7+row.gates[j]*12);
  seg(center,xyz(j,1,.38),'#ffbd7180');
 }
 for(const j of range(6)){
  const c=j===face?'#60ebcd':'#97c6ff',p=xyz(j,1,0);dot(p,5+row.gates[j]*13,c);targets.push(point(p));
  let [x,y]=point(xyz(j,1.31,0));x=Math.max(-w/2+34,Math.min(w/2-34,x));y=Math.min(h/2-12,Math.max(-h/2+12,y));
  ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle='#0b1828';ctx.fillRect(x-31,y-11,62,22);ctx.fillStyle=c;ctx.font='bold 12px system-ui';ctx.fillText('R'+(j+1)+' · '+Math.round(row.gates[j]*100)+'%',x,y)
 }
 dot(center,10,'#ffc075');ctx.fillStyle='#ffd39e';ctx.textAlign='center';ctx.fillText('Center',0,23)
}
let drag=null;
$('scene').onpointerdown=e=>{drag=[e.clientX,e.clientY];e.target.setPointerCapture(e.pointerId);const r=e.target.getBoundingClientRect();for(const [i,[x,y]] of targets.entries())if(Math.hypot(x-e.clientX+r.x+r.width/2,y-e.clientY+r.y+r.height/2)<20){face=i;angles();draw()}};
$('scene').onpointermove=e=>{if(!drag)return;rx+=(e.clientX-drag[0])*.012;tilt=Math.min(.99,Math.max(.34,tilt+(e.clientY-drag[1])*.007));drag=[e.clientX,e.clientY];draw()};
$('scene').onlostpointercapture=()=>drag=null;window.addEventListener('resize',draw);
filter();change('results');
$('offline').hidden=!!bridge;$('go').disabled=!bridge;
if(bridge)put('status','Connected locally');
function clear(){put('answer','Waiting for a question.');$('livebars').replaceChildren();put('elapsed','');put('liveDetail','')}
$('reset').onclick=()=>{for(const id of ['q',...'ABCD'])$(id).value='';clear()};
for(const el of document.querySelectorAll('#local input,#local textarea,#variant'))el.oninput=clear;
$('go').onclick=async()=>{
 if(!bridge)return;
 const data={q:$('q').value,choices:[...'ABCD'].map(id=>$(id).value),mode:$('variant').value};
 const inputs=document.querySelectorAll('#local button,#local input,#local textarea,#variant');
 inputs.forEach(el=>el.disabled=true);clear();put('answer','Running locally. The first run loads Qwen into memory.');
 try{
 const res=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json','X-Hexaprism':bridge},body:JSON.stringify(data)}),r=await res.json();
 if(!res.ok)throw Error(r.error||'Error');
 put('answer','Qwen   '+letter(r.base)+'     →     '+names[r.mode]+'   '+letter(r.altered));
 $('livebars').innerHTML=pairs(r.base,r.altered);
 put('liveDetail','Estimated probability of correctness for Qwen '+pct(r.confidence)+(r.prism_confidence===null?'':', for the prism '+pct(r.prism_confidence))+'. Applies to questions similar to the Italian sample.');
 put('elapsed','Strength '+signed(r.alpha,2)+' · shared processing '+fmt(r.prefill)+' ms. Final token without modification '+fmt(r.base_ms)+' ms, with modification '+fmt(r.adapted_ms)+' ms. Changes at the four blocks '+r.relative.map(v=>pct(v,2)).join(' · ')+'.');
 }catch(e){put('answer',e.message)}
 finally{inputs.forEach(el=>el.disabled=false)}
};

if(bridge)fetch('/cases',{headers:{'X-Hexaprism':bridge}}).then(r=>r.json()).then(data=>{entries=data;inspect()}).catch(()=>{});
$('copyCase').onclick=()=>{
 if(!row||!entries[row.row])return;
 const [q,...v]=entries[row.row];$('q').value=q;
 v.forEach((s,i)=>$('ABCD'[i]).value=s);$('variant').value='prism';clear();change('local');
};

$('positions').innerHTML=Object.entries(db.order).map(([m,r])=>'<tr><td>'+names[m]+'</td><td>'+r.consistent+' / 48</td><td>'+r.old+' / 48</td><td>'+r.new+' / 48</td><td>'+r.both+' / 48</td></tr>').join('');
