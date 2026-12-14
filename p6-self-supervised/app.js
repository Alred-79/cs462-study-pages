"use strict";
{
/* ---------- pure math (tested in node) ---------- */
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^(a>>>15),1|a);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296}}
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const norm=(a)=>Math.sqrt(dot(a,a));
const cosine=(a,b)=>dot(a,b)/(norm(a)*norm(b));
const unit=(a)=>{const n=norm(a);return a.map((v)=>v/n)};
function softmaxT(logits,T){const l=logits.map((v)=>v/T);const m=Math.max(...l);const e=l.map((v)=>Math.exp(v-m));const s=e.reduce((p,q)=>p+q,0);return e.map((v)=>v/s)}
/* one anchor: sims[k] = cosine similarity to candidate k, posIdx = which candidate is the positive */
function infoNCE(sims,posIdx,tau){
  const logits=sims.map((s)=>s/tau);
  const exps=logits.map((l)=>Math.exp(l));
  const sum=exps.reduce((p,q)=>p+q,0);
  const probs=exps.map((e)=>e/sum);
  return {logits,exps,sum,probs,pPos:probs[posIdx],loss:-Math.log(probs[posIdx])};
}
/* full NT-Xent on 2N embeddings: rows 0..N-1 are view 1, rows N..2N-1 are view 2 of the same images */
function ntxent(Z,tau){
  const M=Z.length,N=M/2,U=Z.map(unit);let tot=0;
  for(let i=0;i<M;i++){
    const pos=(i+N)%M,logits=[];
    for(let j=0;j<M;j++){if(j!==i)logits.push(dot(U[i],U[j])/tau)}
    const posIdx=pos>i?pos-1:pos;
    const mx=Math.max(...logits),lse=mx+Math.log(logits.reduce((s,l)=>s+Math.exp(l-mx),0));
    tot+=lse-logits[posIdx];
  }
  return tot/M;
}
const matchLoss=(Z1,Z2)=>Z1.reduce((s,z,i)=>s+z.reduce((t,v,k)=>t+(v-Z2[i][k])**2,0),0)/Z1.length;
function stdPerDim(Z){const d=Z[0].length,out=[];for(let j=0;j<d;j++){const m=Z.reduce((s,z)=>s+z[j],0)/Z.length;const v=Z.reduce((s,z)=>s+(z[j]-m)**2,0)/(Z.length-1);out.push(Math.sqrt(v+1e-4))}return out}
const varHinge=(Z,gamma)=>{const sd=stdPerDim(Z);return sd.reduce((s,v)=>s+Math.max(0,gamma-v),0)/sd.length};
const lnConstNCE=(N)=>Math.log(2*N-1);                       /* constant encoder, every candidate ties */
const idealNCE=(N,tau)=>{const e=Math.exp(1/tau);return -Math.log(e/(e+2*N-2))};  /* positive cos 1, negatives cos 0 */

/* ---------- collapse simulator: linear encoder z = W x + b on 2-D "image features" ---------- */
function makeSim(seed,mode){
  const r=mulberry32(seed),N=8,x=[],d=[];
  for(let i=0;i<N;i++){const th=2*Math.PI*i/N+0.35,rad=1.5+0.35*Math.sin(3*i);x.push([rad*Math.cos(th),rad*Math.sin(th)]);
    const a=2*Math.PI*r(),m=(mode==="nce"?0.12:0.4)+(mode==="nce"?0.08:0.2)*r();d.push([m*Math.cos(a),m*Math.sin(a)])}
  const p0=mode==="nce"?[1,0.93,0.93,1,0,0]:[1.15,-0.45,0.45,1.15,0.5,-0.3];
  return {N,x,d,mode,p:p0.slice(),p0:p0.slice(),gamma:1,lam:2,step:0};
}
const enc=(p,x)=>[p[0]*x[0]+p[1]*x[1]+p[4],p[2]*x[0]+p[3]*x[1]+p[5]];
function simZ(sim,p){p=p||sim.p;return {z1:sim.x.map((x,i)=>enc(p,[x[0]+sim.d[i][0],x[1]+sim.d[i][1]])),z2:sim.x.map((x,i)=>enc(p,[x[0]-sim.d[i][0],x[1]-sim.d[i][1]]))}}
function simParts(sim,p){
  const {z1,z2}=simZ(sim,p),mt=matchLoss(z1,z2),all=z1.concat(z2);
  if(sim.mode==="nce"){return {match:mt,nce:ntxent(z1.concat(z2),sim.tau||0.5),total:ntxent(z1.concat(z2),sim.tau||0.5)}}
  if(sim.mode==="var"){const h=varHinge(all,sim.gamma);return {match:mt,hinge:h,total:mt+sim.lam*h}}
  return {match:mt,total:mt};
}
const simLoss=(sim,p)=>simParts(sim,p).total;
function simStep(sim,lr){
  const g=[],h=1e-5;
  for(let k=0;k<6;k++){const a=sim.p.slice(),b=sim.p.slice();a[k]+=h;b[k]-=h;g.push((simLoss(sim,a)-simLoss(sim,b))/(2*h))}
  for(let k=0;k<6;k++)sim.p[k]-=lr*g[k];
  sim.step++;
}
function simMinStd(sim){const {z1,z2}=simZ(sim);return Math.min(...stdPerDim(z1.concat(z2)))}
function simSpread(sim){
  const {z1,z2}=simZ(sim);let all=z1.concat(z2);if(sim.mode==="nce")all=all.map(unit);
  const m=[0,1].map((j)=>all.reduce((s,z)=>s+z[j],0)/all.length);
  return Math.sqrt(all.reduce((s,z)=>s+(z[0]-m[0])**2+(z[1]-m[1])**2,0)/all.length);
}
/* ---------- drills (pure) ---------- */
const pick=(r,a)=>a[Math.floor(r()*a.length)];
function genInfoNCE(r){
  const tau=pick(r,[0.5,1,2]),n=3,sims=[];
  for(let k=0;k<n+1;k++)sims.push(Math.round((r()*1.4-0.5)*10)/10);
  const posIdx=Math.floor(r()*(n+1));
  return {sims,posIdx,tau};
}
const solveInfoNCE=(p)=>infoNCE(p.sims,p.posIdx,p.tau);
const LOSS_POOL=[
 {id:"match",minimum:true},
 {id:"nce",minimum:false},
 {id:"var",minimum:false},
 {id:"ntx",minimum:false},
 {id:"wd",minimum:true},
 {id:"norm",minimum:true},
 {id:"hinge",minimum:false}
];
function genConst(r){
  const item=pick(r,LOSS_POOL),N=pick(r,[2,3,4,5,6]),tau=pick(r,[0.2,0.5,1]),gamma=pick(r,[0.5,1,2]),m=pick(r,[1,2,3]);
  return {id:item.id,N,tau,gamma,margin:m};
}
function solveConst(p){
  const f=(x)=>Math.round(x*100)/100,fs=(x)=>f(x).toFixed(2);
  switch(p.id){
   case "match":return {minimum:true,constLoss:0,why:["Constant encoder: f(x1) = f(x2) = c for every input.","Loss = ||c - c||² = 0.","The loss can never be negative, so 0 is the lowest possible value. The constant encoder reaches it: it IS a global minimum."]};
   case "nce":case "ntx":{
     const c=lnConstNCE(p.N),ideal=idealNCE(p.N,p.tau);
     return {minimum:false,constLoss:f(c),idealLoss:f(ideal),why:[`Constant encoder: every similarity is equal, so every one of the ${2*p.N-1} candidates gets probability 1/${2*p.N-1}.`,`Loss = -ln(1/${2*p.N-1}) = ln(${2*p.N-1}) = ${fs(c)}.`,`A better encoder (positive cosine 1, negatives cosine 0, τ = ${p.tau}) scores -ln(e^${fs(1/p.tau)} / (e^${fs(1/p.tau)} + ${2*p.N-2})) = ${fs(ideal)}, which is lower.`,`${fs(c)} is not the lowest value, so the constant encoder is NOT a global minimum.`]};}
   case "var":{
     const c=p.gamma;
     return {minimum:false,constLoss:f(c),why:[`Constant encoder: the matching term is 0.`,`Every dimension has spread (std) 0, so each hinge term is max(0, ${p.gamma} - 0) = ${p.gamma}. Their average is ${p.gamma}.`,`Total = 0 + ${p.gamma} = ${p.gamma}. An encoder whose dimensions spread to at least ${p.gamma} (and still matches the two views) has hinge 0, so it scores lower.`,`So the constant encoder is NOT a global minimum.`]};}
   case "wd":return {minimum:true,constLoss:0,why:["Constant encoder with the constant set to 0 and all weights 0: f(x) = 0 for every input.","Matching term = ||0 - 0||² = 0, and the weight penalty = 0 as well.","Both terms are at their lowest possible value (0), so this encoder IS a global minimum. A penalty that only shrinks things pushes toward collapse; it does not stop it."]};
   case "norm":return {minimum:true,constLoss:0,why:["Loss = ||f(x1) - f(x2)||² + ||f(x1)||². Both terms are squares, so each is at least 0.","Encoder f(x) = 0 for every input: matching term 0, size term 0. Total 0, the lowest possible.","So the constant (zero) encoder IS a global minimum."]};
   default:{
     const m=p.margin,c=m*m;
     return {minimum:false,constLoss:f(c),why:[`Loss = ||f(x1) - f(x2)||² + max(0, ${m} - ||f(xa) - f(xb)||)², where xa and xb are two different images.`,`Constant encoder: first term 0. Two different images give the same vector, so distance 0 and the hinge is max(0, ${m} - 0)² = ${c}.`,`Total = ${c}. An encoder that keeps different images at least ${m} apart pays 0 there, so it scores lower.`,`So the constant encoder is NOT a global minimum.`]};}
  }
}
const TASKS=[
 {t:"Hide a patch of a bus-stop photo and predict the missing pixels.",a:"img",e:"The answer key is the hidden patch, cut from the photo itself. Image pretext task: inpainting / masked patches."},
 {t:"Turn each photo by 0, 90, 180 or 270 degrees and predict which turn was applied.",a:"img",e:"We chose the turn ourselves, so we know the answer. Image pretext task: rotation prediction."},
 {t:"Remove the colour from photos and predict the original colours.",a:"img",e:"The original colours are the answer key. Image pretext task: colourization."},
 {t:"Cut a photo into 9 tiles, shuffle them, and predict the shuffle.",a:"img",e:"We did the shuffle, so we know it. Image pretext task: jigsaw puzzle."},
 {t:"Make two random crops and colour changes of each photo and train the network to tell which views came from the same photo.",a:"img",e:"Which views share a source photo is known from how we made them. Image pretext task: contrastive (same image?) views."},
 {t:"Hide about 15% of the words in a rider message and predict them from the rest.",a:"txt",e:"The hidden words are the answer key. Text pretext task: masked language modelling (BERT)."},
 {t:"Given the words so far, predict the next word of a message.",a:"txt",e:"The next word is already in the text. Text pretext task: next-token prediction (GPT)."},
 {t:"Given two sentences, predict whether the second really followed the first in the original text.",a:"txt",e:"We built the pairs ourselves, so we know which are real. Text pretext task: next-sentence prediction (BERT)."},
 {t:"Given one centre word, predict the words that appear around it.",a:"txt",e:"The neighbours come from the text. Text pretext task: Word2Vec skip-gram."},
 {t:"Given the words around a gap, predict the one word that fills the gap by averaging their vectors.",a:"txt",e:"The missing word comes from the text. Text pretext task: Word2Vec CBOW."},
 {t:"Each photo comes with a label written by a person ('bus' or 'no bus'); predict the label.",a:"sup",e:"A person supplied the answer key. That is supervised learning, and that is the expensive part."},
 {t:"Each message carries a tag written by a person ('delay' or 'refund'); predict the tag.",a:"sup",e:"Human-written tags are the answer key. Supervised learning."},
 {t:"Each photo is marked 'crowded' or 'empty' by a person; predict the mark.",a:"sup",e:"A person made the mark. Supervised learning."},
 {t:"Group 100,000 unlabeled photos into 5 clusters by similarity, with no prediction target.",a:"uns",e:"There is no answer key at all, only structure to find. Unsupervised learning (k-means style)."},
 {t:"Compress unlabeled messages to 2 numbers each with PCA so they can be plotted.",a:"uns",e:"No target is predicted. Unsupervised learning."}
];
function genTask(r){const t=pick(r,TASKS);return {text:t.t,answer:t.a}}
const solveTask=(p)=>({answer:p.answer,why:(TASKS.find((t)=>t.t===p.text)||{}).e});

/* ---------- DOM (skipped under node) ---------- */
if(typeof document!=="undefined"){
const $=(id)=>document.getElementById(id);
const REDUCED=!!(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches);
const RO={};
const watch=(name,node,fn)=>{if(typeof ResizeObserver==="undefined")return;RO[name]=new ResizeObserver(()=>fn());RO[name].observe(node)};
const f2=(x)=>(Math.round(x*100)/100).toFixed(2);
const f3=(x)=>(Math.round(x*1000)/1000).toFixed(3);
const fx=(x,k)=>{const s=(Math.round(x*Math.pow(10,k))/Math.pow(10,k)).toFixed(k);return s==="-0.00"?"0.00":s};
const setT=(id,t)=>{const e=$(id);if(e)e.textContent=t};
const hue=(i)=>`hsl(${i*47+10},68%,56%)`;

/* ===== collapse / fix simulators ===== */
function mountSim(P,mode,opt){
  const svg=$(P+"Svg");if(!svg)return null;
  const sim=makeSim(opt.seed||7,mode);if(mode==="nce")sim.tau=0.5;
  const R=mode==="nce"?1.5:3.6;let run=false,raf=0;
  const ghost=simZ(sim).z1;
  function draw(){
    const w=svg.clientWidth||320,h=Math.min(w,opt.maxH||340),s=Math.min(w,h)/(2*R),cx=w/2,cy=h/2;
    svg.setAttribute("viewBox",`0 0 ${w} ${h}`);svg.style.height=h+"px";
    const X=(v)=>(cx+v*s).toFixed(1),Y=(v)=>(cy-v*s).toFixed(1),nz=(z)=>mode==="nce"?unit(z):z;
    const {z1,z2}=simZ(sim);let o=`<g style="stroke:currentColor;opacity:.22" fill="none"><line x1="0" x2="${w}" y1="${cy}" y2="${cy}"/><line y1="0" y2="${h}" x1="${cx}" x2="${cx}"/>`;
    if(mode==="nce")o+=`<circle cx="${cx}" cy="${cy}" r="${s}"/>`;
    o+="</g>";
    if(mode!=="nce")ghost.forEach((g,i)=>{o+=`<circle cx="${X(g[0])}" cy="${Y(g[1])}" r="3" style="fill:currentColor;opacity:.28"/>`});
    z1.forEach((a,i)=>{const A=nz(a),B=nz(z2[i]),c=hue(i);
      o+=`<line x1="${X(A[0])}" y1="${Y(A[1])}" x2="${X(B[0])}" y2="${Y(B[1])}" style="stroke:${c};stroke-width:2"/>`+
        `<circle cx="${X(A[0])}" cy="${Y(A[1])}" r="6.5" style="fill:${c}"/>`+
        `<circle cx="${X(B[0])}" cy="${Y(B[1])}" r="6" style="fill:none;stroke:${c};stroke-width:2.5"/>`});
    svg.innerHTML=o;
    const pt=simParts(sim),sp=mode==="var"?simMinStd(sim):simSpread(sim);
    setT(P+"Loss",fx(pt.total,3));setT(P+"Match",fx(pt.match,3));if(pt.hinge!==undefined)setT(P+"Hinge",fx(pt.hinge,3));
    setT(P+"Spread",fx(sp,3));setT(P+"StepN",String(sim.step));
    if(mode==="match")setT(P+"Verd",sp<0.05?"No. Every image gets the same vector.":"Yes. Images sit at different points.");
  }
  function stop(){run=false;cancelAnimationFrame(raf);const b=$(P+"Train");if(b){b.textContent=sim.step>=opt.max?"Train again":sim.step>0?"Train more":"Train";b.classList.remove("on")}}
  function frame(){for(let k=0;k<(opt.spf||1);k++)simStep(sim,opt.lr);draw();if(run&&sim.step<opt.max)raf=requestAnimationFrame(frame);else stop()}
  function train(){
    if(run){stop();return}
    if(sim.step>=opt.max){sim.p=sim.p0.slice();sim.step=0}
    if(REDUCED){for(let k=0;k<opt.max;k++)simStep(sim,opt.lr);draw();return}
    run=true;const b=$(P+"Train");if(b){b.textContent="Pause";b.classList.add("on")}raf=requestAnimationFrame(frame);
  }
  $(P+"Train").addEventListener("click",train);
  $(P+"Step").addEventListener("click",()=>{stop();for(let k=0;k<10;k++)simStep(sim,opt.lr);draw()});
  $(P+"Reset").addEventListener("click",()=>{stop();sim.p=sim.p0.slice();sim.step=0;draw()});
  watch(P+"Sim",svg,draw);draw();
  sim.draw=draw;
  return sim;
}
const simH=mountSim("h","match",{lr:0.04,spf:1,max:400});
const simA=mountSim("a","nce",{lr:0.3,spf:1,max:300});
const simB=mountSim("b","var",{lr:0.02,spf:2,max:500});
if(simA){$("aTau").addEventListener("input",(e)=>{simA.tau=+e.target.value;setT("aTauO",(+e.target.value).toFixed(2));simA.draw()})}
if(simB){$("bGam").addEventListener("input",(e)=>{simB.gamma=+e.target.value;setT("bGamO",(+e.target.value).toFixed(1));simB.draw()})}

/* ===== scene pictures ===== */
let uid=0;
const PIC=(inner,lab)=>`<svg class="pv" viewBox="0 0 100 100" role="img" aria-label="${lab||"picture"}">${inner}</svg>`;
const use=(S)=>`<use href="#scene${S}"/>`;
const picFull=(S)=>PIC(use(S),"bus-stop photo");
const picGray=(S)=>PIC(`<g filter="url(#fGray)">${use(S)}</g>`,"grayscale photo");
const picRot=(S,deg)=>PIC(`<g transform="rotate(${deg} 50 50)">${use(S)}</g>`,"photo rotated "+deg+" degrees");
function tileOrder(seed){const r=mulberry32(seed),a=[0,1,2,3,4,5,6,7,8];for(let i=8;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function picTiles(S,perm){
  const t=100/3;let o="";
  perm.forEach((src,slot)=>{const sx=(slot%3)*t,sy=Math.floor(slot/3)*t,tx=(src%3)*t,ty=Math.floor(src/3)*t;
    o+=`<svg x="${sx.toFixed(2)}" y="${sy.toFixed(2)}" width="${t.toFixed(2)}" height="${t.toFixed(2)}" viewBox="${tx.toFixed(2)} ${ty.toFixed(2)} ${t.toFixed(2)} ${t.toFixed(2)}">${use(S)}</svg>`});
  o+=`<g style="stroke:var(--bg);stroke-width:1.4"><line x1="${t}" x2="${t}" y1="0" y2="100"/><line x1="${2*t}" x2="${2*t}" y1="0" y2="100"/><line y1="${t}" y2="${t}" x1="0" x2="100"/><line y1="${2*t}" y2="${2*t}" x1="0" x2="100"/></g>`;
  return PIC(o,"photo cut into nine shuffled tiles");
}
function maskSet(seed,k){const r=mulberry32(seed),a=[];for(let i=0;i<16;i++)a.push(i);for(let i=15;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return new Set(a.slice(0,k))}
function picMask(S,set,showMasked){
  let o=use(S);
  for(let i=0;i<16;i++){const m=set.has(i);if(showMasked===m)continue;
    const x=(i%4)*25,y=Math.floor(i/4)*25;
    o+=showMasked?`<rect x="${x}" y="${y}" width="25" height="25" style="fill:var(--bg);opacity:.9"/>`:`<rect x="${x}" y="${y}" width="25" height="25" style="fill:var(--rule);stroke:var(--bg);stroke-width:.8"/>`}
  return PIC(o,showMasked?"the hidden patches":"photo with patches hidden");
}
/* augmentation view */
function picView(v,S){
  const id="vf"+(uid++),size=100*v.scale,cx=Math.min(v.cx,100-size),cy=Math.min(v.cy,100-size);
  const b=v.bri;
  const f=`<filter id="${id}" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB"><feColorMatrix type="hueRotate" values="${v.hue}"/><feComponentTransfer><feFuncR type="linear" slope="${b}"/><feFuncG type="linear" slope="${b}"/><feFuncB type="linear" slope="${b}"/></feComponentTransfer>${v.blur>0?`<feGaussianBlur stdDeviation="${v.blur*v.scale}"/>`:""}</filter>`;
  const o=`<defs>${f}</defs><g transform="${v.flip?"translate(100 0) scale(-1 1)":""}"><svg x="0" y="0" width="100" height="100" viewBox="${cx.toFixed(1)} ${cy.toFixed(1)} ${size.toFixed(1)} ${size.toFixed(1)}"><g filter="url(#${id})">${use(S)}</g></svg></g>`;
  return PIC(o,"augmented view");
}
const randView=(r)=>({scale:0.5+0.5*r(),cx:60*r(),cy:60*r(),hue:Math.round((r()-0.5)*100),bri:+(0.75+0.5*r()).toFixed(2),flip:r()<0.5,blur:r()<0.5?+(r()*2).toFixed(1):0});

/* ===== pretext gallery ===== */
const IMG_TASKS=[
 {k:"color",n:"Colourization",line:"Take the colour away. The original colours are the answer key.",learn:"Sky is blue, grass is green, a bus is yellow. To guess colours the network has to recognise what each thing is."},
 {k:"rot",n:"Rotation",line:"Turn the photo by 0, 90, 180 or 270 degrees and predict which. We did the turning, so we know the answer.",learn:"It can only tell which way is up if it recognises the sky, the ground and the bus wheels."},
 {k:"jig",n:"Jigsaw",line:"Cut the photo into 9 tiles, shuffle them, predict the shuffle.",learn:"It must know that wheels go under the bus and the sign pole stands at the side of the road."},
 {k:"mask",n:"Masked patches",line:"Hide patches and predict the pixels under them. This is inpainting; the masked autoencoder does it with many patches hidden.",learn:"To paint the missing part of a bus it has to know what a bus looks like and how the picture continues."},
 {k:"con",n:"Contrastive views",line:"Make two random views of one photo. Are these two views of the same photo?",learn:"Views of one photo share content but differ in crop and colour, so it must learn features that ignore the crop and colour."}
];
const TXT_TASKS=[
 {k:"mlm",n:"Masked language model",line:"BERT masks 15% of the tokens and predicts them from the words on both sides. Click words to hide or show them."},
 {k:"gpt",n:"Next token",line:"GPT predicts each next token from the tokens before it. Every position in the text is a free training example."},
 {k:"nsp",n:"Next sentence",line:"BERT is shown two sentences and predicts whether B really followed A in the source text."},
 {k:"sg",n:"Skip-gram",line:"Word2Vec skip-gram: given the centre word, predict each word in the window around it."},
 {k:"cbow",n:"CBOW",line:"Word2Vec CBOW: given the words around a gap, predict the word in the gap."}
];
const SENT="Please tell me why the number 12 bus is running late this morning".split(" ");
const pt={img:"color",txt:"mlm",rot:90,perm:tileOrder(3),ratio:8,mseed:5,vseed:11,masked:new Set([7,10])};
const tok=(t,c)=>`<span class="tok ${c||""}">${t}</span>`;
const cell=(n,title,body,cap)=>`<div class="cell"><b>${n}. ${title}</b>${body}${cap?`<p class="note">${cap}</p>`:""}</div>`;
const ar='<div class="ar" aria-hidden="true">&rarr;</div>';
function renderImg(){
  const t=IMG_TASKS.find((x)=>x.k===pt.img);let a,b,c,ctl="";
  if(t.k==="color"){a=picFull("A");b=picGray("A");c=picFull("A");
    a=cell(1,"Original photo",a);b=cell(2,"Network sees",b,"colour removed");c=cell(3,"Must predict",c,"the original colours")}
  else if(t.k==="rot"){const idx=[0,90,180,270].indexOf(pt.rot);
    a=cell(1,"Original photo",picFull("A"));b=cell(2,"Network sees",picRot("A",pt.rot),"turned by us");c=cell(3,"Must predict",`<div class="lbl">${pt.rot}&deg;</div>`,`class ${idx} of 4: 0, 90, 180, 270`);
    ctl=[0,90,180,270].map((d)=>`<button data-act="rot" data-v="${d}" class="${d===pt.rot?"on":""}">${d}&deg;</button>`).join("")}
  else if(t.k==="jig"){
    a=cell(1,"Original photo",picFull("A"));b=cell(2,"Network sees",picTiles("A",pt.perm),"tiles shuffled by us");
    c=cell(3,"Must predict",`<div class="pgrid">${pt.perm.map((p)=>`<span>${p+1}</span>`).join("")}</div>`,"for each slot, which original tile (1 to 9, left to right, top to bottom) is shown there. Real methods pick one of a fixed set of shuffles.");
    ctl=`<button data-act="shuffle">New shuffle</button>`}
  else if(t.k==="mask"){const set=maskSet(pt.mseed,pt.ratio);
    a=cell(1,"Original photo",picFull("A"));b=cell(2,"Network sees",picMask("A",set,false),`${pt.ratio} of 16 patches hidden (${pt.ratio*100/16}%)`);c=cell(3,"Must predict",picMask("A",set,true),"the pixels under the hidden patches");
    ctl=[4,8,12].map((k)=>`<button data-act="ratio" data-v="${k}" class="${k===pt.ratio?"on":""}">${k*100/16}% hidden</button>`).join("")+`<button data-act="newmask">New mask</button>`}
  else{const r=mulberry32(pt.vseed),v1=randView(r),v2=randView(r),vb=randView(r);
    a=cell(1,"Two photos",`<div class="duo">${picFull("A")}${picFull("B")}</div>`,"photo A and photo B");
    b=cell(2,"Network sees",`<div class="duo3">${picView(v1,"A")}${picView(v2,"A")}${picView(vb,"B")}</div>`,"views A&#8321;, A&#8322;, B&#8321;");
    c=cell(3,"Must predict",`<p class="small"><b>A&#8321; vs A&#8322;:</b> same image</p><p class="small"><b>A&#8321; vs B&#8321;:</b> different image</p>`,"the answer comes from how we made the views");
    ctl=`<button data-act="newviews">New random views</button>`}
  $("ptImg").innerHTML=`<p><b>${t.n}.</b> ${t.line}</p><div class="trip">${a}${ar}${b}${ar}${c}</div><div class="row">${ctl}</div><p class="note">To solve it the network must learn: ${t.learn}</p>`;
}
function renderTxt(){
  const t=TXT_TASKS.find((x)=>x.k===pt.txt);let body="",ctl="";
  if(t.k==="mlm"){
    const m=pt.masked,n=SENT.length;
    const inp=SENT.map((w,i)=>`<button class="tok ${m.has(i)?"m":""}" data-act="tok" data-v="${i}" aria-pressed="${m.has(i)}">${m.has(i)?"[MASK]":w}</button>`).join("");
    const tgt=SENT.map((w,i)=>m.has(i)?tok(w,"t"):"").join("")||"<i>nothing hidden</i>";
    body=`<div class="trip">${cell(1,"Original message",`<div class="toks">${SENT.map((w)=>tok(w)).join("")}</div>`)}${ar}${cell(2,"Network sees (click to mask)",`<div class="toks">${inp}</div>`,`${m.size} of ${n} tokens masked = ${(m.size*100/n).toFixed(0)}%. BERT aims for 15%: 15% of ${n} is ${(0.15*n).toFixed(2)}, about 2.`)}${ar}${cell(3,"Must predict",`<div class="toks">${tgt}</div>`,"the hidden words")}</div>`}
  else if(t.k==="gpt"){const rows=[3,5,8].map((k)=>`<div class="toks">${SENT.slice(0,k).map((w)=>tok(w)).join("")}${tok("?","m")}<span class="small">&rarr;</span>${tok(SENT[k],"t")}</div>`).join("");
    body=`<div class="trip">${cell(1,"Original message",`<div class="toks">${SENT.map((w)=>tok(w)).join("")}</div>`)}${ar}${cell(2,"Network sees",`<p class="small">words so far, nothing to the right</p>`)}${ar}${cell(3,"Must predict",`<p class="small">the next word</p>`)}</div><p><b>Three of the 12 examples this one message gives:</b></p>${rows}`}
  else if(t.k==="nsp"){
    body=`<div class="trip">${cell(1,"Original text",`<div class="toks">${tok("A: Where is the 12 bus?")}${tok("B: It is two stops away.")}</div>`)}${ar}${cell(2,"Network sees",`<div class="toks">${tok("[CLS]","c")}${tok("Where is the 12 bus?")}${tok("[SEP]","c")}${tok("It is two stops away.")}${tok("[SEP]","c")}</div><p class="small">or, half the time, B swapped for a random sentence: "The pizza was cold."</p>`)}${ar}${cell(3,"Must predict",`<p class="small"><b>IsNext</b> for the real B, <b>NotNext</b> for the swapped one. BERT reads this off the [CLS] token.</p>`)}</div>`}
  else if(t.k==="sg"){
    const W=["the","12","bus","is","running"];
    body=`<div class="trip">${cell(1,"Original text",`<div class="toks">${W.map((w)=>tok(w)).join("")}</div>`,"window size 2 around the centre word")}${ar}${cell(2,"Network sees",`<div class="toks">${tok("bus","c")}</div>`,"one centre word")}${ar}${cell(3,"Must predict",`<div class="toks">${["the","12","is","running"].map((w)=>tok(w,"t")).join("")}</div>`,"each neighbour, one training pair each: (bus, the), (bus, 12), (bus, is), (bus, running)")}</div>`}
  else{
    const W=["the","12","bus","is","running"];
    body=`<div class="trip">${cell(1,"Original text",`<div class="toks">${W.map((w)=>tok(w)).join("")}</div>`)}${ar}${cell(2,"Network sees",`<div class="toks">${tok("the")}${tok("12")}${tok("?","m")}${tok("is")}${tok("running")}</div>`,"the context words are combined (averaged) into one vector")}${ar}${cell(3,"Must predict",`<div class="toks">${tok("bus","t")}</div>`,"the word in the gap")}</div>`}
  $("ptTxt").innerHTML=`<p><b>${t.n}.</b> ${t.line}</p>${body}`;
}
function tabs(id,list,key,fn){
  $(id).innerHTML=list.map((t)=>`<button data-k="${t.k}" class="${t.k===pt[key]?"on":""}" aria-pressed="${t.k===pt[key]}">${t.n}</button>`).join("");
  $(id).addEventListener("click",(e)=>{const b=e.target.closest("button");if(!b)return;pt[key]=b.dataset.k;tabs(id,list,key,fn);fn()});
}
tabs("ptTabsImg",IMG_TASKS,"img",renderImg);tabs("ptTabsTxt",TXT_TASKS,"txt",renderTxt);
$("ptImg").addEventListener("click",(e)=>{const b=e.target.closest("button");if(!b)return;const a=b.dataset.act,v=+b.dataset.v;
  if(a==="rot")pt.rot=v;else if(a==="shuffle"){pt.perm=tileOrder(Math.floor(Math.random()*1e6))}else if(a==="ratio")pt.ratio=v;else if(a==="newmask")pt.mseed=Math.floor(Math.random()*1e6);else if(a==="newviews")pt.vseed=Math.floor(Math.random()*1e6);
  renderImg()});
$("ptTxt").addEventListener("click",(e)=>{const b=e.target.closest("button");if(!b||b.dataset.act!=="tok")return;const i=+b.dataset.v;if(pt.masked.has(i))pt.masked.delete(i);else pt.masked.add(i);renderTxt()});
renderImg();renderTxt();

/* ===== two views ===== */
const VW={sel:0,v:[{scale:0.7,cx:10,cy:15,hue:0,bri:1,flip:false,blur:0},{scale:0.6,cx:35,cy:30,hue:-35,bri:1.15,flip:true,blur:1}]};
function renderViews(){
  const [v1,v2]=VW.v;
  $("vwBox").innerHTML=
   `<div class="cell"><b>Original A</b>${picFull("A")}</div>`+
   `<div class="cell"><b>View A&#8321;</b>${picView(v1,"A")}</div>`+
   `<div class="cell"><b>View A&#8322;</b>${picView(v2,"A")}</div>`+
   `<div class="cell"><b>View of other photo B</b>${picView({scale:0.8,cx:12,cy:10,hue:20,bri:1,flip:false,blur:0},"B")}</div>`;
  const v=VW.v[VW.sel];
  $("vCrop").value=v.scale*100;setT("vCropO",Math.round(v.scale*100)+"%");
  $("vHue").value=v.hue;setT("vHueO",v.hue+"°");
  $("vBri").value=v.bri;setT("vBriO",v.bri.toFixed(2));
  $("vBlur").value=v.blur;setT("vBlurO",v.blur.toFixed(1));
  $("vFlip").classList.toggle("on",v.flip);$("vFlip").setAttribute("aria-pressed",String(v.flip));
  $("vwE0").classList.toggle("on",VW.sel===0);$("vwE1").classList.toggle("on",VW.sel===1);
}
$("vwE0").addEventListener("click",()=>{VW.sel=0;renderViews()});
$("vwE1").addEventListener("click",()=>{VW.sel=1;renderViews()});
$("vCrop").addEventListener("input",(e)=>{VW.v[VW.sel].scale=+e.target.value/100;renderViews()});
$("vHue").addEventListener("input",(e)=>{VW.v[VW.sel].hue=+e.target.value;renderViews()});
$("vBri").addEventListener("input",(e)=>{VW.v[VW.sel].bri=+e.target.value;renderViews()});
$("vBlur").addEventListener("input",(e)=>{VW.v[VW.sel].blur=+e.target.value;renderViews()});
$("vFlip").addEventListener("click",()=>{const v=VW.v[VW.sel];v.flip=!v.flip;renderViews()});
$("vwRand").addEventListener("click",()=>{const r=mulberry32(Math.floor(Math.random()*1e6));VW.v=[randView(r),randView(r)];renderViews()});
renderViews();

/* ===== embeddings and cosine ===== */
const EM={a:[3,1],b:[2,3],R:5};
const pol=(v)=>({ang:((Math.atan2(v[1],v[0])*180/Math.PI)+360)%360,len:norm(v)});
function drawE(){
  const svg=$("eSvg"),w=svg.clientWidth||320,h=Math.min(w,360),R=EM.R,s=Math.min(w,h)/(2*R+1),cx=w/2,cy=h/2;
  svg.setAttribute("viewBox",`0 0 ${w} ${h}`);svg.style.height=h+"px";
  const X=(v)=>cx+v*s,Y=(v)=>cy-v*s;
  let o=`<g style="stroke:var(--rule)"><line x1="0" x2="${w}" y1="${cy}" y2="${cy}"/><line y1="0" y2="${h}" x1="${cx}" x2="${cx}"/></g>`;
  const A=EM.a,B=EM.b,la=norm(A),lb=norm(B);
  if(la>0.2&&lb>0.2){const a0=Math.atan2(A[1],A[0]),b0=Math.atan2(B[1],B[0]);let d=b0-a0;while(d>Math.PI)d-=2*Math.PI;while(d<-Math.PI)d+=2*Math.PI;
    const r=0.9*s,x1=cx+r*Math.cos(a0),y1=cy-r*Math.sin(a0),x2=cx+r*Math.cos(b0),y2=cy-r*Math.sin(b0);
    o+=`<path d="M${x1} ${y1} A${r} ${r} 0 0 ${d>0?0:1} ${x2} ${y2}" style="fill:none;stroke:var(--mute);stroke-width:2"/>`}
  o+=`<line x1="${cx}" y1="${cy}" x2="${X(A[0])}" y2="${Y(A[1])}" style="stroke:var(--teal);stroke-width:3"/><line x1="${cx}" y1="${cy}" x2="${X(B[0])}" y2="${Y(B[1])}" style="stroke:var(--coral);stroke-width:3"/>`;
  o+=`<circle data-h="a" cx="${X(A[0])}" cy="${Y(A[1])}" r="11" style="fill:var(--teal);cursor:grab"/><circle data-h="b" cx="${X(B[0])}" cy="${Y(B[1])}" r="11" style="fill:var(--coral);cursor:grab"/>`;
  o+=`<text class="lab" x="${X(A[0])+14}" y="${Y(A[1])-8}">a</text><text class="lab" x="${X(B[0])+14}" y="${Y(B[1])-8}">b</text>`;
  svg.innerHTML=o;
  const d=dot(A,B),c=la>0&&lb>0?d/(la*lb):0;
  $("eRead").innerHTML=`<div>a<b>(${fx(A[0],1)}, ${fx(A[1],1)})</b></div><div>b<b>(${fx(B[0],1)}, ${fx(B[1],1)})</b></div><div>a &middot; b<b>${fx(d,2)}</b></div><div>|a|<b>${fx(la,2)}</b></div><div>|b|<b>${fx(lb,2)}</b></div><div>cosine<b class="${c>=0?"t":"c"}">${fx(c,3)}</b></div><div>angle<b>${la>0&&lb>0?fx(Math.acos(Math.max(-1,Math.min(1,c)))*180/Math.PI,0)+"°":"-"}</b></div>`;
  $("eFormula").textContent=la>0&&lb>0?`cosine = (a · b) / (|a| |b|) = ${fx(d,2)} / (${fx(la,2)} × ${fx(lb,2)}) = ${fx(c,3)}`:"A vector of length 0 has no direction, so the cosine is undefined.";
  [["eAA",pol(A).ang],["eAL",la],["eBA",pol(B).ang],["eBL",lb]].forEach(([id,v])=>{const e=$(id);if(document.activeElement!==e)e.value=v});
  setT("eAAO",fx(pol(A).ang,0)+"°");setT("eALO",fx(la,1));setT("eBAO",fx(pol(B).ang,0)+"°");setT("eBLO",fx(lb,1));
}
const fromPol=(ang,len)=>[len*Math.cos(ang*Math.PI/180),len*Math.sin(ang*Math.PI/180)];
const round1=(v)=>v.map((x)=>Math.round(x*10)/10);
const onE=()=>{EM.a=fromPol(+$("eAA").value,+$("eAL").value);EM.b=fromPol(+$("eBA").value,+$("eBL").value);drawE()};
["eAA","eAL","eBA","eBL"].forEach((id)=>$(id).addEventListener("input",onE));
let drag=null;
const endDrag=()=>{drag=null};
$("eSvg").addEventListener("pointerdown",(e)=>{const h=e.target.dataset&&e.target.dataset.h;if(!h)return;drag=h;try{$("eSvg").setPointerCapture(e.pointerId)}catch(_){}});
$("eSvg").addEventListener("pointermove",(e)=>{if(!drag)return;const svg=$("eSvg"),r=svg.getBoundingClientRect(),w=r.width,h=r.height,s=Math.min(w,h)/(2*EM.R+1);
  let x=(e.clientX-r.left-w/2)/s,y=-(e.clientY-r.top-h/2)/s;const m=Math.max(Math.abs(x),Math.abs(y));if(m>EM.R){x*=EM.R/m;y*=EM.R/m}
  EM[drag]=round1([x,y]);drawE()});
window.addEventListener("pointerup",endDrag);window.addEventListener("pointercancel",endDrag);$("eSvg").addEventListener("lostpointercapture",endDrag);
watch("embed",$("eSvg"),drawE);drawE();

/* ===== constant encoder plug-in ===== */
function drawC(){
  const c=[+$("cC1").value,+$("cC2").value];setT("cC1O",c[0].toFixed(1));setT("cC2O",c[1].toFixed(1));
  const names=["bus photo","shelter photo","empty road"],cs=`(${c[0].toFixed(1)}, ${c[1].toFixed(1)})`;
  $("cTab").innerHTML=names.map((n)=>`<tr><td>${n}, view 1 and view 2</td><td class="n">${cs}</td><td class="n">${cs}</td><td class="n">(${cs} &minus; ${cs})² = 0.00</td></tr>`).join("");
}
$("cC1").addEventListener("input",drawC);$("cC2").addEventListener("input",drawC);drawC();

/* ===== stop-gradient diagram ===== */
const SG={sg:true,pred:true};
function drawS(){
  const on=SG.sg,pr=SG.pred;
  const gT="stroke:var(--teal);stroke-width:3;fill:none",gX="stroke:var(--mute);stroke-width:2;stroke-dasharray:5 5;fill:none";
  const topE=gT,botE=on?gX:gT;
  const bx=(x,y,w,t,sub,dash)=>`<g><rect x="${x}" y="${y}" width="${w}" height="40" rx="8" style="fill:var(--card);stroke:var(--ink);stroke-width:1.5;${dash?"stroke-dasharray:4 4;":""}"/><text class="lab" x="${x+w/2}" y="${y+18}" text-anchor="middle">${t}</text><text x="${x+w/2}" y="${y+33}" text-anchor="middle" style="font-size:11px">${sub||""}</text></g>`;
  const arrow=(x1,y1,x2,y2,st)=>`<path d="M${x1} ${y1} L${x2} ${y2}" style="${st}" marker-end="url(#sgArr)"/>`;
  let o=`<defs><marker id="sgArr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" style="fill:var(--mute)"/></marker></defs>`;
  o+=bx(10,30,70,"view x₁","")+arrow(80,50,110,50,topE)+bx(110,30,90,"encoder f","same weights")+arrow(200,50,230,50,topE)+bx(230,30,110,pr?"predictor g":"(no predictor)",pr?"extra layers":"identity",!pr)+arrow(340,50,380,50,topE)+bx(380,30,70,"p₁","");
  o+=bx(10,150,70,"view x₂","")+arrow(80,170,110,170,botE)+bx(110,150,90,"encoder f","same weights")+arrow(200,170,380,170,botE)+bx(380,150,70,"z₂","");
  if(on)o+=`<rect x="262" y="152" width="96" height="36" rx="6" style="fill:var(--coralbg);stroke:var(--coral);stroke-width:1.5"/><text class="lab" x="310" y="175" text-anchor="middle" style="fill:var(--coral)">stop-gradient</text>`;
  o+=bx(520,90,110,"loss","−cos(p₁, z₂)")+arrow(450,50,560,88,topE)+arrow(450,170,560,132,botE);
  o+=`<text x="10" y="18">1 &nbsp;top branch: the loss can change f here</text><text x="10" y="215">${on?"2 &nbsp;bottom branch: z₂ is treated as a fixed number, no gradient flows back":"2 &nbsp;bottom branch: gradient also flows back into f"}</text>`;
  $("sSvg").innerHTML=o;
  $("sSG").classList.toggle("on",on);$("sSG").setAttribute("aria-pressed",String(on));$("sPred").classList.toggle("on",pr);$("sPred").setAttribute("aria-pressed",String(pr));
  $("sNote").textContent=on&&pr?"This is the setting used by SimSiam (and BYOL, which also keeps a slowly updated copy of the encoder for the bottom branch). It needs no negatives, and in practice it usually does not collapse; why is still debated. Some dimensions can still go unused (dimensional collapse).":
   !on?"Gradient reaches f from both branches. In the SimSiam paper's ablation this version collapses: training drives the loss to its minimum with a constant output.":
   "Stop-gradient is on but there is no predictor. In the SimSiam paper's ablation this also collapses.";
}
$("sSG").addEventListener("click",()=>{SG.sg=!SG.sg;drawS()});$("sPred").addEventListener("click",()=>{SG.pred=!SG.pred;drawS()});drawS();

/* ===== InfoNCE one anchor ===== */
const NL=["positive: other view of the same photo","negative: another photo (1)","negative: another photo (2)","negative: another photo (3)"];
function drawN(){
  const sims=[0,1,2,3].map((k)=>+$("nS"+k).value),tau=+$("nTau").value;
  sims.forEach((v,k)=>setT("nS"+k+"O",fx(v,1)));setT("nTauO",tau.toFixed(2));
  const r=infoNCE(sims,0,tau),negSum=r.probs.slice(1).reduce((a,b)=>a+b,0);
  $("nTab").innerHTML=r.probs.map((p,k)=>`<tr><td data-l="Candidate">${NL[k]}</td><td class="n" data-l="sim">${fx(sims[k],1)}</td><td class="n" data-l="logit = sim/τ">${fx(r.logits[k],2)}</td><td class="n" data-l="e^logit">${fx(r.exps[k],2)}</td><td class="n" data-l="probability">${fx(p,3)}<span class="mini ${k?"c":""}" style="width:${Math.round(p*90)}px"></span></td><td class="n" data-l="push share">${k?fx(p/negSum*100,0)+"%":"-"}</td></tr>`).join("");
  $("nRead").innerHTML=`<div>sum of e^logit<b>${fx(r.sum,2)}</b></div><div>p(positive)<b class="t">${fx(r.pPos,3)}</b></div><div>loss = &minus;ln p<b class="c">${fx(r.loss,3)}</b></div><div>constant encoder: ln 4<b>${fx(Math.log(4),3)}</b></div>`;
}
["nS0","nS1","nS2","nS3","nTau"].forEach((id)=>$(id).addEventListener("input",drawN));
$("nBtns").addEventListener("click",(e)=>{const b=e.target.closest("button");if(!b)return;$("nTau").value=b.dataset.t;drawN()});
drawN();

/* ===== batch matrix ===== */
function drawM(){
  const N=+$("mN").value,M=2*N,A=Math.min(+$("mA").value,M);$("mA").max=M;
  setT("mNO",String(N));setT("mAO",String(A));
  let o="";for(let i=0;i<M;i++)for(let j=0;j<M;j++){const pos=(i+N)%M===j,self=i===j,row=i===A-1;
    o+=`<span class="${self?"cn":pos?"cc":"cl"}" style="${row?"":"opacity:.3"}">${self?"&middot;":pos?"+":"&minus;"}</span>`}
  $("mGrid").style.gridTemplateColumns=`repeat(${M},minmax(0,1fr))`;$("mGrid").innerHTML=o;
  $("mRead").innerHTML=`<div>views 2N<b>${M}</b></div><div>positives per view<b class="c">1</b></div><div>negatives per view 2N&minus;2<b class="t">${M-2}</b></div><div>candidates 2N&minus;1<b>${M-1}</b></div><div>loss if all tie ln(2N&minus;1)<b>${fx(lnConstNCE(N),3)}</b></div>`;
}
$("mN").addEventListener("input",drawM);$("mA").addEventListener("input",drawM);drawM();

/* ===== drills ===== */
const newRng=()=>mulberry32(Math.floor(Math.random()*4294967296));
const ol=(a)=>`<ol>${a.map((s)=>`<li>${s}</li>`).join("")}</ol>`;
let D1=null;
function newD1(){D1=genInfoNCE(newRng());const l=D1.sims.map((s,k)=>`<tr><td>${k===D1.posIdx?"positive (other view of the same photo)":"negative (another photo)"}</td><td class="n">${fx(s,1)}</td></tr>`).join("");
  $("d1Q").innerHTML=`<p>One anchor view and four candidates. The table gives each candidate's cosine similarity to the anchor. Temperature τ = <b>${D1.tau}</b>. Find the InfoNCE loss for this anchor.</p><table><thead><tr><th>Candidate</th><th class="n">cosine</th></tr></thead><tbody>${l}</tbody></table>`;
  $("d1In").value="";$("d1Out").innerHTML="";}
$("d1New").addEventListener("click",newD1);
$("d1Check").addEventListener("click",()=>{if(!D1)return;const r=solveInfoNCE(D1),v=parseFloat($("d1In").value),ok=Math.abs(v-r.loss)<=0.02;
  const rows=r.logits.map((l,k)=>`<tr><td>${k===D1.posIdx?"positive":"negative"}</td><td class="n">${fx(D1.sims[k],1)} / ${D1.tau} = ${fx(l,2)}</td><td class="n">e^${fx(l,2)} = ${fx(r.exps[k],3)}</td></tr>`).join("");
  $("d1Out").innerHTML=`<p class="${ok?"good":"bad"}">${isNaN(v)?"Type a number first.":ok?"Correct.":"Not quite."} Loss = ${fx(r.loss,3)}</p><table><thead><tr><th></th><th class="n">1. logit = sim / τ</th><th class="n">2. e^logit</th></tr></thead><tbody>${rows}</tbody></table>${ol([`Sum of the four e^logit values = ${fx(r.sum,3)}.`,`Probability of the positive = ${fx(r.exps[D1.posIdx],3)} / ${fx(r.sum,3)} = ${fx(r.pPos,4)}.`,`Loss = &minus;ln(${fx(r.pPos,4)}) = <b>${fx(r.loss,3)}</b>.`])}`});
const CTXT={
 match:(p)=>`L = &#8214;f(x₁) &minus; f(x₂)&#8214;² and nothing else`,
 nce:(p)=>`InfoNCE. Batch of N = ${p.N} images (${2*p.N} views). Negatives are the views of the other images. τ = ${p.tau}. Loss for one anchor.`,
 ntx:(p)=>`SimCLR NT-Xent loss, batch of N = ${p.N} images, temperature τ = ${p.tau}. Loss for one anchor.`,
 var:(p)=>`L = &#8214;f(x₁) &minus; f(x₂)&#8214;² + (1/d) &Sigma;ⱼ max(0, γ &minus; stdⱼ), with γ = ${p.gamma}. stdⱼ is the spread of embedding dimension j over the batch.`,
 wd:(p)=>`L = &#8214;f(x₁) &minus; f(x₂)&#8214;² + 0.01 × (sum of squared weights of f)`,
 norm:(p)=>`L = &#8214;f(x₁) &minus; f(x₂)&#8214;² + &#8214;f(x₁)&#8214;²`,
 hinge:(p)=>`L = &#8214;f(x₁) &minus; f(x₂)&#8214;² + max(0, ${p.margin} &minus; &#8214;f(xₐ) &minus; f(x_b)&#8214;)², where xₐ and x_b are two different images`
};
let D2=null,D2v=null;
function newD2(){D2=genConst(newRng());D2v=null;$("d2Yes").classList.remove("on");$("d2No").classList.remove("on");
  $("d2Q").innerHTML=`<p><b>Loss:</b> ${CTXT[D2.id](D2)}</p><p>Plug in a constant encoder, one that outputs the same vector for every image. (a) Is it a global minimum of this loss? (b) What loss value does it get? For a constant encoder, take the lowest value over choices of the constant.</p>`;
  $("d2In").value="";$("d2Out").innerHTML="";}
$("d2New").addEventListener("click",newD2);
$("d2Yes").addEventListener("click",()=>{D2v=true;$("d2Yes").classList.add("on");$("d2No").classList.remove("on")});
$("d2No").addEventListener("click",()=>{D2v=false;$("d2No").classList.add("on");$("d2Yes").classList.remove("on")});
$("d2Check").addEventListener("click",()=>{if(!D2)return;const r=solveConst(D2),v=parseFloat($("d2In").value);
  const a=D2v===r.minimum,b=!isNaN(v)&&Math.abs(v-r.constLoss)<=0.02;
  $("d2Out").innerHTML=`<p class="${a&&b?"good":"bad"}">${D2v===null||isNaN(v)?"Choose yes or no and type a number. ":""}Is it a minimum? <b>${r.minimum?"Yes":"No"}</b> ${a?"(you had this)":""}. Loss of the constant encoder: <b>${fx(r.constLoss,2)}</b> ${b?"(you had this)":""}</p>${ol(r.why)}`});
let D3=null,D3v=null;
const D3L={img:"Pretext task (images)",txt:"Pretext task (text)",sup:"Supervised",uns:"Unsupervised"};
function newD3(){D3=genTask(newRng());D3v=null;$("d3Btns").querySelectorAll("button").forEach((b)=>b.classList.remove("on"));$("d3Q").innerHTML=`<p class="q">${D3.text}</p>`;$("d3Out").innerHTML="";}
$("d3New").addEventListener("click",newD3);
$("d3Btns").addEventListener("click",(e)=>{const b=e.target.closest("button");if(!b)return;D3v=b.dataset.v;$("d3Btns").querySelectorAll("button").forEach((x)=>x.classList.toggle("on",x===b))});
$("d3Check").addEventListener("click",()=>{if(!D3)return;const r=solveTask(D3);
  $("d3Out").innerHTML=`<p class="${D3v===r.answer?"good":"bad"}">${D3v===null?"Pick one first. ":D3v===r.answer?"Correct. ":"Not quite. "}Answer: <b>${D3L[r.answer]}</b>.</p><p>${r.why}</p>`});
newD1();newD2();newD3();

/* ===== click-to-reveal cells ===== */
document.addEventListener("click",(e)=>{const b=e.target.closest&&e.target.closest("button.rv");if(!b)return;const t=b.nextElementSibling;if(!t)return;const show=t.hidden;t.hidden=!show;b.textContent=show?"Hide":"Show";b.setAttribute("aria-expanded",String(show))});

/* ===== copy buttons ===== */
document.querySelectorAll("button.copy").forEach((b)=>b.addEventListener("click",async()=>{
  const src=$(b.dataset.target);try{await navigator.clipboard.writeText(src.textContent);b.textContent="Copied"}catch(e){b.textContent="Select and copy"}
  setTimeout(()=>{b.textContent="Copy"},1600)}));
}
/* ---------- exports for node tests ---------- */
if(typeof module!=="undefined")module.exports={mulberry32,dot,norm,cosine,unit,softmaxT,infoNCE,ntxent,matchLoss,varHinge,stdPerDim,lnConstNCE,idealNCE,makeSim,simStep,simParts,simSpread,simMinStd,simZ,genInfoNCE,solveInfoNCE,genConst,solveConst,genTask,solveTask,TASKS,LOSS_POOL};
}
