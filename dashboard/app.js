"use strict";
const $=id=>document.getElementById(id);
const esc=v=>String(v??"—").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const fmt=(n,d=2)=>Number.isFinite(n)?n.toLocaleString("en-US",{maximumFractionDigits:d}):"—";
const pct=n=>Number.isFinite(n)?fmt(n*100,1)+"%":"—";
const time=n=>!Number.isFinite(n)?"—":n<1?fmt(n*1000,1)+" ms":n<180?fmt(n,2)+" s":fmt(n/60,1)+" min";
const empty=(title,text)=>'<div class="empty"><h2>'+esc(title)+'</h2><p>'+esc(text)+'</p></div>';
const note=(s,w=false)=>'<div class="note '+(w?'warn':'')+'">'+s+'</div>';
const table=(cols,rows)=>'<div class="scroll"><table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const title=(label,extra="")=>'<div class="row"><h2>'+label+'</h2>'+extra+'</div>';
const options=(id,label,pairs,value)=>'<label>'+label+' <select id="'+id+'">'+pairs.map(([v,n])=>'<option value="'+esc(v)+'" '+(String(v)===String(value)?'selected':'')+'>'+esc(n)+'</option>').join("")+'</select></label>';
const colors=["#c0f575","#8eb5ff","#ffc779"];
const tabs=["Training","GPU","Kernels","Run details"];
const tabKeys=["","gpu","kernels","details"];
const query=()=>new URLSearchParams(tab?{run:selected,tab:tabKeys[tab]}:{run:selected});
let runs=[], selected=new URLSearchParams(location.search).get("run")||"",tab=Math.max(0,tabKeys.indexOf(new URLSearchParams(location.search).get("tab"))),paused=false,busy=false,cache={},charts=[],step="",device="",epoch="",lastView="";
const events=name=>cache[name]?.events||[];
function historyList(){
 const matches=runs.filter(r=>r.id.toLowerCase().includes($("filter").value.toLowerCase()));
 $("count").textContent=runs.length;
 $("runs").innerHTML=matches.map(r=>'<button class="'+(r.id===selected?"active":"")+'" data-run="'+esc(r.id)+'">'+esc(r.id)+'<small>'+[r.files["metrics.jsonl"]?"Metrics":"",r.files["gpu.jsonl"]||r.files["telemetry.jsonl"]?"GPU":"",r.files["trace.jsonl"]?"Trace":""].filter(Boolean).join(" · ")+'</small></button>').join("")||'<p class="muted">No matching runs</p>';
}
async function get(path){
 const res=await fetch(path,{cache:"no-store"});
 if(!res.ok)throw Error(res.status);
 return res.json();
}
async function refresh(){
 if(busy)return;
 busy=true;
 try{
  const list=await get("/api/runs");
  const changed=JSON.stringify(list)!==JSON.stringify(runs);
  runs=list;
  if(!selected && runs.length)selected=runs[0].id;
  if(selected && !runs.some(r=>r.id===selected)){
   if(changed)historyList();
   cache={};lastView="";
   $("heading").textContent=selected;$("tabs").innerHTML="";
   $("content").innerHTML=empty("Waiting for this run","Leave this page open for live updates or select another run.");
   $("status").textContent="Waiting · 3s";
   return;
  }
  if(changed)historyList();
  const pick=selected, files=runs.find(r=>r.id===pick)?.files||{};
  for(const name of Object.keys(files)){
   if(cache[name]?.version===files[name])continue;
   const data=await get("/api/file?"+new URLSearchParams({run:pick,file:name}));
   if(pick!==selected)return;
   cache[name]={...data,version:files[name]};
  }
  for(const file of Object.keys(cache))if(!files[file])delete cache[file];
  const version=pick+JSON.stringify(files)+(Date.now()-Date.parse(events("metrics.jsonl").at(-1)?.timestamp)<30000);
  if(lastView!==version){lastView=version;render()}
  $("status").textContent=paused?"Paused":"Live · 3s";
  $("status").className=paused?"":"on";
 }catch(e){$("status").textContent="Reconnecting";$("status").className="";console.error(e)}
 finally{busy=false}
}
$("runs").onclick=e=>{
 const b=e.target.closest("button");if(!b||selected===b.dataset.run)return;
 selected=b.dataset.run;history.replaceState(null,'','?'+query());cache={};step=device=epoch="";historyList();lastView="";
 $("content").textContent="Loading…";$("heading").textContent=selected;
 const load=()=>busy?setTimeout(load,100):refresh();load();
};
$("filter").oninput=historyList;
$("pause").onclick=()=>{paused=!paused;$("pause").textContent=paused?"Resume":"Pause updates";$("status").textContent=paused?"Paused":"Live";$("status").className=paused?"":"on";if(!paused)refresh()};
$("tabs").onclick=e=>{if(e.target.dataset.tab!==undefined){tab=Number(e.target.dataset.tab);history.replaceState(null,"","?"+query());render()}};
$("content").onchange=e=>{if(e.target.id==="step")step=e.target.value;if(e.target.id==="device")device=e.target.value;if(e.target.id==="epoch")epoch=e.target.value;render()};
function chart(label,x,series,names,unit="",digits=2,asTime=false){
 const index=charts.push({x,series,names,unit,digits,asTime})-1;
 const last=series.map(a=>a.at(-1));
 return '<section><h2>'+label+'</h2><div class="big">'+fmt(last[0],digits)+'<small>'+unit+'</small></div><div class="legend">'+names.map((n,i)=>'<span><i style="background:'+colors[i]+'"></i>'+n+(series.length>1?' '+fmt(last[i],digits)+unit:"")+'</span>').join("")+'</div><svg tabindex="0" role="img" aria-label="'+label+', use left and right arrows for values" class="plot" height="164" id="plot'+index+'"></svg></section>';
}
function plot({x,series,names,unit,digits,asTime},i){
 const el=$("plot"+i);if(!el)return;
 const vals=series.flat().filter(Number.isFinite),w=el.clientWidth,l=46,r=w-12,b=132,t=10;
 if(!vals.length){el.innerHTML='<text x="0" y="75">No samples available</text>';return}
 let min=Math.min(...vals),max=Math.max(...vals),pad=(max-min)*.12||max*.15||1;
 min=Math.max(0,min-pad);max+=pad;
 if(unit==="%"){max=Math.min(max,100);if(min===max)min=0}
 const X=v=>x.length===1?(l+r)/2:l+(v-x[0])/(x.at(-1)-x[0]||1)*(r-l);
 const Y=v=>b-(v-min)/(max-min||1)*(b-t);
 const lab=v=>asTime?new Date(v).toLocaleTimeString("en-GB"):"Epoch "+v;
 const stride=x.length>1?x.slice(1).map((v,j)=>v-x[j]).sort((a,b)=>a-b)[Math.floor((x.length-1)/2)]:1;
 let html="";
 for(let n=0;n<4;n++){
  const v=min+(max-min)*n/3, y=Y(v);
  html+='<path d="M'+l+' '+y+'H'+r+'" stroke="#333940"/><text x="'+(l-7)+'" y="'+(y+4)+'" text-anchor="end">'+(v>=1000?fmt(v/1000,1)+'k':fmt(v,v<1?3:1))+'</text>';
 }
 html+='<text x="'+l+'" y="155">'+lab(x[0])+'</text>';
 if(x.length>1)html+='<text x="'+r+'" y="155" text-anchor="end">'+lab(x.at(-1))+'</text>';
 series.forEach((s,j)=>{
  let path="",points="",connected=false;
  s.forEach((v,k)=>{
   if(!Number.isFinite(v)){connected=false;return}
   const xx=X(x[k]),yy=Y(v);
   const gap=k&&x[k]-x[k-1]>stride*1.8;
   path+=(connected&&!gap?"L":"M")+xx+" "+yy;
   if(x.length<=32||!connected||gap)points+='<circle cx="'+xx+'" cy="'+yy+'" r="'+(x.length<5?4:2.5)+'" fill="'+colors[j]+'"/>';
   connected=true;
  });
  html+='<path d="'+path+'" stroke="'+colors[j]+'" fill="none" stroke-width="2.3" stroke-linejoin="round"/>'+points;
 });
 el.innerHTML=html+'<line y1="6" y2="133" stroke="#bbc4ce" stroke-dasharray="3 3" visibility="hidden"/>';
 let k=x.length-1;
 const line=el.lastElementChild,tip=$("tip");
 function show(){
  const rect=el.getBoundingClientRect();
  line.setAttribute("visibility","visible");line.setAttribute("x1",X(x[k]));line.setAttribute("x2",X(x[k]));
  tip.textContent=[lab(x[k]),...names.map((name,j)=>name+"  "+fmt(series[j][k],digits)+unit)].join("\n");
  tip.hidden=false;tip.style.left=Math.max(4,Math.min(innerWidth-tip.offsetWidth-8,rect.left+X(x[k])+10))+"px";tip.style.top=Math.max(4,rect.top-42)+"px";
 }
 el.onpointermove=e=>{k=x.reduce((a,v,j)=>Math.abs(X(v)-e.offsetX)<Math.abs(X(x[a])-e.offsetX)?j:a,0);show()};
 el.onkeydown=e=>{if(["ArrowLeft","ArrowRight"].includes(e.key)){k=Math.max(0,Math.min(x.length-1,k+(e.key==="ArrowLeft"?-1:1)));show();e.preventDefault()}};
 el.onfocus=show;el.onpointerleave=el.onblur=()=>{tip.hidden=true;line.setAttribute("visibility","hidden")};
}
function training(metrics,estimate){
 const rows=metrics.filter(m=>m.kind==="metric").map(m=>({
  ...m,samples_per_s:m.samples_per_s??(m.elapsed_s>0?m.samples/m.elapsed_s:null)
 }));
 if(!rows.length)return empty("Waiting for metrics","Charts appear when the first training or validation split finishes.");
 const detector=rows.some(m=>Number.isFinite(m.map50))||metrics.some(m=>m.config?.model==="quality-grid");
 const epochs=[...new Set(rows.map(m=>m.epoch))].sort((a,b)=>a-b);
 const vals=rows.filter(m=>m.split==="val"||m.split==="validation");
 const tr=rows.filter(m=>m.split==="train");
 const line=(list,key,scale)=>epochs.map(e=>{const v=list.find(m=>m.epoch===e)?.[key];return Number.isFinite(v)?v*scale:null});
 const panel=(name,key,unit,digits,scale=1)=>chart(name,epochs,[line(tr,key,scale),line(vals,key,scale)],["Train","Validation"],unit,digits);
 const series=(name,list,keys,labels,unit,digits,scale=1)=>chart(name,list.map(m=>m.epoch),keys.map(key=>list.map(m=>Number.isFinite(m[key])?m[key]*scale:null)),labels,unit,digits);
 let body="";
 if(detector){
  const valid=vals.at(-1), best=Math.max(...vals.map(v=>v.map50));
  if(valid)body+=note("<strong>Best validation mAP50 &nbsp; "+fmt(100*best,2)+"%</strong> &nbsp; · &nbsp; Latest "+fmt(100*valid.map50,2)+"% at epoch "+fmt(valid.epoch)+" &nbsp; · &nbsp; Precision "+pct(valid.precision)+" &nbsp; · &nbsp; Recall "+pct(valid.recall)+" at score ≥ "+fmt(valid.score_threshold));
  body+='<div class="grid">'+series("Detection loss",tr,["loss"],["Train"],"",4)+series("Validation mAP50",vals,["map50"],["All classes"],"%",2,100)+series("Throughput",tr,["samples_per_s"],["Train"]," img/s",1)+'</div>';
 }else{
  body='<div class="grid">'+panel("Cross-entropy loss","loss","",4)+panel("Accuracy","accuracy","%",2,100)+panel("Throughput","samples_per_s"," img/s",1)+'</div>';
 }
 if(estimate)body+=note('<strong>OI-20 estimate · 25 epochs</strong> &nbsp; '+time(estimate.full_s)+' including checkpoints &nbsp; · &nbsp; '+time(estimate.full_with_optional_test_s)+' including final test &nbsp; · &nbsp; Pilot projection'+(estimate.full_range_s?' ('+estimate.full_range_s.map(time).join(' – ')+')':''));
 const selectedEpoch=vals.find(v=>String(v.epoch)===epoch)||vals.at(-1);
 const acc=Object.entries((detector?selectedEpoch?.ap50:selectedEpoch?.class_accuracy)||{}).sort((a,b)=>(b[1]??-1)-(a[1]??-1));
 body+='<div class="grid two"><section>'+title("Epoch history",'<small>Latest first</small>')+table(["Epoch","Split","Loss",detector?"mAP50":"Accuracy",detector?"Staging":"Load","Wall"],rows.slice().reverse().map(m=>[fmt(m.epoch),esc(m.split),fmt(m.loss,4),pct(detector?m.map50:m.accuracy),time(detector?m.stage_s:m.load_s),time(m.elapsed_s)]))+'</section><section>'+title("Validation by class",options("epoch","Epoch",vals.map(v=>[v.epoch,v.epoch]),selectedEpoch?.epoch));
 body+=acc.length?table(["Class",detector?"AP50":"Recall",""],acc.map(([key,v])=>[esc(key),pct(v),'<div style="background:#303641;min-width:55px;width:7vw"><div style="height:5px;width:'+Math.min(100,Math.max(0,Number(v)*100||0))+'%;background:var(--blue)"></div></div>'])):empty("No validation data","Per-class scores appear after validation.");
 return body+'</section></div>';
}
function gpu(samples,start,end){
 if(!samples.length)return empty("No GPU samples","Save timestamped device samples in gpu.jsonl next to this run’s metrics.");
 const devices=new Map(samples.map(s=>[s.uuid||String(s.index),s]));
 if(!devices.has(device))device=[...devices.keys()][0];
 const rows=samples.filter(s=>(s.uuid||String(s.index))===device&&Number.isFinite(Date.parse(s.timestamp))).sort((a,b)=>Date.parse(a.timestamp)-Date.parse(b.timestamp));
 const x=rows.map(s=>Date.parse(s.timestamp)),inRun=x.filter(v=>v>=Date.parse(start)&&v<=(end?Date.parse(end):Infinity)).length;
 const plotGPU=(name,key,unit,d=1)=>chart(name,x,[rows.map(s=>s[key])],["Last sample"],unit,d,true);
 return '<div class="row">'+options("device","Device",[...devices].map(([key,v])=>[key,"GPU "+v.index+" · "+v.name]),device)+'<span class="muted">'+x.length+' samples · '+inRun+' within logged run</span></div>'+note("Showing the entire sampling window, including any startup and teardown. Missing readings leave gaps.")+'<div class="grid">'+plotGPU("GPU utilization","gpu_util_pct","%",0)+plotGPU("VRAM used","vram_used_mib"," MiB",0)+plotGPU("Power","power_w"," W")+plotGPU("Temperature","temperature_c"," °C",0)+plotGPU("SM clock","sm_mhz"," MHz",0)+plotGPU("Memory utilization","memory_util_pct","%",0)+'</div>';
}
function kernels(trace){
 const rows=trace.filter(k=>k.kind==="kernel"),summary=trace.find(k=>k.kind==="summary");
 if(!rows.length)return empty("No kernel trace","Trace a short window and save trace.jsonl in this run. Regular training can run without profiling.");
 const steps=[...new Set(rows.map(k=>k.step_id||0))].sort((a,b)=>a-b);
 const data=rows.filter(k=>!step||String(k.step_id||0)===step);
 const groups=new Map();
 for(const k of data){
  const key=JSON.stringify([k.operation,k.graph_id,k.graph_node_id,k.name]);
  if(!groups.has(key))groups.set(key,{k,times:[],sum:0});
  const g=groups.get(key);g.times.push(k.duration_ns/1000);g.sum+=k.duration_ns/1000;
 }
 const list=[...groups.values()].sort((a,b)=>b.sum-a.sum);
 let body='<div class="row">'+options("step","Step",[["","All"],...steps.map(n=>[n,n||"Outside steps"])],step)+'<span>'+data.length+' kernels · '+data.filter(k=>!k.operation).length+' without operation labels</span></div>';
 if(!summary||summary.failed||summary.dropped||summary.kernels!==rows.length)body+=note("Incomplete trace · dropped "+fmt(summary?.dropped),true);
 else body+=note("Trace total · "+fmt(rows.filter(k=>k.step_id).length)+" / "+fmt(summary.kernels)+" assigned to steps · "+fmt(summary.correlated)+" with operation labels · 0 dropped. Summed device times can overlap. Select an operation to inspect its kernel.");
 return body+'<section>'+table(["Operation / kernel","Graph · node","Calls","Median µs","p95 µs","Sum µs"],list.map(({k,times,sum})=>{
  times.sort((a,b)=>a-b);const n=times.length;
  return ['<details><summary>'+esc(k.operation||(k.name.length>68?k.name.slice(0,68)+"…":k.name))+'</summary><code>'+esc(k.name)+'</code></details>',k.graph_id?esc(k.graph_id)+" · "+esc(k.graph_node_id):"—",n,fmt((times[Math.floor((n-1)/2)]+times[Math.floor(n/2)])/2,3),fmt(times[Math.ceil(n*.95)-1],3),fmt(sum,2)];
 }))+'</section>';
}
function render(){
 charts=[];$("tip").hidden=true;
 if(!selected){
  $("heading").innerHTML="<h1>Experiment runs</h1>";$("tabs").innerHTML="";
  $("content").innerHTML=empty("Waiting for your first run","Start training with a run directory inside the watched folder. Spark will pick up metrics.jsonl, gpu.jsonl or trace.jsonl as soon as it appears.");
  return;
 }
 const metrics=events("metrics.jsonl"),run=metrics.find(m=>m.kind==="run")||{},end=metrics.find(m=>m.kind==="end"),cfg=run.config||{},estimate=metrics.find(m=>m.kind==="estimate"),latest=metrics.filter(m=>m.epoch).at(-1);
 const recent=Date.now()-Date.parse(metrics.at(-1)?.timestamp)<30000;
 const status=end?"Completed":run.timestamp?(recent?"In progress":"No end event"):"Capture";
 const size=cfg.image_size??cfg.size,batch=cfg.batch_size??cfg.batch;
 const lr=metrics.filter(m=>m.split==="train").at(-1)?.lr;
 const meta=[cfg.model,size?size+" × "+size:null,cfg.precision,batch?"Batch "+batch:null,cfg.mode,latest?"Epoch "+latest.epoch+(run.epochs?" / "+run.epochs:""):null,latest?"Step "+latest.step:null,Number.isFinite(lr)?"LR "+fmt(lr,8):null,end?time(end.elapsed_s):null];
 $("heading").innerHTML='<h3>'+esc(cfg.dataset||"Local run")+'</h3><div class="row"><h1>'+esc(selected)+'</h1><span class="badge '+(end?"":"wait")+'">'+status+'</span></div><p>'+meta.filter(Boolean).map(esc).join(" &nbsp; · &nbsp; ")+'</p>';
 $("tabs").innerHTML=tabs.map((name,i)=>'<button data-tab="'+i+'" class="'+(tab===i?"active":"")+'">'+name+'</button>').join("");
 const skipped=Object.values(cache).reduce((a,c)=>a+c.skipped,0);
 let body=skipped?note(skipped+" malformed records skipped",true):"";
 if(tab===0)body+=training(metrics,estimate);
 if(tab===1)body+=gpu(cache["gpu.jsonl"]?.events||events("telemetry.jsonl"),run.timestamp,end?.timestamp);
 if(tab===2)body+=kernels(events("trace.jsonl"));
 if(tab===3){
  const details=obj=>'<dl>'+Object.entries(obj).map(([k,v])=>'<dt>'+esc(k.replaceAll("_"," "))+'</dt><dd>'+esc(Array.isArray(v)?v.join(", "):v)+'</dd>').join("")+'</dl>';
  const cp=metrics.filter(m=>m.kind==="checkpoint");
  const map=cp.some(c=>Number.isFinite(c.map50));
  body+='<div class="grid two"><section>'+title("Configuration")+details(cfg)+'</section><section>'+title("Lifecycle")+details({started:run.timestamp,ended:end?.timestamp,resumed_epoch:run.resumed_epoch,starting_step:run.step,startup:time(run.startup_s),elapsed:time(end?.elapsed_s)})+title("Checkpoints")+(cp.length?table(["Epoch","Step",map?"mAP50":"Save time"],cp.map(c=>[fmt(c.epoch),fmt(c.step),map?pct(c.map50):time(c.elapsed_s)])):'<p class="muted">No checkpoint events</p>')+(estimate?title("OI-20 projection")+details(estimate):"")+'</section></div>';
 }
 $("content").innerHTML=body;
 charts.forEach(plot);
}
window.addEventListener("resize",()=>charts.forEach(plot));
refresh();setInterval(()=>{if(!paused&&!document.hidden)refresh()},3000);
