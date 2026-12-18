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
const tabs=["Training","GPU","Kernels","Run details","Metrics","Controls"];
const tabKeys=["","gpu","kernels","details","metrics","controls"];
const query=()=>new URLSearchParams(tab?{run:selected,tab:tabKeys[tab]}:{run:selected});
let runs=[], selected=new URLSearchParams(location.search).get("run")||"",tab=Math.max(0,tabKeys.indexOf(new URLSearchParams(location.search).get("tab"))),paused=false,busy=false,cache={},charts=[],step="",device="",epoch="",lastView="";
const events=name=>cache[name]?.events||[];
function endStatus(value,schema=1){
 if(schema===2&&!['completed','failed','interrupted'].includes(value))return "Unknown status";
 let status=typeof value==="string"?value.trim().toLowerCase():value;
 if(typeof status==="string"&&/^-?\d+$/.test(status))status=Number(status);
 if(status==null||[0,"passed","success","completed"].includes(status))return "Completed";
 // SIGINT and SIGTERM appear as negative subprocess codes or 128 + signal.
 if(["interrupted","cancelled","canceled","aborted","sigint","sigterm",130,143,-2,-15].includes(status))return "Interrupted";
 if(["failed","failure","error"].includes(status)||Number.isInteger(status))return "Failed";
 return "Unknown status";
}
function runStatus(metrics,now=Date.now()){
 const run=metrics.find(m=>m.kind==="run");
 const schema=run&&"schema" in run?run.schema:1;
 if(schema!==1&&schema!==2)return "Unsupported schema";
 const end=metrics.findLast(m=>m.kind==="end");
 if(end){
  if(schema===2&&(end!==metrics.at(-1)||metrics.find(m=>m.kind==="end")!==end))return "Invalid end";
  return endStatus(end.status,schema);
 }
 if(!metrics.length)return "Capture";
 // Older standalone detection evaluations wrote just a run and a test result.
 const last=metrics.at(-1);
 if(schema===1&&metrics.length===2&&metrics[0].kind==="run"&&last.kind==="metric"&&last.split==="test"&&Number.isFinite(last.map50))return "Completed";
 const timestamp=Date.parse(last.timestamp);
 if(!Number.isFinite(timestamp))return "No end event";
 return now-timestamp<30000?"In progress":"Possibly interrupted";
}
function runLabel(id){
 const suffix=id.match(/-([a-f0-9]{8})(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i);
 return suffix?esc(id.slice(0,suffix.index))+'<span class="uuid">'+esc(suffix[0])+'</span>':esc(id);
}
function historyList(){
 const filter=$("filter").value.toLowerCase();
 $("count").textContent=runs.length;
 $("runs").innerHTML=runs.map(r=>{
  const status=r.end_status==null?"":endStatus(r.end_status,r.schema);
  const flag=status&&status!=="Completed"?status:r.issue?"Schema warning":"";
  if(!(r.id+" "+flag+" "+(r.role||"")).toLowerCase().includes(filter))return "";
  const labels=[flag?'<span class="'+(flag==="Failed"?"failed":"warn")+'">'+flag+'</span>':"",r.role==="control"?"Control":"",r.files["metrics.jsonl"]?'<span class="available">Metrics</span>':"",r.files["gpu.jsonl"]||r.files["telemetry.jsonl"]?"GPU":"",r.files["trace.jsonl"]?"Trace":""];
  return '<button class="'+(r.id===selected?"active":"")+'" data-run="'+esc(r.id)+'" title="'+esc(r.id)+'">'+runLabel(r.id)+'<small>'+labels.filter(Boolean).join(" · ")+'</small></button>';
 }).join("")||'<p class="muted">No matching runs</p>';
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
  const target=runs.find(r=>r.id===pick)?.control_for;
  const version=JSON.stringify(runs.filter(r=>r.id===pick||r.control_for===pick||r.id===target))+runStatus(events("metrics.jsonl"));
  if(lastView!==version){
   const scrolls=Array.from($("content").querySelectorAll(".scroll"),el=>[el.scrollTop,el.scrollLeft]);
   lastView=version;render();
   $("content").querySelectorAll(".scroll").forEach((el,i)=>{if(scrolls[i])[el.scrollTop,el.scrollLeft]=scrolls[i]});
  }
  $("status").textContent=paused?"Paused":"Live · 3s";
  $("status").className=paused?"":"on";
 }catch(e){$("status").textContent="Reconnecting";$("status").className="";console.error(e)}
 finally{busy=false}
}
$("runs").onclick=e=>{
 const b=e.target.closest("button");if(!b||selected===b.dataset.run)return;
 metricKey=metricSource=metricRecord="";selected=b.dataset.run;history.replaceState(null,'','?'+query());cache={};step=device=epoch="";historyList();lastView="";
 $("content").textContent="Loading…";$("heading").textContent=selected;
 const load=()=>busy?setTimeout(load,100):refresh();load();
};
$("filter").oninput=historyList;
$("pause").onclick=()=>{paused=!paused;$("pause").textContent=paused?"Resume":"Pause updates";$("status").textContent=paused?"Paused":"Live";$("status").className=paused?"":"on";if(!paused)refresh()};
$("tabs").onclick=e=>{if(e.target.dataset.tab!==undefined){tab=Number(e.target.dataset.tab);history.replaceState(null,"","?"+query());render()}};
$("content").onchange=e=>{if(e.target.id==="metricKey")metricKey=e.target.value;if(e.target.id==="metricSource")metricSource=e.target.value;if(e.target.id==="metricRecord")metricRecord=e.target.value;if(e.target.id==="step")step=e.target.value;if(e.target.id==="device")device=e.target.value;if(e.target.id==="epoch")epoch=e.target.value;render()};
function chart(label,x,series,names,unit="",digits=2,asTime=false,axis="Epoch"){
 const index=charts.push({x,series,names,unit,digits,asTime,axis})-1;
 const last=series.map(a=>a.findLast(Number.isFinite));
 return '<section><h2>'+label+'</h2><div class="big">'+fmt(last[0],digits)+'<small>'+unit+'</small></div><div class="legend">'+names.map((n,i)=>'<span><i style="background:'+colors[i]+'"></i>'+n+(series.length>1?' '+fmt(last[i],digits)+unit:"")+'</span>').join("")+'</div><svg tabindex="0" role="img" aria-label="'+label+', use left and right arrows for values" class="plot" height="164" id="plot'+index+'"></svg></section>';
}
function plot({x,series,names,unit,digits,asTime,axis},i){
 const el=$("plot"+i);if(!el)return;
 const vals=series.flat().filter(Number.isFinite),w=el.clientWidth,l=46,r=w-12,b=132,t=10;
 if(!vals.length){el.innerHTML='<text x="0" y="75">No samples available</text>';return}
 let min=Math.min(...vals),max=Math.max(...vals),pad=(max-min)*.12||max*.15||1;
 min=Math.max(0,min-pad);max+=pad;
 if(unit==="%"){max=Math.min(max,100);if(min===max)min=0}
 const X=v=>x.length===1?(l+r)/2:l+(v-x[0])/(x.at(-1)-x[0]||1)*(r-l);
 const Y=v=>b-(v-min)/(max-min||1)*(b-t);
 const lab=v=>asTime?new Date(v).toLocaleTimeString("en-GB"):axis+" "+v;
 const stride=x.length>1?x.slice(1).map((v,j)=>v-x[j]).sort((a,b)=>a-b)[Math.floor((x.length-1)/2)]:1;
 let html="";
 for(let n=0;n<4;n++){
  const v=min+(max-min)*n/3, y=Y(v);
  html+='<path d="M'+l+' '+y+'H'+r+'" stroke="#333940"/><text x="'+(l-7)+'" y="'+(y+4)+'" text-anchor="end">'+(v>=1000?fmt(v/1000,1)+'k':fmt(v,v<.01?6:v<1?3:1))+'</text>';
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
function training(metrics,estimate,status){
 const rows=metrics.filter(m=>m.kind==="metric").map(m=>({
  ...m,samples_per_s:m.samples_per_s??(m.elapsed_s>0?m.samples/m.elapsed_s:null)
 }));
 if(!rows.length)return status==="In progress"?
  empty("Waiting for metrics","Charts appear when the first training or validation split finishes."):
  empty("No training metrics","Check Metrics for benchmark results or Run details for the run configuration.");
 const detector=rows.some(m=>Number.isFinite(m.map50))||metrics.some(m=>m.config?.model==="quality-grid");
 const epochs=[...new Set(rows.map(m=>m.epoch))].sort((a,b)=>a-b);
 const vals=rows.filter(m=>m.split==="val"||m.split==="validation");
 const tr=rows.filter(m=>m.split==="train");
 if(detector&&tr.length&&tr.every(m=>typeof m.traced==="boolean")){
  const x=tr.map(m=>m.step);
  const byStep=(name,key,scale,unit,digits)=>chart(name,x,[tr.map(m=>m[key]*scale)],["Train"],unit,digits,false,"Step");
  const count=tr.filter(m=>m.traced).length;
  return note("Profiling window · "+(tr.length-count)+" warmup steps · "+count+" traced steps. Timings include profiling overhead.")+
   '<div class="grid">'+byStep("Detection loss","loss",1,"",4)+byStep("Step wall time","elapsed_s",1000," ms",2)+byStep("Throughput","samples_per_s",1," img/s",1)+'</div>'+
   '<section>'+title("Step history")+table(["Step","Phase","Loss","Images/s","Wall"],tr.slice().reverse().map(m=>[fmt(m.step),m.traced?"Trace":"Warmup",fmt(m.loss,4),fmt(m.samples_per_s,1),time(m.elapsed_s)]))+'</section>';
 }
 const test=rows.find(m=>m.split==="test");
 if(detector&&test&&!tr.length&&!vals.length){
  const scores=Object.entries(test.ap50||{}).sort((a,b)=>(b[1]??-1)-(a[1]??-1));
  return note("<strong>Test mAP50 "+fmt(100*test.map50,2)+"%</strong> &nbsp; · &nbsp; Precision "+pct(test.precision)+" &nbsp; · &nbsp; Recall "+pct(test.recall)+" at score ≥ "+fmt(test.score_threshold))+
   '<section>'+title("Test AP50 by class")+table(["Class","AP50"],scores.map(([key,v])=>[esc(key),pct(v)]))+'</section>';
 }
 const line=(list,key,scale)=>epochs.map(e=>{const v=list.find(m=>m.epoch===e)?.[key];return Number.isFinite(v)?v*scale:null});
 const panel=(name,key,unit,digits,scale=1)=>chart(name,epochs,[line(tr,key,scale),line(vals,key,scale)],["Train","Validation"],unit,digits);
 const series=(name,list,keys,labels,unit,digits,scale=1)=>chart(name,list.map(m=>m.epoch),keys.map(key=>list.map(m=>Number.isFinite(m[key])?m[key]*scale:null)),labels,unit,digits);
 let body="";
 if(detector){
  const valid=vals.at(-1);
  const phase=vals.filter(v=>v.size===valid?.size&&v.epoch>0);
  const best=phase.length?Math.max(...phase.map(v=>v.map50)):valid?.map50;
  if(valid&&inferenceSpeed(valid)!==null)body+=note("<strong>Validation inference "+fmt(inferenceSpeed(valid),1)+" img/s</strong> &nbsp; · &nbsp; End-to-end validation "+fmt(valid.samples_per_s,1)+" img/s including decoding and scoring");
  if(valid)body+=note("<strong>Best validation mAP50"+(valid.size?" at "+fmt(valid.size)+"px":"")+" &nbsp; "+fmt(100*best,2)+"%</strong> &nbsp; · &nbsp; Latest "+fmt(100*valid.map50,2)+"% at epoch "+fmt(valid.epoch)+" &nbsp; · &nbsp; Precision "+pct(valid.precision)+" &nbsp; · &nbsp; Recall "+pct(valid.recall)+" at score ≥ "+fmt(valid.score_threshold));
  for(const bestPoint of events("diagnostics.jsonl")){
   const saved=vals.find(v=>v.epoch===bestPoint.epoch&&v.map50===bestPoint.map50);
   if(!saved||bestPoint.kind!=="validation"||!bestPoint.at_one_fp)continue;
   body+=note("Saved validation checkpoint · Epoch "+fmt(bestPoint.epoch)+(saved.size?" · "+fmt(saved.size)+"px":"")+" · mAP50 "+fmt(bestPoint.map50*100,2)+"%"+" &nbsp; · &nbsp; Small AP50 "+fmt(bestPoint.small_map50*100,2)+"% &nbsp; · &nbsp; Small recall at 1 FP/image "+fmt(bestPoint.at_one_fp.small_recall*100,2)+"% &nbsp; · &nbsp; FP at 15% recall "+fmt(bestPoint.at_recall15?.fp,0));
  }
  body+='<div class="grid">'+series("Detection loss",tr,["loss"],["Train"],"",4)+series("Validation mAP50",vals,["map50"],["All classes"],"%",2,100)+series("Throughput",tr,["samples_per_s"],["Train"]," img/s",1)+'</div>';
 }else{
  body='<div class="grid">'+panel("Cross-entropy loss","loss","",4)+panel("Accuracy","accuracy","%",2,100)+panel("Throughput","samples_per_s"," img/s",1)+'</div>';
 }
 if(estimate)body+=note('<strong>OI-20 estimate · 25 epochs</strong> &nbsp; '+time(estimate.full_s)+' including checkpoints &nbsp; · &nbsp; '+time(estimate.full_with_optional_test_s)+' including final test &nbsp; · &nbsp; Pilot projection'+(estimate.full_range_s?' ('+estimate.full_range_s.map(time).join(' – ')+')':''));
 const hasSize=tr.some(m=>m.size);
 const selectedEpoch=vals.find(v=>String(v.epoch)===epoch)||vals.at(-1);
 const acc=Object.entries((detector?selectedEpoch?.ap50:selectedEpoch?.class_accuracy)||{}).sort((a,b)=>(b[1]??-1)-(a[1]??-1));
 body+='<div class="grid two"><section>'+title("Epoch history",'<small>Latest first</small>')+table(["Epoch","Split","Loss",detector?"mAP50":"Accuracy","Images/s","Inference img/s",detector?"Staging":"Load","Wall",...(hasSize?["Size"]:[])],rows.slice().reverse().map(m=>[fmt(m.epoch),esc(m.split),fmt(m.loss,4),pct(detector?m.map50:m.accuracy),fmt(m.samples_per_s,1),fmt(inferenceSpeed(m),1),time(detector?m.stage_s:m.load_s),time(m.elapsed_s),...(hasSize?[fmt(m.size)]:[])]))+'</section><section>'+title("Validation by class",options("epoch","Epoch",vals.map(v=>[v.epoch,v.epoch]),selectedEpoch?.epoch));
 body+=acc.length?table(["Class",detector?"AP50":"Recall",""],acc.map(([key,v])=>[esc(key),pct(v),'<div style="background:#303641;min-width:55px;width:7vw"><div style="height:5px;width:'+Math.min(100,Math.max(0,Number(v)*100||0))+'%;background:var(--blue)"></div></div>'])):empty("No validation data","Per-class scores appear after validation.");
 return body+'</section></div>';
}
let metricKey=new URLSearchParams(location.search).get("metric")||"",metricSource=new URLSearchParams(location.search).get("source")||"",metricRecord="";
function inferenceSpeed(m){const duration=Array.isArray(m.inference_s)?m.inference_s.reduce((s,t)=>s+t,0):m.inference_s;return Number.isFinite(m.samples)&&duration>0?m.samples/duration:null}
const fieldNames={inference_per_s:"Inference (images/s)",loss:"Loss",lr:"Learning rate",samples_per_s:"Throughput (images/s)",elapsed_s:"Elapsed (s)",stage_s:"Staging (s)",load_s:"Loading (s)",recapture_s:"Recapture (s)",map50:"mAP50",precision:"Precision",recall:"Recall",fp:"False positives",fp_per_image:"FP / image",small_map50:"Small AP50",small_recall:"Small recall",true_positives:"True positives",accuracy:"Accuracy",ground_truths:"Ground truths",ap50:"AP50"};
const fieldLabel=k=>k.split(".").map(p=>fieldNames[p]||p.replaceAll("_"," ")).join(" / ");
const asNumber=v=>Number.isFinite(v)?(v!==0&&Math.abs(v)<1e-6?v.toExponential(3):fmt(v,Math.abs(v)>=100?1:Math.abs(v)>=1?4:8)):"—";
function numericFields(event){
 const fields=new Map();
 function add(obj,path=""){
  for(const [k,v] of Object.entries(obj)){
   const key=path?path+"."+k:k;
   if(Number.isFinite(v))fields.set(key,v);
   else if(Array.isArray(v)&&v.length&&v.every(Number.isFinite)){
    fields.set(key+".mean",v.reduce((sum,n)=>sum+n,0)/v.length);
    fields.set(key+".max",v.reduce((m,n)=>Math.max(n,m),-Infinity));
   }else if(v&&typeof v==="object")add(v,key);
  }
 }
 add(event);
 if(Number.isFinite(event.samples)&&event.elapsed_s>0&&!fields.has("samples_per_s"))fields.set("samples_per_s",event.samples/event.elapsed_s);
 const speed=inferenceSpeed(event);if(speed!==null)fields.set("inference_per_s",speed);
 if(Number.isFinite(event.detections)&&Number.isFinite(event.true_positives)){
  const fp=event.detections-event.true_positives;
  fields.set("fp",fp);
  if(event.samples>0)fields.set("fp_per_image",fp/event.samples);
 }
 return fields;
}
function metricExplorer(metrics,diagnostics){
 const rows=[...metrics,...diagnostics].map((e,i)=>({
  e,i,name:i>=metrics.length?"Diagnostics":e.split||e.kind||"Other",v:numericFields(e)
 })).filter(r=>r.v.size);
 if(!rows.length)return empty("No metrics recorded","This run has no numeric events yet. Select a run marked Metrics, or check GPU and Kernels for standalone captures.");
 const groups=[...new Set(rows.map(r=>r.name))];
 if(!groups.includes(metricSource))metricSource="";
 const chosen=rows.filter(r=>!metricSource||r.name===metricSource);
 const available=new Set(chosen.flatMap(r=>[...r.v.keys()]));
 const priority=["samples_per_s","inference_per_s","map50","loss","accuracy","lr","precision","recall","fp","fp_per_image","elapsed_s","stage_s","recapture_s","step","epoch"];
 const keys=[...priority.filter(k=>available.has(k)),...[...available].filter(k=>!priority.includes(k)).sort()];
 const field=available.has(metricKey)?metricKey:available.has("samples_per_s")?"samples_per_s":keys[0];
 const values=chosen.filter(r=>r.v.has(field));
 const units=[...new Set(values.map(r=>r.name))];
 const rank=g=>["train","val","validation","test","checkpoint"].indexOf(g);
 units.sort((a,b)=>(rank(a)<0?99:rank(a))-(rank(b)<0?99:rank(b)));
 const axis=values.every(r=>Number.isFinite(r.e.epoch))&&new Set(values.map(r=>r.e.epoch)).size>1?"epoch":values.every(r=>Number.isFinite(r.e.step))?"step":"event";
 const coord=r=>axis==="event"?r.i+1:r.e[axis];
 const x=[...new Set(values.map(coord))].sort((a,b)=>a-b);
 const plottable=units.filter(g=>!(g==="checkpoint"&&units.includes("val"))&&!(g==="Diagnostics"&&units.includes("val"))).slice(0,3);
 const points=plottable.map(group=>{
  const series=new Map(values.filter(r=>r.name===group).map(r=>[coord(r),r.v.get(field)]));
  return x.map(k=>series.get(k)??null);
 });
 const isRate=/^(accuracy|map50|small_map50|precision|recall|ap50\.|class_accuracy\.)/.test(field);
 const number=v=>isRate&&Number.isFinite(v)?fmt(100*v,3)+"%":asNumber(v);
 const best=values.reduce((a,b)=>a.v.get(field)>b.v.get(field)?a:b);
 const low=values.reduce((a,b)=>a.v.get(field)<b.v.get(field)?a:b);
 const controls='<div class="row metric-controls">'+options("metricSource","Events",[["","All events"],...groups.map(g=>[g,g])],metricSource)+options("metricKey","Metric · "+keys.length,keys.map(k=>[k,fieldLabel(k)]),field)+'</div>';
 const visual=chart(esc(fieldLabel(field)),x,points.map(a=>a.map(v=>v===null?null:v*(isRate?100:1))),plottable.map(esc),isRate?"%":"",isRate?2:field.endsWith("_per_s")?1:6,false,axis[0].toUpperCase()+axis.slice(1));
 const selectedRows=values.slice().reverse().map(r=>[fmt(r.e.epoch),fmt(r.e.step),esc(r.name),number(r.v.get(field))]);
 const stats='<small>Min '+number(low.v.get(field))+' &nbsp; · &nbsp; Max '+number(best.v.get(field))+'</small>';
 const records=chosen.slice().reverse();
 const event=records.find(r=>String(r.i)===metricRecord)||records[0];
 const labels=records.map(r=>[r.i,r.name+" · "+(r.e.epoch!==undefined?"epoch "+r.e.epoch+" · ":"")+"step "+(r.e.step??"—")]);
 const detail=table(["Metric","Recorded value"],[...event.v].map(([k,v])=>[esc(fieldLabel(k)),esc(v)]));
 const scalar=keys.filter(k=>k!=="step"&&k!=="epoch"&&!k.includes("."));
 const columns=["Epoch","Step","Event",...scalar.map(k=>esc(fieldLabel(k)))];
 const history=records.map(r=>[fmt(r.e.epoch),fmt(r.e.step),esc(r.name),...scalar.map(k=>asNumber(r.v.get(k)))]);
 return controls+'<div class="grid two metric-explorer">'+visual+'<section>'+title("Selected values",stats)+table(["Epoch","Step","Event","Value"],selectedRows)+'</section></div>'+
 '<section class="event-table">'+title("All numeric metrics",'<small>Raw units · newest first · scroll for more columns</small>')+table(columns,history)+'</section>'+
 '<section class="event-table">'+title("Inspect event",options("metricRecord","Record",labels,event.i))+detail+'<details><summary>Original JSON including every array value</summary><pre>'+esc(JSON.stringify(event.e,null,2))+'</pre></details></section>'+
 note("Throughput is derived from samples and elapsed time when absent. False positives are detections minus true positives. Arrays show their mean and maximum, with every sample in the original event. Checkpoint and validation scores at the same epoch share one chart point.");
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
function details(obj){
 const value=v=>v&&typeof v==="object"?JSON.stringify(v):v;
 return '<dl>'+Object.entries(obj).map(([k,v])=>'<dt>'+esc(k.replaceAll("_"," "))+'</dt><dd>'+esc(value(v))+'</dd>').join("")+'</dl>';
}
function provenance(run,raw){
 const fw=run.framework||{},compiler=run.compiler,hw=run.hardware||{};
 const repos=Object.entries(run.repos||{}).map(([name,r])=>[esc(name),'<code>'+esc(r.commit)+'</code>',r.dirty==null?"—":r.dirty?"Dirty":"Clean"]);
 const deviceRows=(hw.gpus||[]).map(g=>[esc(g.index),esc(g.name),esc(g.uuid),fmt(g.vram_mib)]);
 const {gpus,...system}=hw;
 if(system.os&&typeof system.os==="object"){
  const {name,kernel,wsl}=system.os;
  Object.assign(system,{os:name,kernel,wsl});
 }
 const identity={schema:run.schema??"Legacy",role:run.role,run_id:run.run_id,seed:run.seed};
 if(raw?.run_id&&raw.run_id!==selected)identity.recorded_id=raw.run_id;
 if(run.resumed_from)identity.resumed_from=run.resumed_from;
 if(run.binary_sha256)identity.binary_sha256=run.binary_sha256;
 if(run.role==="control")Object.assign(identity,{control_for:run.control_for,source_sha256:run.source_sha256,traced:run.traced});
 const dataset=typeof run.dataset==="object"&&run.dataset?run.dataset:{name:run.dataset};
 return '<div class="grid two"><section>'+title("Run identity")+details(identity)+title("Dataset")+details(dataset)+'</section><section>'+title("Framework")+details(fw)+
  title("Compiler",compiler?'<small class="'+(compiler.verified?"available":"warn")+'">'+(compiler.verified?"Binary verified":"Unverified")+'</small>':"")+
  (compiler?details(compiler):'<p class="muted">No compiler recorded</p>')+'</section></div>'+
  '<section class="provenance">'+title("Repository revisions")+(repos.length?table(["Repository","Commit","Tree"],repos):'<p class="muted">No revisions recorded</p>')+'</section>'+
  '<section class="provenance">'+title("Hardware")+details(system)+(deviceRows.length?table(["GPU","Name","UUID","VRAM (MiB)"],deviceRows):"")+'</section>';
}
function controlsView(entry,linked,metrics){
 const link=id=>'<a title="'+esc(id)+'" aria-label="'+esc(id)+'" href="?'+esc(new URLSearchParams({run:id,tab:"controls"}))+'">'+runLabel(id)+'</a>';
 if(entry?.role==="control"){
  const target=entry.control_for;
  const parent=runs.some(r=>r.id===target)?link(target):esc(target)+" (not found)";
  const points=metrics.filter(m=>m.kind==="point"&&m.phase!=="check");
  return note("Control for "+parent)+(entry.excluded?note("Excluded · "+esc(entry.excluded),true):"")+
   '<section>'+title("Control timings",'<small>Raw windows · ns</small>')+(points.length?table(["Case","Phase","Step","Rep","Pair","Order","Iterations","Elapsed","Call","Load"],points.map(m=>[esc(m.case),esc(m.phase),...[m.step,m.repetition,m.pair,m.position,m.iterations,m.elapsed_ns,m.call_ns,m.load_ns].map(n=>fmt(n,0))])):'<p class="muted">No timings recorded</p>')+'</section>';
 }
 if(!linked.length)return empty("No linked controls","Import an untraced timing run with this directory ID as its control_for target.");
 const matched=linked.filter(r=>r.comparison);
 const rows=matched.flatMap(r=>r.comparison.map(c=>[esc(c.case),c.field==="call_ns"?"Call":"Elapsed",fmt(c.iterations),fmt(c.count),fmt(c.target_ns/1000,3),fmt(c.control_ns/1000,3),fmt(c.overhead_pct,2)+"%",link(r.id)]));
 const list=linked.map(r=>[link(r.id),esc(r.end_status??"No end"),r.excluded?'<span class="warn">'+esc(r.excluded)+'</span>':'<span class="available">Matched</span>']);
 return '<section class="linked">'+title("Linked controls",'<small>'+matched.length+' of '+linked.length+' matched</small>')+table(["Run","Outcome","Comparison"],list)+'</section>'+
  (rows.length?'<section class="provenance">'+title("Steady windows",'<small>Median duration · µs</small>')+table(["Case","Scope","Iterations","Pairs","Target","Control","Overhead","Control run"],rows)+'</section>'+note("Overhead is the median of 100 × (target / control − 1) across matched windows. Warmup and compilation are excluded. Open a control to inspect individual timings."):note("No comparable windows. Excluded runs remain available for inspection."));
}
function render(){
 charts=[];$("tip").hidden=true;
 if(!selected){
  $("heading").innerHTML="<h1>Experiment runs</h1>";$("tabs").innerHTML="";
  $("content").innerHTML=empty("Waiting for your first run","Start training with a run directory inside the watched folder. Spark will pick up metrics.jsonl, gpu.jsonl or trace.jsonl as soon as it appears.");
  return;
 }
 const metrics=events("metrics.jsonl"),info=cache["metrics.jsonl"]||{},raw=metrics.find(m=>m.kind==="run");
 const unsupported=info.unsupported||(raw&&"schema" in raw&&![1,2].includes(raw.schema));
 const invalid=unsupported||info.issues?.length,run=invalid?{}:info.header||raw||{};
 const end=metrics.findLast(m=>m.kind==="end"),cfg=run.config||{},estimate=metrics.find(m=>m.kind==="estimate"),latest=metrics.findLast(m=>m.epoch!=null||m.step!=null);
 const entry=runs.find(r=>r.id===selected),linked=runs.filter(r=>r.control_for===selected);
 let status=runStatus(metrics);
 if(unsupported)status="Unsupported schema";
 else if(invalid&&status==="Completed")status="Invalid run";
 const badge=status==="Completed"?"":status==="Failed"?"failed":"wait";
 const current=metrics.filter(m=>m.kind==="metric").at(-1);
 const size=current?.image_size??current?.size??cfg.image_size??cfg.size,batch=current?.batch_size??current?.batch??cfg.batch_size??cfg.batch;
 const lr=metrics.filter(m=>m.split==="train").at(-1)?.lr??(cfg.schedule?null:cfg.lr);
 const outcome=status==="Possibly interrupted"?"No end event or updates in the last 30 seconds":end&&status!=="Completed"?end.reason||"End status: "+(end.status??"missing"):null;
 const fw=run.framework,framework=[fw?.name,fw?.version,fw?.mode,fw?.compile_mode].filter(Boolean).join(" ");
 const dataset=run.schema===2?run.dataset?.name:run.dataset?.name??run.dataset??cfg.dataset;
 const meta=[cfg.model,size?size+" × "+size:null,cfg.precision,batch?"Batch "+batch:null,framework||cfg.mode,latest?.epoch!=null?"Epoch "+latest.epoch+(run.epochs?" / "+run.epochs:""):null,latest?.step!=null?"Step "+latest.step:null,Number.isFinite(lr)?"LR "+fmt(lr,8):null,Number.isFinite(end?.elapsed_s)?time(end.elapsed_s):null,outcome];
 $("heading").innerHTML='<h3>'+esc([run.role,dataset].filter(Boolean).join(" · ")||"Local run")+'</h3><div class="row"><h1 title="'+esc(selected)+'">'+runLabel(selected)+'</h1><span class="badge '+badge+'">'+status+'</span></div><p>'+(unsupported?"":meta.filter(Boolean).map(esc).join(" &nbsp; · &nbsp; "))+'</p>';
 $("tabs").innerHTML=[0,4,1,2,5,3].map(i=>'<button data-tab="'+i+'" class="'+(tab===i?"active":"")+'">'+tabs[i]+(i===5&&linked.length?" · "+linked.length:"")+'</button>').join("");
 const skipped=Object.values(cache).reduce((a,c)=>a+c.skipped,0);
 let body=skipped?note(skipped+" malformed records skipped",true):"";
 if(invalid)body+=note((info.issues||["Unsupported schema: "+raw.schema]).slice(0,5).map(esc).join(" · "),true);
 if(invalid&&[0,3,4].includes(tab))body+='<section class="event-table">'+title("Raw metrics events")+'<pre>'+esc(metrics.map(m=>JSON.stringify(m)).join("\n"))+'</pre></section>';
 else if(tab===0)body+=training(metrics,estimate,status);
 else if(tab===4)body+=metricExplorer(metrics,events("diagnostics.jsonl"));
 if(tab===5)body+=controlsView(entry,linked,metrics);
 if(tab===1)body+=gpu(cache["gpu.jsonl"]?.events||events("telemetry.jsonl"),run.timestamp,end?.timestamp);
 if(tab===2)body+=kernels(events("trace.jsonl"));
 if(tab===3&&!invalid){
  if(raw)body+=provenance(run,raw);
  const cp=metrics.filter(m=>m.kind==="checkpoint");
  const map=cp.some(c=>Number.isFinite(c.map50));
  body+='<div class="grid two"><section>'+title("Configuration")+details(cfg)+'</section><section>'+title("Lifecycle")+details({started:run.timestamp,ended:end?.timestamp,status:end?.status,exit_code:end?.exit_code,signal:end?.signal,reason:end?.reason,resumed_epoch:run.epoch??run.resumed_epoch,starting_step:run.step,startup:time(run.startup_s),elapsed:time(end?.elapsed_s)})+title("Checkpoints")+(cp.length?table(["Epoch","Step",map?"mAP50":"Save time"],cp.map(c=>[fmt(c.epoch),fmt(c.step),map?pct(c.map50):time(c.elapsed_s)])):'<p class="muted">No checkpoint events</p>')+(estimate?title("OI-20 projection")+details(estimate):"")+'</section></div>';
 }
 $("content").innerHTML=body;
 charts.forEach(plot);
}
window.addEventListener("resize",()=>charts.forEach(plot));
refresh();setInterval(()=>{if(!paused&&!document.hidden)refresh()},3000);

// Poll the actual served assets. A live data refresh alone cannot replace
// JavaScript that a tab loaded before the local server was upgraded.
if(document.currentScript){
 let previousAssets;
 async function checkAssets(){
  if(paused||document.hidden)return;
  try{
   const assets=await Promise.all(["/","/app.js","/style.css"].map(async path=>{
    const response=await fetch(path,{cache:"no-store"});
    if(!response.ok)throw Error(response.status);
    return response.text();
   }));
   if(previousAssets&&assets.some((body,i)=>body!==previousAssets[i])){
    const url=new URL(location.href);
    if(selected)url.searchParams.set("run",selected);
    if(tab)url.searchParams.set("tab",tabKeys[tab]);
    if(metricKey)url.searchParams.set("metric",metricKey);
    if(metricSource)url.searchParams.set("source",metricSource);
    if(url.href===location.href)location.reload();else location.replace(url.href);
   }
   previousAssets=assets;
  }catch{ /* The local server may be restarting. Retry on the next poll. */ }
 }
 checkAssets();
 setInterval(checkAssets,15000);
 document.addEventListener("visibilitychange",()=>{if(!document.hidden&&!paused){checkAssets();refresh()}});
}
