"use strict";
const $=id=>document.getElementById(id);
const esc=v=>String(v??"—").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const fmt=(n,d=2)=>Number.isFinite(n)?n.toLocaleString("en-US",{maximumFractionDigits:d}):"—";
const pct=n=>Number.isFinite(n)?fmt(n*100,1)+"%":"—";
const time=n=>!Number.isFinite(n)?"—":n<1?fmt(n*1000,1)+" ms":n<180?fmt(n,2)+" s":fmt(n/60,1)+" min";
const compact=n=>!Number.isFinite(n)?"—":Math.abs(n)>=1e6?fmt(n/1e6,1)+"M":Math.abs(n)>=1e3?fmt(n/1e3,1)+"k":fmt(n,Math.abs(n)<1?3:1);
const minus=s=>String(s).replace(/^-/,"−");
const median=a=>{const s=a.filter(Number.isFinite).sort((x,y)=>x-y);return s.length?(s[(s.length-1)>>1]+s[s.length>>1])/2:NaN};
const pctl=(a,p)=>{const s=a.filter(Number.isFinite).sort((x,y)=>x-y);return s.length?s[Math.min(s.length-1,Math.max(0,Math.ceil(p*s.length)-1))]:NaN};

// Components. Every view is built from these, styled only through tokens in style.css.
const empty=(title,text,action="")=>'<div class="empty"><h2>'+esc(title)+'</h2><p>'+esc(text)+'</p>'+action+'</div>';
const note=(s,tone=false)=>'<div class="notice '+(tone===true?"n-warn":tone?"n-"+tone:"")+'">'+s+'</div>';
const table=(cols,rows,cls="")=>{
 const c=cols.map((col,i)=>Array.isArray(col)?col:[col,i?"n":""]);
 return '<div class="scroll"><table class="tbl '+cls+'"><thead><tr>'+c.map(([l,k])=>'<th class="'+k+'">'+l+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr'+(r.cls?' class="'+r.cls+'"':'')+'>'+r.map((v,i)=>'<td class="'+(c[i]?.[1]||"")+'">'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
};
const title=(label,extra="")=>'<div class="ph"><h2>'+label+'</h2>'+extra+'</div>';
const panel=(body,cls="")=>'<section class="panel '+cls+'">'+body+'</section>';
const options=(id,label,pairs,value)=>'<label class="field">'+label+' <select id="'+id+'">'+pairs.map(([v,n])=>'<option value="'+esc(v)+'" '+(String(v)===String(value)?'selected':'')+'>'+esc(n)+'</option>').join("")+'</select></label>';
const bar=(f,cls="")=>'<span class="bar '+cls+'"><i style="width:'+(Math.max(0,Math.min(1,f||0))*100).toFixed(1)+'%"></i></span>';
const delta=(v,unit,better="up",d=2)=>{
 if(!Number.isFinite(v))return "—";
 if(Math.abs(v)<.5*10**-d)return '<span class="delta">0'+unit+'</span>';
 return '<span class="delta '+((better==="up")===(v>0)?"good":"bad")+'">'+(v>0?"+":"−")+fmt(Math.abs(v),d)+unit+'</span>';
};
const TONE={"Completed":"ok","In progress":"info","Failed":"bad","Capture":"muted"};
const GLYPH={ok:"✓",bad:"×",info:"●",muted:"",warn:"!"};
const badge=status=>{const t=TONE[status]||"warn";return '<span class="status s-'+t+'"><i aria-hidden="true">'+GLYPH[t]+'</i>'+esc(status)+'</span>'};
const facts=pairs=>'<dl class="facts">'+pairs.filter(([,v])=>v!=null&&v!=="").map(([k,v])=>'<div><dt>'+k+'</dt><dd>'+v+'</dd></div>').join("")+'</dl>';
const key=items=>'<div class="key">'+items.map(([n,role])=>'<span><i class="k-'+role+'"></i>'+n+'</span>').join("")+'</div>';

const tabs=["Training","GPU","Kernels","Run details","Metrics","Controls"];
const tabKeys=["","gpu","kernels","details","metrics","controls"];
const params=()=>new URLSearchParams(location.search);
// A run opened from a job keeps job=ID in its links until another run is chosen.
const query=()=>{const q=new URLSearchParams();if(jobParam)q.set("job",jobParam);q.set("run",selected);if(tab)q.set("tab",tabKeys[tab]);if(baseParam)q.set("base",baseParam);return q};
// The Jobs view (?jobs or ?jobs=ID) is a separate page: it never loads /api/runs and never polls.
const jobsMode=params().has("jobs");
let runs=[], selected=params().get("run")||"",tab=Math.max(0,tabKeys.indexOf(params().get("tab"))),baseParam=params().get("base")||"",jobParam=params().get("job")||"",paused=false,timing=false,busy=false,cache={},charts=[],step="",device="",epoch="",lastView="";
let baseCache={},candidates=null,sort={key:"time",dir:-1},facets={status:"",framework:"",dataset:"",capture:""},openGroups=new Set(),picked=new Set(),expandedOps=new Set();
const events=name=>cache[name]?.events||[];
const baseEvents=name=>baseCache[name]?.events||[];

// Theme: light by default, remembered per browser.
let theme="light";
try{theme=localStorage.getItem("spark-theme")||"light"}catch{}
function applyTheme(){
 document.documentElement.dataset.theme=theme;
 const b=$("theme");if(b){b.textContent=theme==="light"?"Dark theme":"Light theme"}
}
applyTheme();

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
// The same rules as runStatus, from the server's per-run summary.
function entryStatus(r,now=Date.now()){
 if(!r.files["metrics.jsonl"])return "Capture";
 if(r.has_end){const s=endStatus(r.end_status,r.schema||1);return r.issue&&s==="Completed"?"Schema warning":s}
 if(r.issue)return "Schema warning";
 if(r.standalone)return "Completed";
 const t=Date.parse(r.last);
 if(!Number.isFinite(t))return r.last===undefined?"Capture":"No end event";
 return now-t<30000?"In progress":"Possibly interrupted";
}
function runLabel(id){
 const suffix=id.match(/-([a-f0-9]{8})(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i);
 return suffix?esc(id.slice(0,suffix.index))+'<span class="uuid">'+esc(suffix[0])+'</span>':esc(id);
}
const runTime=r=>Date.parse(r.started)||Math.max(...Object.values(r.files).map(v=>Number(v.split("-")[1])/1e6));
const when=t=>Number.isFinite(t)?new Date(t).toLocaleString("en-GB",{month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"}):"—";
const captures=files=>[["metrics.jsonl","Metrics"],["gpu.jsonl","GPU"],["trace.jsonl","Trace"]].map(([f,n])=>files[f]||(f==="gpu.jsonl"&&files["telemetry.jsonl"])?'<span class="cap">'+n+'</span>':"").join("");
const bestText=b=>b?fmt(b.value*100,2)+'% <small>'+(b.metric==="map50"?"mAP50":"acc")+(b.split==="test"?" · test":"")+'</small>':"—";

// Run table: the home page. Groups collapse to one row; filters and sort live in memory.
const COLUMNS=[["status","Status",""],["id","Run",""],["framework","Framework",""],["dataset","Dataset · model",""],["best","Best score","n"],["throughput","Train img/s","n"],["elapsed","Wall","n"],["files","Captures",""],["time","Started","n"]];
function sortValue(r,k){
 if(k==="status")return entryStatus(r);
 if(k==="best")return r.best?.value??-Infinity;
 if(k==="throughput")return r.throughput??-Infinity;
 if(k==="elapsed")return r.elapsed_s??-Infinity;
 if(k==="time")return runTime(r);
 if(k==="dataset")return (r.dataset||"")+" "+(r.model||"");
 if(k==="files")return Object.keys(r.files).length;
 return String(r[k]??"").toLowerCase();
}
function matches(r){
 const text=$("filter").value.trim().toLowerCase(),status=entryStatus(r);
 if(text&&!text.split(/\s+/).every(w=>(r.id+" "+status+" "+(r.role||"")+" "+(r.framework||"")+" "+(r.dataset||"")+" "+(r.model||"")).toLowerCase().includes(w)))return false;
 if(facets.status&&status!==facets.status)return false;
 if(facets.framework&&(r.framework||"Unknown")!==facets.framework)return false;
 if(facets.dataset&&(r.dataset||"Unknown")!==facets.dataset)return false;
 if(facets.capture&&!captures(r.files).includes(">"+facets.capture+"<"))return false;
 return true;
}
function runTable(){
 if(!runs.length)return empty("Waiting for your first run","Start training with a run directory inside the watched folder. Spark picks up metrics.jsonl, gpu.jsonl or trace.jsonl as soon as one appears.");
 const statuses=runs.map(r=>entryStatus(r)),count=s=>statuses.filter(x=>x===s).length;
 const groups=new Set(runs.filter(r=>r.id.includes("/")).map(r=>r.id.split("/")[0]));
 const facet=(id,label,values)=>{const c=new Map();for(const v of values)c.set(v,(c.get(v)||0)+1);return options("facet-"+id,label,[["","Any"],...[...c].sort((a,b)=>b[1]-a[1]).map(([v,n])=>[v,v+" · "+n])],facets[id])};
 const shown=runs.filter(matches),filtering=$("filter").value.trim()||Object.values(facets).some(Boolean);
 const dir=sort.dir,cmp=(a,b)=>{const x=sortValue(a,sort.key),y=sortValue(b,sort.key);return (x<y?-1:x>y?1:0)*dir};
 const maxThr=Math.max(...shown.map(r=>r.throughput||0));
 const row=(r,child)=>{
  const status=entryStatus(r),name=child?r.id.split("/")[1]:r.id;
  const tr=['<input type="checkbox" data-pick="'+esc(r.id)+'" aria-label="Select '+esc(r.id)+' for comparison" '+(picked.has(r.id)?"checked":"")+'>',badge(status),
   '<a class="rid" href="?run='+encodeURIComponent(r.id)+'" data-run="'+esc(r.id)+'" title="'+esc(r.id)+'">'+runLabel(name)+'</a>'+(r.role?'<small class="role">'+esc(r.role)+'</small>':""),
   esc(r.framework||"—"),'<span class="dm">'+esc(r.dataset||"—")+(r.model?'<small>'+esc(r.model)+'</small>':"")+'</span>',bestText(r.best),
   Number.isFinite(r.throughput)?'<span class="thr">'+compact(r.throughput)+bar(r.throughput/maxThr)+'</span>':"—",time(r.elapsed_s),captures(r.files),when(runTime(r))];
  tr.cls=(child?"child ":"")+(picked.has(r.id)?"sel":"");return tr;
 };
 const top=[],byGroup=new Map();
 for(const r of shown){if(r.id.includes("/")){const g=r.id.split("/")[0];if(!byGroup.has(g))byGroup.set(g,[]);byGroup.get(g).push(r)}else top.push({run:r})}
 for(const [g,members] of byGroup){
  members.sort(cmp);
  const lead=members.reduce((a,b)=>cmp(a,b)<=0?a:b);
  top.push({group:g,members,lead});
 }
 top.sort((a,b)=>cmp(a.run||a.lead,b.run||b.lead));
 const rows=[];
 for(const item of top){
  if(item.run){rows.push(row(item.run));continue}
  const open=openGroups.has(item.group)||filtering&&item.members.length<=25;
  const st=item.members.map(r=>entryStatus(r)),failed=st.filter(s=>s==="Failed").length,warn=st.filter(s=>!["Completed","Failed","Capture"].includes(s)).length,cap=st.filter(s=>s==="Capture").length;
  const fws=[...new Set(item.members.map(r=>r.framework).filter(Boolean))];
  const files=Object.assign({},...item.members.map(r=>r.files));
  const g=['','<button class="chev" data-group="'+esc(item.group)+'" aria-expanded="'+open+'" aria-label="'+(open?"Collapse ":"Expand ")+esc(item.group)+'">'+(open?"▾":"▸")+'</button>',
   '<button class="gname" data-group="'+esc(item.group)+'">'+esc(item.group)+'</button><small>'+item.members.length+(filtering?" matching":" runs")+(failed?' · <span class="t-bad">'+failed+' failed</span>':"")+(warn?' · <span class="t-warn">'+warn+' need attention</span>':"")+(cap?' · '+cap+' captures':"")+'</small>',
   esc(fws.length>1?"Mixed":fws[0]||"—"),"","","","",captures(files),when(runTime(item.members.reduce((a,b)=>runTime(a)>runTime(b)?a:b)))];
  g.cls="grp";rows.push(g);
  if(open)for(const r of item.members)rows.push(row(r,true));
 }
 const head=['<span class="sr">Select</span>',...COLUMNS.map(([k,l])=>'<button class="sort" data-sort="'+k+'" aria-sort="'+(sort.key===k?(dir>0?"ascending":"descending"):"none")+'">'+l+(sort.key===k?(dir>0?" ↑":" ↓"):"")+'</button>')];
 const sel=[...picked];
 return '<div class="pagehead"><div><h1>Runs</h1><p>'+runs.length+' runs · '+groups.size+' groups · '+count("Failed")+' failed · '+count("Capture")+' captures without metrics</p></div></div>'+
  '<div class="filters">'+facet("status","Status",statuses)+facet("framework","Framework",runs.map(r=>r.framework||"Unknown"))+facet("dataset","Dataset",runs.map(r=>r.dataset||"Unknown"))+
  options("facet-capture","Captures",[["","Any"],["Metrics","Metrics"],["GPU","GPU"],["Trace","Trace"]],facets.capture)+'<span class="fcount">'+shown.length+' of '+runs.length+' runs match</span>'+(filtering?'<button class="link" id="clear">Clear filters</button>':"")+'</div>'+
  (shown.length?'<div class="tablewrap">'+table([[head[0],"cb"],...COLUMNS.map((c,i)=>[head[i+1],c[2]])],rows,"runs")+'</div>':empty("No runs match","Nothing matches the current search and filters.",'<button class="link" id="clear">Clear filters</button>'))+
  (sel.length?'<div class="selbar" role="region" aria-label="Selected runs"><b>'+sel.length+' selected</b><span>'+sel.map(esc).join(" · ")+'</span><span class="grow"></span><button class="btn" id="unpick">Clear</button>'+(sel.length===2?'<a class="btn primary" data-run="'+esc(sel[0])+'" data-base="'+esc(sel[1])+'" href="?'+esc(new URLSearchParams({run:sel[0],base:sel[1]}))+'">Compare these two</a>':'<span class="muted">Select two runs to compare</span>')+'</div>':"");
}

// Baseline: the URL's base parameter wins ("none" turns it off); otherwise the server's suggestion.
function baselineId(){
 const entry=runs.find(r=>r.id===selected);
 if(!entry?.splits?.length||baseParam==="none")return "";
 if(baseParam)return baseParam!==selected&&runs.some(r=>r.id===baseParam)?baseParam:"";
 return entry.baseline?.id||"";
}
function basePicker(){
 const entry=runs.find(r=>r.id===selected);
 if(!entry?.splits?.length)return "";
 const id=baselineId(),list=candidates||[],known=new Set(list.map(c=>c.id));
 const others=runs.filter(r=>r.id!==selected&&!known.has(r.id)&&r.dataset&&r.dataset===entry.dataset&&r.splits?.join()===entry.splits.join());
 if(id&&!known.has(id)&&!others.some(r=>r.id===id))others.unshift(runs.find(r=>r.id===id));
 const opt=(v,n)=>'<option value="'+esc(v)+'" '+(v===(id||"none")?"selected":"")+'>'+esc(n)+'</option>';
 const reason=!id?(baseParam==="none"?"Baseline off.":"No matched baseline. No completed run shares this dataset, model, settings and seed on another framework or build."):
  !baseParam&&entry.baseline?.id===id?"Suggested. "+entry.baseline.reason+".":
  known.has(id)?"Matched. "+list.find(c=>c.id===id).reason+".":"Chosen by you. Settings were not checked against this run.";
 return '<label class="field">Baseline <select id="basesel" title="'+esc(id||"No baseline")+'">'+opt("none","No baseline")+
  (list.length?'<optgroup label="Matched runs">'+list.map(c=>opt(c.id,c.id)).join("")+'</optgroup>':"")+
  (others.length?'<optgroup label="Other runs, same dataset, not matched">'+others.map(r=>opt(r.id,r.id)).join("")+'</optgroup>':"")+
  '</select></label><p class="why">'+(id?'<span class="basename">'+esc(id)+'</span>':"")+esc(reason)+'</p>';
}

// Requests for a run opened from a job carry job=ID so the server reads that job's root.
const api=(path,q={})=>{const p=new URLSearchParams(jobParam?{job:jobParam,...q}:q).toString();return path+(p?"?"+p:"")};
async function get(path){
 const res=await fetch(path,{cache:"no-store"});
 if(!res.ok)throw Object.assign(Error(res.status),{status:res.status});
 return res.json();
}
function live(){
 $("status").textContent=timing?"Paused for timing":paused?"Paused":"Live · 3s";$("status").className=paused?"":"on";
 $("pause").textContent=paused?"Resume":"Pause updates";
 $("banner").innerHTML=timing?note('<strong>Paused for timing.</strong> The server reported a timed job, so live and asset updates stopped to keep the measurement undisturbed. <button class="link" id="resume">Resume updates</button>',"info"):"";
}
async function refresh(){
 if(busy)return;
 busy=true;
 try{
  const job=jobParam,list=await get(api("/api/runs"));
  if(job!==jobParam)return;
  const changed=JSON.stringify(list)!==JSON.stringify(runs);
  runs=list;
  if(!selected){
   if(changed||lastView!=="home"){lastView="home";render()}
   live();return;
  }
  if(!runs.some(r=>r.id===selected)){
   cache={};lastView="";
   $("heading").innerHTML='<div class="runhead"><h1>'+runLabel(selected)+'</h1></div>';$("tabs").innerHTML="";$("basepick").innerHTML="";
   $("content").innerHTML=empty("Waiting for this run","Leave this page open for live updates or go back to the run table.");
   $("status").textContent="Waiting · 3s";
   return;
  }
  const pick=selected, files=runs.find(r=>r.id===pick)?.files||{};
  for(const name of Object.keys(files)){
   if(cache[name]?.version===files[name])continue;
   const data=await get(api("/api/file",{run:pick,file:name}));
   if(pick!==selected)return;
   cache[name]={...data,version:files[name]};
  }
  for(const file of Object.keys(cache))if(!files[file])delete cache[file];
  if(candidates===null&&runs.find(r=>r.id===pick)?.splits?.length){
   candidates=await get(api("/api/baselines",{run:pick})).catch(()=>[]);
   if(pick!==selected)return;
  }
  const bid=baselineId();
  if(baseCache.id!==bid)baseCache={id:bid};
  if(bid){
   const bfiles=runs.find(r=>r.id===bid)?.files||{};
   for(const name of ["metrics.jsonl",...(tab===1?["gpu.jsonl","telemetry.jsonl"]:[])]){
    if(!bfiles[name]||baseCache[name]?.version===bfiles[name])continue;
    const data=await get(api("/api/file",{run:bid,file:name}));
    if(pick!==selected||baseCache.id!==bid)return;
    baseCache[name]={...data,version:bfiles[name]};
   }
  }
  const target=runs.find(r=>r.id===pick)?.control_for;
  const version=JSON.stringify(runs.filter(r=>r.id===pick||r.control_for===pick||r.id===target||r.id===bid))+runStatus(events("metrics.jsonl"))+bid+Object.keys(baseCache)+(candidates||[]).length;
  if(lastView!==version){
   const scrolls=Array.from($("content").querySelectorAll(".scroll"),el=>[el.scrollTop,el.scrollLeft]);
   lastView=version;render();
   $("content").querySelectorAll(".scroll").forEach((el,i)=>{if(scrolls[i])[el.scrollTop,el.scrollLeft]=scrolls[i]});
  }
  live();
 }catch(e){
  // HTTP 423: a timed job holds the GPU. Stop polling until the user resumes.
  if(e.status===423){paused=timing=true;live();return}
  $("status").textContent="Reconnecting";$("status").className="";console.error(e)
 }
 finally{busy=false}
}
const load=()=>busy?setTimeout(load,100):refresh();
function go(run,base=""){
 if(run!==selected){cache={};candidates=null;step=device=epoch="";metricKey=metricSource=metricRecord="";expandedOps.clear()}
 selected=run;baseParam=base;baseCache={};lastView="";
 // Only the general home page leaves the job; other runs stay in its root.
 if(!run){tab=0;jobParam=""}
 history.pushState(null,"",run?"?"+query():location.pathname);
 if(run){$("content").innerHTML='<p class="muted">Loading…</p>';$("heading").innerHTML='<div class="runhead"><h1>'+runLabel(run)+'</h1></div>'}
 render();load();
}
function setTab(i){tab=i;history.replaceState(null,"","?"+query());render();load()}
addEventListener("popstate",()=>{
 const p=params();cache={};candidates=null;baseCache={};lastView="";
 selected=p.get("run")||"";tab=Math.max(0,tabKeys.indexOf(p.get("tab")));baseParam=p.get("base")||"";jobParam=p.get("job")||"";
 render();load();
});
document.addEventListener("click",e=>{
 const a=e.target.closest("a[data-run],a[data-home]");
 // Leaving the Jobs view is a full navigation so the Runs page starts its own updates.
 if(a&&!jobsMode&&!e.metaKey&&!e.ctrlKey&&!e.shiftKey&&e.button===0){e.preventDefault();go(a.dataset.run||"",a.dataset.base||"");return}
 const t=e.target.closest("button");if(!t)return;
 if(t.dataset.sort){sort=sort.key===t.dataset.sort?{key:sort.key,dir:-sort.dir}:{key:t.dataset.sort,dir:["id","framework","dataset","status"].includes(t.dataset.sort)?1:-1};render();document.querySelector('[data-sort="'+t.dataset.sort+'"]')?.focus()}
 else if(t.dataset.group){const g=t.dataset.group;openGroups.has(g)?openGroups.delete(g):openGroups.add(g);render();document.querySelector('.chev[data-group="'+CSS.escape(g)+'"]')?.focus()}
 else if(t.id==="clear"){$("filter").value="";facets={status:"",framework:"",dataset:"",capture:""};render()}
 else if(t.id==="unpick"){picked.clear();render()}
 else if(t.id==="resume")$("pause").onclick();
 else if(t.id==="jobsrefresh")loadJobs();
 else if(t.dataset.tab!==undefined&&t.getAttribute("aria-disabled")!=="true")setTab(Number(t.dataset.tab));
 else if(t.dataset.op!==undefined){expandedOps.has(t.dataset.op)?expandedOps.delete(t.dataset.op):expandedOps.add(t.dataset.op);render();document.querySelector('[data-op="'+CSS.escape(t.dataset.op)+'"]')?.focus()}
});
document.addEventListener("change",e=>{
 const t=e.target;
 if(t.dataset.pick){t.checked?picked.add(t.dataset.pick):picked.delete(t.dataset.pick);render();document.querySelector('[data-pick="'+CSS.escape(t.dataset.pick)+'"]')?.focus();return}
 if(t.id?.startsWith("facet-")){facets[t.id.slice(6)]=t.value;render();$(t.id)?.focus();return}
 if(t.id==="basesel"){const s=runs.find(r=>r.id===selected)?.baseline?.id;baseParam=t.value===s?"":t.value;history.replaceState(null,"","?"+query());lastView="";baseCache={};render();load();$("basesel")?.focus();return}
 if(t.id==="metricKey")metricKey=t.value;else if(t.id==="metricSource")metricSource=t.value;else if(t.id==="metricRecord")metricRecord=t.value;else if(t.id==="step")step=t.value;else if(t.id==="device")device=t.value;else if(t.id==="epoch")epoch=t.value;else return;
 render();$(t.id)?.focus();
});
$("filter").oninput=()=>{if(selected){go("");$("filter").focus()}else render()};
$("pause").onclick=()=>{paused=!paused;timing=false;live();if(!paused)refresh()};
$("theme").onclick=()=>{theme=theme==="light"?"dark":"light";try{localStorage.setItem("spark-theme",theme)}catch{}applyTheme();charts.forEach(plot)};

// ChartPanel: title, a one-line finding, a key and an SVG drawn by plot().
// Series roles style the lines: run (the series the chart is about), ctx (context) and base (baseline, dashed).
function niceTicks(lo,hi,n=4){
 const span=hi-lo||Math.abs(hi)||1,raw=span/n,mag=10**Math.floor(Math.log10(raw));
 const step=[1,2,2.5,5,10].map(m=>m*mag).find(s=>span/s<=n)||raw;
 const first=Math.floor(lo/step),out=[];
 // Index-based so a step below the precision of large values cannot loop forever.
 for(let i=first;i<=first+n+2;i++){const v=+(i*step).toPrecision(12);if(v>=lo-step*1e-9&&v<=hi+step*1e-9)out.push(v)}
 return out.length?out:[lo,hi];
}
function chart(label,x,series,names,unit="",digits=2,asTime=false,axis="Epoch",opts={}){
 const roles=opts.roles||series.map((_,i)=>["run","ctx","base"][i]||"ctx");
 const index=charts.push({x,series,names,unit,digits,asTime,axis,...opts,roles})-1;
 const legend=key(names.map((n,i)=>{const last=series[i].findLast(Number.isFinite);return [esc(n)+(opts.values!==false&&Number.isFinite(last)?' <b>'+fmt(last,digits)+esc(unit)+'</b>':""),roles[i]]}));
 return '<section class="panel chartpanel"><div class="ph"><div><h2>'+label+'</h2>'+(opts.sub?'<p>'+opts.sub+'</p>':"")+'</div></div>'+legend+'<svg tabindex="0" role="img" aria-label="'+label+', use left and right arrows for values" class="plot" height="'+(opts.height||168)+'" id="plot'+index+'"></svg></section>';
}
function plot(c,i){
 const el=$("plot"+i);if(!el)return;
 const {series,names,unit,digits,asTime,axis,roles}=c,xs=c.xs||series.map(()=>c.x);
 const w=el.clientWidth||600,h=Number(el.getAttribute("height")),l=48,r=w-10,t=8,b=h-24;
 const vals=series.flat().filter(Number.isFinite),xv=xs.flat().filter(Number.isFinite);
 if(!vals.length){el.innerHTML='<text class="ax" x="'+l+'" y="'+(h/2)+'">No samples available</text>';return}
 let lo=Math.min(...vals),hi=Math.max(...vals);
 if(c.zero!==false&&lo>=0&&(c.zero||lo<hi*.35))lo=0;
 if(Number.isFinite(c.max))hi=Math.max(hi,c.max);
 if(lo===hi){lo-=Math.abs(lo)*.1||1;hi+=Math.abs(hi)*.1||1}
 const yt=niceTicks(lo,hi);lo=Math.min(lo,yt[0]);hi=Math.max(hi,yt.at(-1));
 const x0=Math.min(...xv),x1=Math.max(...xv);
 const X=v=>x1===x0?(l+r)/2:l+(v-x0)/(x1-x0)*(r-l),Y=v=>b-(v-lo)/(hi-lo||1)*(b-t);
 const lab=v=>asTime?fmt(v,v>=100?0:1)+" s":axis+" "+fmt(v,0);
 const tick=v=>Math.abs(v)>=1e4?fmt(v/1e3,0)+"k":Math.abs(v)>=1e3?fmt(v/1e3,1)+"k":fmt(v,Math.abs(hi-lo)<.1?3:Math.abs(hi-lo)<2?2:1);
 let html="";
 if(c.band)html+='<rect class="band" x="'+X(Math.max(x0,c.band[0]))+'" y="'+t+'" width="'+Math.max(0,X(Math.min(x1,c.band[1]))-X(Math.max(x0,c.band[0])))+'" height="'+(b-t)+'"/>';
 for(const v of yt)html+='<path class="grid" d="M'+l+' '+Y(v)+'H'+r+'"/><text class="ax" x="'+(l-8)+'" y="'+(Y(v)+4)+'" text-anchor="end">'+tick(v)+'</text>';
 const xt=x1>x0?niceTicks(x0,x1,Math.max(2,Math.min(6,Math.floor((r-l)/90)))).filter(v=>v>=x0&&v<=x1&&(asTime||Number.isInteger(v))):[x0];
 // The axis name sits at the right end of the tick row; ticks too close to it are dropped.
 const name=asTime?"":axis,room=name.length*7+16;
 for(const v of xt)if(!name||X(v)<r-room)html+='<text class="ax" x="'+X(v)+'" y="'+(h-6)+'" text-anchor="middle">'+(asTime?fmt(v,0)+" s":fmt(v,0))+'</text>';
 if(name)html+='<text class="ax" x="'+r+'" y="'+(h-6)+'" text-anchor="end">'+name+'</text>';
 series.forEach((s,j)=>{
  const xj=xs[j],gaps=xj.length>1?xj.slice(1).map((v,k)=>v-xj[k]).sort((p,q)=>p-q):[1],stride=gaps[Math.floor((gaps.length-1)/2)]||1;
  let path="",points="",connected=false;
  s.forEach((v,k)=>{
   if(!Number.isFinite(v)||!Number.isFinite(xj[k])){connected=false;return}
   const xx=X(xj[k]),yy=Y(v),gap=k&&xj[k]-xj[k-1]>stride*1.8;
   path+=(connected&&!gap?"L":"M")+xx.toFixed(1)+" "+yy.toFixed(1);
   if(xj.length<=32&&roles[j]==="run"||!connected||gap)points+='<circle class="pt pt-'+roles[j]+'" cx="'+xx+'" cy="'+yy+'" r="'+(xj.length<5?3.5:2.25)+'"/>';
   connected=true;
  });
  html+='<path class="ln ln-'+roles[j]+'" d="'+path+'"/>'+points;
 });
 el.innerHTML=html+'<line class="cross" y1="'+t+'" y2="'+b+'" visibility="hidden"/>';
 const main=xs[Math.max(0,roles.indexOf("run"))];
 let k=main.length-1;
 const line=el.lastElementChild,tip=$("tip");
 const near=(arr,v)=>arr.reduce((a,q,j)=>Math.abs(q-v)<Math.abs(arr[a]-v)?j:a,0);
 function show(){
  const rect=el.getBoundingClientRect(),xv=main[k];
  line.setAttribute("visibility","visible");line.setAttribute("x1",X(xv));line.setAttribute("x2",X(xv));
  tip.textContent=[lab(xv),...names.map((name,j)=>name+"  "+fmt(series[j][near(xs[j],xv)],digits)+unit)].join("\n");
  tip.hidden=false;tip.style.left=Math.max(4,Math.min(innerWidth-tip.offsetWidth-8,rect.left+X(xv)+12))+"px";tip.style.top=Math.max(4,rect.top-tip.offsetHeight-6)+"px";
 }
 el.onpointermove=e=>{k=main.reduce((a,v,j)=>Math.abs(X(v)-e.offsetX)<Math.abs(X(main[a])-e.offsetX)?j:a,0);show()};
 el.onkeydown=e=>{if(["ArrowLeft","ArrowRight"].includes(e.key)){k=Math.max(0,Math.min(main.length-1,k+(e.key==="ArrowLeft"?-1:1)));show();e.preventDefault()}};
 el.onfocus=show;el.onpointerleave=el.onblur=()=>{tip.hidden=true;line.setAttribute("visibility","hidden")};
}

function metricRows(metrics){
 return metrics.filter(m=>m.kind==="metric").map(m=>({
  ...m,split:m.split==="validation"?"val":m.split,samples_per_s:m.samples_per_s??(m.elapsed_s>0?m.samples/m.elapsed_s:null)
 }));
}
// LedgerTable: this run against the baseline, with signed differences.
function ledger(rows,brows,detector,end,bend,base){
 const k=detector?"map50":"accuracy",name=detector?"mAP50":"accuracy";
 const val=l=>l.filter(m=>m.split==="val"&&Number.isFinite(m[k]));
 const best=l=>val(l).reduce((a,m)=>!a||m[k]>a[k]?m:a,null);
 const low=l=>l.filter(m=>m.split==="val"&&Number.isFinite(m.loss)).reduce((a,m)=>!a||m.loss<a.loss?m:a,null);
 const thr=l=>median(l.filter(m=>m.split==="train").map(m=>m.samples_per_s));
 const at=m=>m&&Number.isFinite(m.epoch)?' <small>epoch '+m.epoch+'</small>':"";
 const lines=[
  ["Best validation "+name,best(rows),best(brows),m=>m?.[k]*100,v=>fmt(v,2)+"%",(a,b)=>delta(a-b," pts","up",2),at],
  ["Final validation "+name,val(rows).at(-1),val(brows).at(-1),m=>m?.[k]*100,v=>fmt(v,2)+"%",(a,b)=>delta(a-b," pts","up",2),at],
  ["Lowest validation loss",low(rows),low(brows),m=>m?.loss,v=>fmt(v,4),(a,b)=>delta(a-b,"","down",4),at],
  ["Train img/s, median",rows,brows,l=>thr(l),v=>compact(v),(a,b)=>'<span class="delta '+(a>=b?"good":"bad")+'">'+fmt(a/b,2)+'×</span>',()=>""],
  ["Wall time",end,bend,e=>e?.elapsed_s,v=>time(v),(a,b)=>delta((a/b-1)*100,"%","down",0),()=>""],
  ["Compilation",end,bend,e=>e?.compile_s,v=>time(v),(a,b)=>delta(a-b," s","down",2),()=>""],
 ].filter(([, a, b, get])=>Number.isFinite(get(a))||base&&Number.isFinite(get(b)));
 if(!lines.length)return "";
 const out=lines.map(([label,a,b,get,show,diff,extra])=>{const x=get(a),y=get(b);return [label,Number.isFinite(x)?show(x)+extra(a):"—",...(base?[Number.isFinite(y)?show(y)+extra(b):"—",Number.isFinite(x)&&Number.isFinite(y)?diff(x,y):"—"]:[])]});
 return panel(title(base?"Against the baseline":"Summary",base?'<span class="muted">'+runLabel(base)+'</span>':'<span class="muted">Choose a baseline to compare</span>')+table([["Metric",""],["This run","n"],...(base?[["Baseline","n"],["Difference","n"]]:[])],out,"ledger"),"ledgerpanel");
}
function training(metrics,estimate,status,base=null){
 const rows=metricRows(metrics);
 if(!rows.length)return status==="In progress"?
  empty("Waiting for metrics","Charts appear when the first training or validation split finishes."):
  empty("No training metrics","This run recorded no training or validation splits. GPU and Kernels show any captures, and Run details shows the configuration.");
 const detector=rows.some(m=>Number.isFinite(m.map50))||metrics.some(m=>m.config?.model==="quality-grid");
 const vals=rows.filter(m=>m.split==="val");
 const tr=rows.filter(m=>m.split==="train");
 if(detector&&tr.length&&tr.every(m=>typeof m.traced==="boolean")){
  const x=tr.map(m=>m.step);
  const byStep=(name,k,scale,unit,digits)=>chart(name,x,[tr.map(m=>m[k]*scale)],["Train"],unit,digits,false,"Step");
  const count=tr.filter(m=>m.traced).length;
  return note("Profiling window · "+(tr.length-count)+" warmup steps · "+count+" traced steps. Timings include profiling overhead.","info")+
   '<div class="grid3">'+byStep("Detection loss","loss",1,"",4)+byStep("Step wall time","elapsed_s",1000," ms",2)+byStep("Throughput","samples_per_s",1," img/s",1)+'</div>'+
   panel(title("Step history")+table(["Step",["Phase","l"],"Loss","Images/s","Wall"],tr.slice().reverse().map(m=>[fmt(m.step),m.traced?"Trace":"Warmup",fmt(m.loss,4),fmt(m.samples_per_s,1),time(m.elapsed_s)])));
 }
 const test=rows.find(m=>m.split==="test");
 if(detector&&test&&!tr.length&&!vals.length){
  const scores=Object.entries(test.ap50||{}).sort((a,b)=>(b[1]??-1)-(a[1]??-1));
  return note("<strong>Test mAP50 "+fmt(100*test.map50,2)+"%</strong> · Precision "+pct(test.precision)+" · Recall "+pct(test.recall)+" at score ≥ "+fmt(test.score_threshold))+
   panel(title("Test AP50 by class")+table(["Class","AP50",""],scores.map(([k,v])=>[esc(k),pct(v),bar(v)])));
 }
 const brows=metricRows(base?.metrics||[]),btr=brows.filter(m=>m.split==="train"),bvals=brows.filter(m=>m.split==="val");
 const end=metrics.findLast(m=>m.kind==="end"),bend=base?.metrics.findLast(m=>m.kind==="end");
 const epochs=[...new Set([...rows,...brows].map(m=>m.epoch).filter(e=>e!=null))].sort((a,b)=>a-b);
 const line=(list,k,scale)=>epochs.map(e=>{const v=list.find(m=>m.epoch===e)?.[k];return Number.isFinite(v)?v*scale:null});
 const withBase=(list,names,roles,bk,scale=1,blist=bvals)=>base&&blist.some(m=>Number.isFinite(m[bk]))?[[...list,line(blist,bk,scale)],[...names,"Baseline"],[...roles,"base"]]:[list,names,roles];
 // Each series keeps only its measured epochs, so validation every few epochs still draws a line.
 const epochChart=(label,list,names,roles,bk,unit,digits,sub,scale=1,blist=bvals)=>{const [s,n,r]=withBase(list,names,roles,bk,scale,blist);return chart(label,epochs,s.map(a=>a.filter(Number.isFinite)),n,unit,digits,false,"Epoch",{sub,roles:r,xs:s.map(a=>epochs.filter((_,i)=>Number.isFinite(a[i])))})};
 const peak=(list,k)=>list.filter(m=>Number.isFinite(m[k])).reduce((a,m)=>!a||m[k]>a[k]?m:a,null);
 const lowest=list=>list.filter(m=>Number.isFinite(m.loss)).reduce((a,m)=>!a||m.loss<a.loss?m:a,null);
 const speed=list=>median(list.map(m=>m.samples_per_s));
 const thrSub=()=>{const a=speed(tr),b=speed(btr);return Number.isFinite(a)?"Median "+compact(a)+" img/s"+(base&&Number.isFinite(b)?", "+fmt(a/b,2)+"× the baseline":""):""};
 let body=ledger(rows,brows,detector,end,bend,base?.id);
 if(detector){
  const valid=vals.at(-1);
  const phase=vals.filter(v=>v.size===valid?.size&&v.epoch>0);
  const best=phase.length?Math.max(...phase.map(v=>v.map50)):valid?.map50;
  if(valid&&inferenceSpeed(valid)!==null)body+=note("<strong>Validation inference "+fmt(inferenceSpeed(valid),1)+" img/s</strong> · End-to-end validation "+fmt(valid.samples_per_s,1)+" img/s including decoding and scoring","info");
  if(valid)body+=note("<strong>Best validation mAP50"+(valid.size?" at "+fmt(valid.size)+"px":"")+" &nbsp; "+fmt(100*best,2)+"%</strong> · Latest "+fmt(100*valid.map50,2)+"% at epoch "+fmt(valid.epoch)+" · Precision "+pct(valid.precision)+" · Recall "+pct(valid.recall)+" at score ≥ "+fmt(valid.score_threshold),"info");
  for(const bestPoint of events("diagnostics.jsonl")){
   const saved=vals.find(v=>v.epoch===bestPoint.epoch&&v.map50===bestPoint.map50);
   if(!saved||bestPoint.kind!=="validation"||!bestPoint.at_one_fp)continue;
   body+=note("Saved validation checkpoint · Epoch "+fmt(bestPoint.epoch)+(saved.size?" · "+fmt(saved.size)+"px":"")+" · mAP50 "+fmt(bestPoint.map50*100,2)+"% · Small AP50 "+fmt(bestPoint.small_map50*100,2)+"% · Small recall at 1 FP/image "+fmt(bestPoint.at_one_fp.small_recall*100,2)+"% · FP at 15% recall "+fmt(bestPoint.at_recall15?.fp,0),"info");
  }
  const p=peak(vals,"map50");
  body+='<div class="grid3">'+epochChart("Detection loss",[line(tr,"loss",1)],["Train"],["run"],"loss","",4,"Train split",1,btr)+
   epochChart("Validation mAP50",[line(vals,"map50",100)],["All classes"],["run"],"map50","%",2,p?"Peaks at "+fmt(p.map50*100,2)+"% in epoch "+p.epoch:"",100)+
   epochChart("Throughput",[line(tr,"samples_per_s",1)],["Train"],["run"],"samples_per_s"," img/s",1,thrSub(),1,btr)+'</div>';
 }else{
  const p=peak(vals,"accuracy"),lo=lowest(vals);
  body+='<div class="grid3">'+epochChart("Cross-entropy loss",[line(tr,"loss",1),line(vals,"loss",1)],["Train","Validation"],["ctx","run"],"loss","",4,lo?"Validation loss is lowest at epoch "+lo.epoch:"Train split")+
   epochChart("Accuracy",[line(tr,"accuracy",100),line(vals,"accuracy",100)],["Train","Validation"],["ctx","run"],"accuracy","%",2,p?"Validation peaks at "+fmt(p.accuracy*100,2)+"% in epoch "+p.epoch:"",100)+
   epochChart("Throughput",[line(tr,"samples_per_s",1)],["Train"],["run"],"samples_per_s"," img/s",1,thrSub(),1,btr)+'</div>';
 }
 if(estimate)body+=note('<strong>OI-20 estimate · 25 epochs</strong> &nbsp; '+time(estimate.full_s)+' including checkpoints · '+time(estimate.full_with_optional_test_s)+' including final test · Pilot projection'+(estimate.full_range_s?' ('+estimate.full_range_s.map(time).join(' – ')+')':''),"info");
 const hasSize=tr.some(m=>m.size);
 const selectedEpoch=vals.find(v=>String(v.epoch)===epoch)||vals.at(-1);
 const acc=Object.entries((detector?selectedEpoch?.ap50:selectedEpoch?.class_accuracy)||{}).sort((a,b)=>(b[1]??-1)-(a[1]??-1));
 body+='<div class="grid2">'+panel(title("Epoch history",'<small>Latest first</small>')+table(["Epoch",["Split","l"],"Loss",detector?"mAP50":"Accuracy","Images/s","Inference img/s",detector?"Staging":"Load","Wall",...(hasSize?["Size"]:[])],rows.slice().reverse().map(m=>{const r=[fmt(m.epoch),esc(m.split),fmt(m.loss,4),pct(detector?m.map50:m.accuracy),fmt(m.samples_per_s,1),fmt(inferenceSpeed(m),1),time(detector?m.stage_s:m.load_s),time(m.elapsed_s),...(hasSize?[fmt(m.size)]:[])];if(m.split==="val")r.cls="val";return r})))+
  panel(title("Validation by class",options("epoch","Epoch",vals.map(v=>[v.epoch,v.epoch]),selectedEpoch?.epoch))+
  (acc.length?table(["Class",detector?"AP50":"Recall",""],acc.map(([k,v])=>[esc(k),pct(v),bar(v)])):empty("No validation data","Per-class scores appear after validation.")))+'</div>';
 return body;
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
 const controls='<div class="toolbar">'+options("metricSource","Events",[["","All events"],...groups.map(g=>[g,g])],metricSource)+options("metricKey","Metric · "+keys.length,keys.map(k=>[k,fieldLabel(k)]),field)+'</div>';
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
 return controls+'<div class="grid2 metric-explorer">'+visual+'<section class="panel">'+title("Selected values",stats)+table(["Epoch","Step","Event","Value"],selectedRows)+'</section></div>'+
 '<section class="panel event-table">'+title("All numeric metrics",'<small>Raw units · newest first · scroll for more columns</small>')+table(columns,history)+'</section>'+
 '<section class="panel event-table">'+title("Inspect event",options("metricRecord","Record",labels,event.i))+detail+'<details><summary>Original JSON including every array value</summary><pre>'+esc(JSON.stringify(event.e,null,2))+'</pre></details></section>'+
 note("Throughput is derived from samples and elapsed time when absent. False positives are detections minus true positives. Arrays show their mean and maximum, with every sample in the original event. Checkpoint and validation scores at the same epoch share one chart point.");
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
 return '<div class="grid2"><section class="panel">'+title("Run identity")+details(identity)+title("Dataset")+details(dataset)+'</section><section class="panel">'+title("Framework")+details(fw)+
  title("Compiler",compiler?'<small class="'+(compiler.verified?"available":"warn")+'">'+(compiler.verified?"Binary verified":"Unverified")+'</small>':"")+
  (compiler?details(compiler):'<p class="muted">No compiler recorded</p>')+'</section></div>'+
  '<section class="panel provenance">'+title("Repository revisions")+(repos.length?table(["Repository","Commit","Tree"],repos):'<p class="muted">No revisions recorded</p>')+'</section>'+
  '<section class="panel provenance">'+title("Hardware")+details(system)+(deviceRows.length?table(["GPU","Name","UUID","VRAM (MiB)"],deviceRows):"")+'</section>';
}
function controlsView(entry,linked,metrics){
 const link=id=>'<a title="'+esc(id)+'" aria-label="'+esc(id)+'" href="?'+esc(new URLSearchParams(jobParam?{job:jobParam,run:id,tab:"controls"}:{run:id,tab:"controls"}))+'">'+runLabel(id)+'</a>';
 if(entry?.role==="control"){
  const target=entry.control_for;
  const parent=runs.some(r=>r.id===target)?link(target):esc(target)+" (not found)";
  const points=metrics.filter(m=>m.kind==="point"&&m.phase!=="check");
  return note("Control for "+parent)+(entry.excluded?note("Excluded · "+esc(entry.excluded),true):"")+
   '<section class="panel">'+title("Control timings",'<small>Raw windows · ns</small>')+(points.length?table(["Case","Phase","Step","Rep","Pair","Order","Iterations","Elapsed","Call","Load"],points.map(m=>[esc(m.case),esc(m.phase),...[m.step,m.repetition,m.pair,m.position,m.iterations,m.elapsed_ns,m.call_ns,m.load_ns].map(n=>fmt(n,0))])):'<p class="muted">No timings recorded</p>')+'</section>';
 }
 if(!linked.length)return empty("No linked controls","Import an untraced timing run with this directory ID as its control_for target.");
 const matched=linked.filter(r=>r.comparison);
 const rows=matched.flatMap(r=>r.comparison.map(c=>[esc(c.case),c.field==="call_ns"?"Call":"Elapsed",fmt(c.iterations),fmt(c.count),fmt(c.target_ns/1000,3),fmt(c.control_ns/1000,3),fmt(c.overhead_pct,2)+"%",link(r.id)]));
 const list=linked.map(r=>[link(r.id),esc(r.end_status??"No end"),r.excluded?'<span class="warn">'+esc(r.excluded)+'</span>':'<span class="available">Matched</span>']);
 return '<section class="panel linked">'+title("Linked controls",'<small>'+matched.length+' of '+linked.length+' matched</small>')+table(["Run","Outcome","Comparison"],list)+'</section>'+
  (rows.length?'<section class="panel provenance">'+title("Steady windows",'<small>Median duration · µs</small>')+table(["Case","Scope","Iterations","Pairs","Target","Control","Overhead","Control run"],rows)+'</section>'+note("Overhead is the median of 100 × (target / control − 1) across matched windows. Warmup and compilation are excluded. Open a control to inspect individual timings."):note("No comparable windows. Excluded runs remain available for inspection."));
}

// GPU: one panel per reading on seconds since run start, axes from zero to the device limit,
// the logged run shaded, and the baseline run dashed on the same relative axis.
function gpu(samples,start,end,base=null){
 if(!samples.length)return empty("No GPU samples","Run telemetry/sample.py into this run directory to record gpu.jsonl next to the metrics.");
 const devices=new Map(samples.map(s=>[s.uuid||String(s.index),s]));
 if(!devices.has(device))device=[...devices.keys()][0];
 const rows=samples.filter(s=>(s.uuid||String(s.index))===device&&Number.isFinite(Date.parse(s.timestamp))).sort((a,b)=>Date.parse(a.timestamp)-Date.parse(b.timestamp));
 const t0=Number.isFinite(Date.parse(start))?Date.parse(start):Date.parse(rows[0]?.timestamp);
 const x=rows.map(s=>(Date.parse(s.timestamp)-t0)/1000),stop=end?(Date.parse(end)-t0)/1000:Infinity;
 const inside=x.map(v=>v>=0&&v<=stop),inRun=inside.filter(Boolean).length;
 const info=devices.get(device);
 let brows=[],bx=[];
 if(base?.samples.length){
  const pickDev=base.samples.some(s=>s.index===info.index)?info.index:base.samples[0].index;
  brows=base.samples.filter(s=>s.index===pickDev&&Number.isFinite(Date.parse(s.timestamp))).sort((a,b)=>Date.parse(a.timestamp)-Date.parse(b.timestamp));
  const b0=Number.isFinite(Date.parse(base.start))?Date.parse(base.start):Date.parse(brows[0]?.timestamp);
  bx=brows.map(s=>(Date.parse(s.timestamp)-b0)/1000);
 }
 const reading=(name,k,unit,d,limit)=>{
  const v=rows.map(s=>s[k]),run=v.filter((_,i)=>inside[i]),bv=brows.map(s=>s[k]);
  const hasBase=bv.some(Number.isFinite);
  const sub=Number.isFinite(median(run))?"Median "+fmt(median(run),d)+unit+" in the run · p5–p95 "+fmt(pctl(run,.05),d)+"–"+fmt(pctl(run,.95),d)+(hasBase?" · baseline "+fmt(median(bv),d)+unit:""):"No readings inside the run window";
  return chart(name,x,hasBase?[v,bv]:[v],hasBase?["This run","Baseline"]:["Sample"],unit,d,true,"Time",{xs:hasBase?[x,bx]:[x],roles:hasBase?["run","base"]:["run"],band:[0,stop],zero:true,max:limit,sub,height:150,values:false});
 };
 return '<div class="toolbar">'+options("device","Device",[...devices].map(([k,v])=>[k,"GPU "+v.index+" · "+v.name]),device)+'<span class="muted">'+x.length+' samples · '+inRun+' within the logged run'+(brows.length?' · dashed: baseline aligned at its own start':'')+'</span></div>'+
  note("Shaded: the logged run. The charts include startup and teardown; medians use samples inside the run only. Missing readings leave gaps.")+
  '<div class="grid3">'+reading("GPU utilization","gpu_util_pct","%",0,100)+reading("VRAM used","vram_used_mib"," MiB",0,info.vram_total_mib)+reading("Power","power_w"," W",1,info.power_limit_w)+
  reading("Temperature","temperature_c"," °C",0)+reading("SM clock","sm_mhz"," MHz",0)+reading("Memory utilization","memory_util_pct","%",0,100)+'</div>';
}
// Kernels: operations ranked by share of kernel time, expandable to kernels with graph and node.
function kernels(trace){
 const rows=trace.filter(k=>k.kind==="kernel"),summary=trace.find(k=>k.kind==="summary");
 if(!rows.length)return empty("No kernel trace","Trace a short window and save trace.jsonl in this run. Regular training can run without profiling.");
 const steps=[...new Set(rows.map(k=>k.step_id||0))].sort((a,b)=>a-b);
 const data=rows.filter(k=>!step||String(k.step_id||0)===step);
 const total=data.reduce((s,k)=>s+k.duration_ns,0)||1;
 const compareSteps=!step&&steps.length>=2&&steps.length<=4?steps:[];
 const ops=new Map();
 for(const k of data){
  const op=k.operation||"";
  if(!ops.has(op))ops.set(op,{op,times:[],sum:0,steps:new Map(),kernels:new Map()});
  const o=ops.get(op),us=k.duration_ns/1000,key=JSON.stringify([k.graph_id,k.graph_node_id,k.name]);
  o.times.push(us);o.sum+=us;o.steps.set(k.step_id||0,(o.steps.get(k.step_id||0)||0)+us);
  if(!o.kernels.has(key))o.kernels.set(key,{k,times:[],sum:0});
  const g=o.kernels.get(key);g.times.push(us);g.sum+=us;
 }
 const list=[...ops.values()].sort((a,b)=>b.sum-a.sum);
 const labelled=list.filter(o=>o.op).reduce((s,o)=>s+o.sum,0)*1000/total;
 const stats=(times)=>{times.sort((a,b)=>a-b);const n=times.length;return [fmt((times[Math.floor((n-1)/2)]+times[Math.floor(n/2)])/2,3),fmt(times[Math.ceil(n*.95)-1],3)]};
 const stepCols=compareSteps.map(s=>["Step "+(s||"outside"),"n"]);
 const tableRows=[];
 for(const o of list){
  const open=expandedOps.has(o.op);
  const label=o.op?esc(o.op):'<span class="t-warn">Unlabelled kernels</span>';
  const r=['<button class="opbtn" data-op="'+esc(o.op)+'" aria-expanded="'+open+'">'+(open?"▾":"▸")+' '+label+'</button>',o.kernels.size+(o.kernels.size>1?" kernels":" kernel"),o.times.length,...stats(o.times.slice()),fmt(o.sum,2),'<span class="share">'+bar(o.sum*1000/total,o.op?"":"warn")+fmt(o.sum*100000/total,1)+'%</span>',...compareSteps.map(s=>fmt(o.steps.get(s)||0,2))];
  if(compareSteps.length){const a=o.steps.get(compareSteps[0])||0,b=o.steps.get(compareSteps.at(-1))||0;r.push(a?delta((b/a-1)*100,"%","down",1):"—")}
  r.cls="oprow";tableRows.push(r);
  if(open)for(const g of [...o.kernels.values()].sort((a,b)=>b.sum-a.sum)){
   const c=['<code title="'+esc(g.k.name)+'">'+esc(g.k.name)+'</code>',g.k.graph_id?esc(g.k.graph_id)+" · "+esc(g.k.graph_node_id):"—",g.times.length,...stats(g.times),fmt(g.sum,2),fmt(g.sum*100000/total,1)+'%',...compareSteps.map(()=>""),...(compareSteps.length?[""]:[])];
   c.cls="kid";tableRows.push(c);
  }
 }
 let body='<div class="toolbar">'+options("step","Step",[["","All"],...steps.map(n=>[n,n||"Outside steps"])],step)+'<span class="muted">'+data.length+' kernels · '+data.filter(k=>!k.operation).length+' without operation labels</span></div>';
 if(!summary||summary.failed||summary.dropped||summary.kernels!==rows.length)body+=note("Incomplete trace · dropped "+fmt(summary?.dropped),true);
 body+='<div class="statstrip"><div><span>Kernel time</span><b>'+fmt(total/1000,1)+' µs</b><small>Summed device time, can exceed wall time</small></div><div><span>Labelled</span><b>'+fmt(labelled*100,0)+'%</b><small>of kernel time has an operation</small></div><div><span>Assigned to steps</span><b>'+fmt(rows.filter(k=>k.step_id).length)+' / '+fmt(summary?.kernels??rows.length)+'</b><small>'+fmt(summary?.correlated)+' with operation labels</small></div><div><span>Dropped</span><b>'+fmt(summary?.dropped??0)+'</b><small>'+(summary&&!summary.failed&&!summary.dropped?"Trace complete":"Check the collector")+'</small></div></div>';
 return body+panel(table([["Operation / kernel",""],["Graph · node","l"],"Calls","Median µs","p95 µs","Sum µs",["Share of kernel time","sh"],...stepCols,...(compareSteps.length?[["Last vs first step","n"]]:[])],tableRows,"ktbl"));
}

function render(){
 charts=[];$("tip").hidden=true;
 const focus=document.activeElement?.id;
 const parts=selected.split("/");
 const job=selected&&jobParam?'<span>/</span><a href="/?jobs">Jobs</a><span>/</span><a href="/?jobs='+encodeURIComponent(jobParam)+'">'+esc(jobParam)+'</a>':"";
 $("crumbs").innerHTML='<a href="/" data-home>Runs</a>'+job+(selected?parts.map((p,i)=>'<span>/</span>'+(i===parts.length-1?'<b>'+runLabel(p)+'</b>':esc(p))).join(""):"");
 if(!selected){
  document.title="Spark · Runs";
  $("heading").innerHTML="";$("tabs").innerHTML="";$("basepick").innerHTML="";$("tabrow").hidden=true;
  $("content").innerHTML=runTable();
  if(focus&&$(focus))$(focus).focus();
  return;
 }
 document.title="Spark · "+selected;
 $("tabrow").hidden=false;
 const metrics=events("metrics.jsonl"),info=cache["metrics.jsonl"]||{},raw=metrics.find(m=>m.kind==="run");
 const unsupported=info.unsupported||(raw&&"schema" in raw&&![1,2].includes(raw.schema));
 // Missing provenance keeps its warning, but the measurements still get charts.
 const flagged=unsupported||info.issues?.length,invalid=flagged&&!info.readable,run=invalid?{}:info.header||raw||{};
 const end=metrics.findLast(m=>m.kind==="end"),cfg=run.config||{},estimate=metrics.find(m=>m.kind==="estimate"),latest=metrics.findLast(m=>m.epoch!=null||m.step!=null);
 const entry=runs.find(r=>r.id===selected),linked=runs.filter(r=>r.control_for===selected);
 let status=runStatus(metrics);
 if(unsupported)status="Unsupported schema";
 else if(flagged&&status==="Completed")status=invalid?"Invalid run":"Schema warning";
 const current=metrics.filter(m=>m.kind==="metric").at(-1);
 const size=current?.image_size??current?.size??cfg.image_size??cfg.size,batch=current?.batch_size??current?.batch??cfg.batch_size??cfg.batch;
 const lr=metrics.filter(m=>m.split==="train").at(-1)?.lr??(cfg.schedule?null:cfg.lr);
 const outcome=status==="Possibly interrupted"?"No end event or updates in the last 30 seconds":end&&!["Completed","Schema warning"].includes(status)?end.reason||"End status: "+(end.status??"missing"):null;
 const fw=run.framework,framework=[fw?.name,fw?.version,fw?.mode,fw?.compile_mode].filter(Boolean).join(" ");
 const dataset=run.schema===2?run.dataset?.name:run.dataset?.name??run.dataset??cfg.dataset;
 const progress=[latest?.epoch!=null?"Epoch "+latest.epoch+(run.epochs?" of "+run.epochs:""):null,latest?.step!=null?"step "+fmt(latest.step,0):null].filter(Boolean).join(", ");
 $("heading").innerHTML='<div class="runhead"><div class="rh1"><h1 title="'+esc(selected)+'">'+runLabel(selected)+'</h1>'+badge(status)+(run.role?'<span class="chip">'+esc(run.role)+'</span>':"")+'</div>'+
  (unsupported?"":facts([["Framework",esc(framework||entry?.framework)],["Model",esc(cfg.model)],["Dataset",esc(dataset)],["Precision",esc(cfg.precision)],["Batch",batch?esc(batch):""],["Image",size?esc(size+" × "+size):""],["Progress",esc(progress)],["Learning rate",Number.isFinite(lr)?fmt(lr,8):""],["Wall time",Number.isFinite(end?.elapsed_s)?time(end.elapsed_s):""],["Outcome",outcome?'<span class="t-warn">'+esc(outcome)+'</span>':""]]))+'</div>';
 const gpuFile=cache["gpu.jsonl"]||cache["telemetry.jsonl"],hasGpu=entry?.files["gpu.jsonl"]||entry?.files["telemetry.jsonl"],hasTrace=entry?.files["trace.jsonl"],hasMetrics=entry?.files["metrics.jsonl"];
 // A capture without metrics opens on the data it has unless the link names a tab.
 if(entry&&!hasMetrics&&tab===0&&!params().get("tab")&&(hasTrace||hasGpu))tab=hasTrace?2:1;
 const meta={0:hasMetrics?[]:["No metrics",true],4:hasMetrics?[]:["No metrics",true],1:hasGpu?[gpuFile?.events.length]:["No samples",true],2:hasTrace?[events("trace.jsonl").filter(k=>k.kind==="kernel").length]:["No trace",true],5:[linked.length||""]};
 $("tabs").innerHTML=[0,4,1,2,5,3].map(i=>{const [count,off]=meta[i]||[];return '<button data-tab="'+i+'" aria-selected="'+(tab===i)+'"'+(off&&tab!==i?' aria-disabled="true"':'')+'>'+tabs[i]+(count!==undefined&&count!==""?'<span class="count">'+esc(count)+'</span>':"")+'</button>'}).join("");
 $("basepick").innerHTML=[0,1].includes(tab)?basePicker():"";
 const bid=baselineId(),base=bid&&baseCache["metrics.jsonl"]?{id:bid,metrics:baseEvents("metrics.jsonl")}:null;
 const skipped=Object.values(cache).reduce((a,c)=>a+c.skipped,0);
 let body=skipped?note(skipped+" malformed records skipped",true):"";
 if(flagged)body+=note((info.issues||["Unsupported schema: "+raw.schema]).slice(0,5).map(esc).join(" · "),true);
 if(invalid&&[0,3,4].includes(tab))body+=panel(title("Raw metrics events")+'<pre>'+esc(metrics.map(m=>JSON.stringify(m)).join("\n"))+'</pre>',"event-table");
 else if(tab===0)body+=training(metrics,estimate,status,base);
 else if(tab===4)body+=metricExplorer(metrics,events("diagnostics.jsonl"));
 if(tab===5)body+=controlsView(entry,linked,metrics);
 if(tab===1){
  const bg=baseCache["gpu.jsonl"]||baseCache["telemetry.jsonl"],bm=baseEvents("metrics.jsonl");
  body+=gpu(gpuFile?.events||[],run.timestamp??raw?.timestamp,end?.timestamp,bid&&bg?{samples:bg.events,start:bm.find(m=>m.kind==="run")?.timestamp}:null);
 }
 if(tab===2)body+=kernels(events("trace.jsonl"));
 if(tab===3&&!invalid){
  if(raw)body+=provenance(run,raw);
  const cp=metrics.filter(m=>m.kind==="checkpoint");
  const map=cp.some(c=>Number.isFinite(c.map50));
  body+='<div class="grid2">'+panel(title("Configuration")+details(cfg))+panel(title("Lifecycle")+details({started:run.timestamp,ended:end?.timestamp,status:end?.status,exit_code:end?.exit_code,signal:end?.signal,reason:end?.reason,resumed_epoch:run.epoch??run.resumed_epoch,starting_step:run.step,startup:time(run.startup_s),elapsed:time(end?.elapsed_s)})+title("Checkpoints")+(cp.length?table(["Epoch","Step",map?"mAP50":"Save time"],cp.map(c=>[fmt(c.epoch),fmt(c.step),map?pct(c.map50):time(c.elapsed_s)])):'<p class="muted">No checkpoint events</p>')+(estimate?title("OI-20 projection")+details(estimate):""))+'</div>';
 }
 $("content").innerHTML=body;
 charts.forEach(plot);
 if(focus&&$(focus))$(focus).focus();
}
// Jobs: a read-only snapshot of the queue from /api/jobs, refreshed only by the Refresh button.
// Classes: running, ready (queued with a rank), waiting (queued without one) and finished.
const FINAL_STATES=new Set(["completed","succeeded","success","passed","done","failed","failure","error","timeout","cancelled","canceled","interrupted","aborted","rejected","expired"]);
const JOB_CLASS={running:"Running",ready:"Ready",waiting:"Waiting",final:"Finished"};
let jobsData=null,jobsAt=0,jobsError="",jobsMissing=false,jobsBusy=false;
function jobClass(j){
 const s=String(j.state??"").toLowerCase();
 if(j.finished||FINAL_STATES.has(s))return "final";
 if(s==="running"||j.started&&s!=="queued")return "running";
 return Number.isInteger(j.position)?"ready":"waiting";
}
function jobBadge(j,cls=jobClass(j)){
 const s=String(j.state??"unknown"),l=s.toLowerCase();
 const tone=cls==="running"?"info":cls==="ready"?"muted":cls==="waiting"?"warn":/^(completed|succeeded|success|passed|done)$/.test(l)?"ok":/^(failed|failure|error|timeout)$/.test(l)?"bad":"warn";
 const label=cls==="waiting"&&l==="queued"?"Waiting":s.charAt(0).toUpperCase()+s.slice(1);
 return '<span class="status s-'+tone+'"><i aria-hidden="true">'+GLYPH[tone]+'</i>'+esc(label)+'</span>';
}
const span=s=>Number.isFinite(s)&&s>=5400?fmt(s/3600,1)+" h":time(s);
const since=(a,b)=>{const x=Date.parse(a),y=typeof b==="number"?b:Date.parse(b);return Number.isFinite(x)&&Number.isFinite(y)?Math.max(0,(y-x)/1000):NaN};
const stamp=iso=>iso?'<time datetime="'+esc(iso)+'" title="'+esc(iso)+'">'+esc(when(Date.parse(iso)))+'</time>':"—";
const jobLink=id=>'<a class="rid" href="/?jobs='+encodeURIComponent(id)+'">'+esc(id)+'</a>';
const clock=t=>new Date(t).toLocaleTimeString("en-GB");
function jobElapsed(j,cls,now){
 const s=cls==="running"?since(j.started,now):cls==="final"?since(j.started,j.finished):since(j.submitted,now);
 if(!Number.isFinite(s))return "—";
 return (cls==="running"?"Running ":cls==="final"?"Took ":"Queued ")+span(s);
}
function jobRank(j,cls,now){return cls==="ready"?"#"+fmt(j.position,0)+" at "+clock(now):JOB_CLASS[cls]}
function jobGpu(v){return v===true?"GPU":v===false?"No GPU":v==null||v===""?"—":"GPU "+esc(v)}
function jobNotes(data,now){
 let out="";
 if(jobsError==="HTTP 503")out+=note("<strong>Job queue not configured.</strong> The server has no queue state. Check that EMBER_QUEUE_STATE is set for the Spark server and points to the queue, then choose Refresh.",true);
 else if(jobsError)out+=note("<strong>Offline.</strong> Spark could not reach the job queue ("+esc(jobsError)+")."+(data?" Showing the snapshot from "+esc(clock(now))+".":""),true);
 if(!data)return out;
 if(data.dispatcher==="stopped")out+=note("<strong>Dispatcher stopped.</strong> Queued jobs stay queued until the dispatcher runs again.",true);
 else if(data.dispatcher!=="running")out+=note("<strong>Dispatcher state unknown.</strong> Ranks and states may be out of date.",true);
 if(data.timed)out+=note("<strong>Timing in progress.</strong> Run pages pause live updates while a timed job runs.","info");
 return out;
}
function jobsPage(data,now){
 const list=Array.isArray(data?.jobs)?data.jobs:[];
 const head='<div class="pagehead jobshead"><div><h1>Jobs</h1><p>'+(data?"Snapshot at "+esc(clock(now))+" · dispatcher "+esc(data.dispatcher??"unknown"):"No snapshot")+'</p></div><button class="btn" id="jobsrefresh">Refresh</button></div>';
 if(!data)return head+jobNotes(data,now)+(jobsError==="HTTP 503"?"":empty("Job queue unavailable","Check that the local Spark server is running, then choose Refresh."));
 const by={running:[],ready:[],waiting:[],final:[]};
 for(const j of list)by[jobClass(j)].push(j);
 by.ready.sort((a,b)=>a.position-b.position);
 const cols=[["Rank",""],["Job",""],["Title · by",""],["Repository · revision",""],["Kind · GPU",""],["State",""],["Elapsed",""],["Reason","reason"]];
 const row=(j,cls)=>[
  cls==="ready"?'<b>#'+fmt(j.position,0)+'</b>':'<span class="muted">—</span>',jobLink(j.id),
  '<span class="jt">'+esc(j.title)+'</span><small>'+esc(j.by)+(j.release?' · release '+esc(j.release):"")+'</small>',
  '<code>'+esc(j.repo)+'</code><small><code title="'+esc(j.rev)+'">'+esc(j.rev==null?null:String(j.rev).slice(0,10))+'</code></small>',
  esc(j.kind)+'<small>'+jobGpu(j.gpu)+'</small>',jobBadge(j,cls),jobElapsed(j,cls,now)+(cls==="final"&&j.finished?'<small>'+stamp(j.finished)+'</small>':""),
  [j.reason?esc(j.reason):"",j.after?.length?'<small>After '+j.after.map(jobLink).join(", ")+'</small>':"",j.verdict?'<small>Verdict '+esc(j.verdict)+'</small>':""].filter(Boolean).join("")||"—"];
 const section=(cls,label,sub)=>by[cls].length?panel(title(label+' <span class="count">'+by[cls].length+'</span>',sub?'<small class="muted">'+sub+'</small>':"")+table(cols,by[cls].map(j=>row(j,cls)),"jobs"),"jobsec"):"";
 const counts=Object.entries(by).map(([k,v])=>v.length+" "+(k==="final"?"recent":k)).join(" · ");
 return head+jobNotes(data,now)+(list.length?'<p class="fcount jobcounts">'+counts+'</p>'+
  section("running","Running")+section("ready","Ready","Dispatch order at "+esc(clock(now))+". Ranks change as jobs start or arrive.")+
  section("waiting","Waiting","Queued without a rank until the listed reason clears.")+section("final","Recent"):
  empty("No jobs","The queue has no running, queued or recent jobs."));
}
function jobPage(id,data,now){
 const head='<div class="pagehead jobshead"><div><h1>'+esc(id)+'</h1></div><button class="btn" id="jobsrefresh">Refresh</button></div>';
 if(jobsMissing)return head+empty("Job not found","The queue has no job with this ID. It may have aged out of the recent list.",'<a href="/?jobs">All jobs</a>');
 const j=(Array.isArray(data?.jobs)?data.jobs:[]).find(x=>x.id===id);
 if(!j)return head+jobNotes(data,now)+(data?empty("Job not found","The server answered without this job.",'<a href="/?jobs">All jobs</a>'):jobsError==="HTTP 503"?"":empty("Job unavailable","Choose Refresh when the local server is back."));
 const cls=jobClass(j),runList=Array.isArray(j.runs)?j.runs:[];
 const attempt=r=>'<a class="rid" href="/?'+esc(new URLSearchParams({job:j.id,run:r}))+'" title="'+esc(r)+'">'+runLabel(String(r))+'</a>';
 const row=(k,v)=>'<dt>'+k+'</dt><dd>'+v+'</dd>';
 return '<div class="runhead"><div class="rh1"><h1>'+esc(j.id)+'</h1>'+jobBadge(j,cls)+'<span class="chip">'+esc(JOB_CLASS[cls])+'</span><span class="grow"></span><button class="btn" id="jobsrefresh">Refresh</button></div>'+
  '<p class="jobtitle">'+esc(j.title)+'</p>'+
  facts([["Submitted by",esc(j.by)],["Kind",esc(j.kind)],["GPU",jobGpu(j.gpu)],["Release",j.release?esc(j.release):""],["Rank",esc(jobRank(j,cls,now))],["Elapsed",esc(jobElapsed(j,cls,now))],["Verdict",j.verdict?esc(j.verdict):""]])+'</div>'+
  jobNotes(data,now)+
  '<div class="grid2 jobgrid">'+panel(title("Queue")+'<dl>'+row("State",esc(j.state))+row("Class",esc(JOB_CLASS[cls]))+row("Rank",esc(jobRank(j,cls,now)))+row("After",j.after?.length?j.after.map(jobLink).join(", "):"—")+row("Reason",esc(j.reason||null))+row("Submitted",stamp(j.submitted))+row("Started",stamp(j.started))+row("Finished",stamp(j.finished))+'</dl>')+
  panel(title("Source and results")+'<dl>'+row("Repository",'<code>'+esc(j.repo)+'</code>')+row("Revision",'<code>'+esc(j.rev)+'</code>')+row("Results",j.results?'<code>'+esc(j.results)+'</code>':"—")+row("Verdict",esc(j.verdict||null))+'</dl>')+'</div>'+
  panel(title("Attempts",'<small class="muted">Runs recorded for this job</small>')+(runList.length?table([["Run",""]],runList.map(r=>[attempt(r)]),"linked"):'<p class="muted">No run directories recorded for this job.</p>'),"provenance");
}
function renderJobs(){
 const id=params().get("jobs")||"",focus=document.activeElement?.id;
 document.title="Spark · "+(id||"Jobs");
 $("crumbs").innerHTML='<a href="/">Runs</a><span>/</span>'+(id?'<a href="/?jobs">Jobs</a><span>/</span><b>'+esc(id)+'</b>':'<b>Jobs</b>');
 $("heading").innerHTML="";$("tabs").innerHTML="";$("basepick").innerHTML="";$("tabrow").hidden=true;$("banner").innerHTML="";
 $("content").innerHTML=id?jobPage(id,jobsData,jobsAt):jobsPage(jobsData,jobsAt);
 const d=jobsData?.dispatcher;
 $("status").textContent=jobsError==="HTTP 503"?"Queue not configured":jobsError?"Offline":jobsMissing?"Not found":d==="running"?"Snapshot "+clock(jobsAt):d==="stopped"?"Dispatcher stopped":"Dispatcher unknown";
 $("status").className=!jobsError&&d==="running"?"on":"";
 if(focus&&$(focus))$(focus).focus();
}
async function loadJobs(){
 if(jobsBusy)return;
 jobsBusy=true;
 const id=params().get("jobs")||"";
 $("status").textContent="Loading";$("status").className="";
 try{
  const res=await fetch(id?"/api/jobs?"+new URLSearchParams({id}):"/api/jobs",{cache:"no-store"});
  if(id&&res.status===404){jobsMissing=true;jobsData=null;jobsError=""}
  else{
   if(!res.ok)throw Error("HTTP "+res.status);
   jobsData=await res.json();jobsMissing=false;jobsError="";
  }
  jobsAt=Date.now();
 }catch(e){jobsError=e.message||"network error";console.error(e)}
 finally{jobsBusy=false}
 renderJobs();
}

window.addEventListener("resize",()=>charts.forEach(plot));
if(jobsMode){
 $("filter").hidden=true;$("pause").hidden=true;$("jobsnav").setAttribute?.("aria-current","page");
 loadJobs();
}else{
 refresh();setInterval(()=>{if(!paused&&!document.hidden)refresh()},3000);
}

// Poll the actual served assets. A live data refresh alone cannot replace
// JavaScript that a tab loaded before the local server was upgraded.
if(document.currentScript&&!jobsMode){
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
    if(baseParam)url.searchParams.set("base",baseParam);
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
