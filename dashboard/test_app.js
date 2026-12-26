// Run with node dashboard/test_app.js. No browser or network required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

const elements = {};
const ctx = {
  document: { getElementById: id => elements[id] ??= {}, documentElement: { dataset: {} }, addEventListener() {}, querySelector() {} },
  window: { addEventListener() {} },
  addEventListener() {},
  localStorage: { getItem: () => null, setItem() {} },
  location: { search: "?run=next&tab=gpu" },
  URLSearchParams,
  fetch: async () => ({ ok: true, json: async () => [] }),
  setInterval() {}, console
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(__dirname, "app.js"), "utf8"), ctx);
assert.equal(vm.runInContext("query().toString()", ctx), "run=next&tab=gpu");
const train = {kind:"metric", split:"train", epoch:1, samples:50000, elapsed_s:4, loss:2.5};
const val = {kind:"metric", split:"val", epoch:1, map50:0.215, ap50:{Dog:0.25}};
const detection = ctx.training([train,val,{...val,epoch:3,map50:0.25}]);
assert.match(detection,/Validation mAP50/);
assert.match(detection,/Dog/);
assert.match(detection,/12,500/);
assert.match(detection,/Best validation mAP50 &nbsp; 25%/);
assert.equal(vm.runInContext("charts[1].x.join()", ctx), "1,3");
const classification = ctx.training([{...train,accuracy:0.7,samples_per_s:100}]);
assert.match(classification,/Accuracy/);
assert.match(classification,/Cross-entropy loss/);
assert.doesNotMatch(classification,/mAP50/);
assert.equal(vm.runInContext("charts.at(-1).series[0][0]", ctx), 100);
setImmediate(() => assert.match(elements.content.innerHTML, /Waiting for this run/));

const profile = ctx.training([
  {kind:"run",config:{model:"quality-grid"}},
  {...train,step:1,traced:false},{...train,step:2,traced:true}
]);
assert.match(profile,/1 warmup steps/);
assert.equal(vm.runInContext("charts.at(-1).axis",ctx),"Step");
assert.match(ctx.training([{...val,split:"test"}]),/Test AP50 by class/);

const run={kind:"run",timestamp:"2026-12-16T12:00:00Z"};
const test={...val,split:"test",timestamp:run.timestamp};
const start=Date.parse(run.timestamp);
assert.equal(ctx.runStatus([]),"Capture");
assert.equal(ctx.runStatus([run],start+29999),"In progress");
assert.equal(ctx.runStatus([run],start+30000),"Possibly interrupted");
assert.equal(ctx.runStatus([run,train]),"No end event");
assert.equal(ctx.runStatus([run,test]),"Completed");
assert.equal(ctx.runStatus([run,train,test],start+30000),"Possibly interrupted");
assert.equal(ctx.runStatus([run,{kind:"end"}]),"Completed");
for(const [label,values] of [
  ["Completed",[0,"0","passed",null,"completed"]],
  ["Failed",[1,"1",2,"failed","error"]],
  ["Interrupted",["interrupted","cancelled",130,"143",-2,-15]],
  ["Unknown status",["pending",false,""]]
]){
  for(const status of values)assert.equal(ctx.runStatus([run,test,{kind:"end",status}]),label);
}
assert.equal(ctx.runStatus([run,{kind:"end",status:0},{kind:"end",status:1}]),"Failed");
assert.doesNotMatch(ctx.training([run],null,"Failed"),/Waiting/);
const v2={...run,schema:2};
for(const status of [undefined,null,"passed",0,"0","Completed"]){
  assert.equal(ctx.runStatus([v2,test,{kind:"end",status}]),"Unknown status");
}
assert.equal(ctx.runStatus([v2,test],start+1),"In progress");
assert.equal(ctx.runStatus([v2,{kind:"end",status:"failed"}]),"Failed");
assert.equal(ctx.runStatus([v2,{kind:"end",status:"completed"},train]),"Invalid end");
assert.equal(ctx.runStatus([{...v2,schema:3},{kind:"end"}]),"Unsupported schema");
const excluded=ctx.controlsView({},[{id:"group/c&1",excluded:"Different seed",end_status:"completed"}],[]);
assert.match(excluded,/group%2Fc%261/);
assert.match(excluded,/Different seed/);
assert.doesNotMatch(excluded,/Steady windows/);

const inference = {...val,samples:100,elapsed_s:1,inference_s:[.02,.08],detections:20,true_positives:4};
assert.equal(ctx.inferenceSpeed(inference),1000);
const measures=ctx.numericFields(inference);
assert.equal(measures.get("fp"),16);
assert.equal(measures.get("ap50.Dog"),.25);
assert.equal(measures.get("fp_per_image"),.16);
assert.equal(measures.get("samples_per_s"),100);
const explorer=ctx.metricExplorer([train,inference],[]);
assert.match(explorer,/Inference \(images\/s\)/);
assert.match(explorer,/Original JSON/);
assert.match(explorer,/AP50 \/ Dog/);

ctx.metricExplorer([{kind:"run",config:{batch:16}}],[]);
ctx.metricExplorer([{kind:"run",config:{batch:16}},train],[]);
assert.equal(vm.runInContext("charts.at(-1).series[0][0]",ctx),12500);

// Jobs view, job-scoped runs and the timing pause, each in a fresh page context.
function boot(search,respond){
  const els={filter:{value:""},content:{querySelectorAll:()=>[]}},calls=[],timers=[];
  const page={
    document:{getElementById:id=>els[id]??={},documentElement:{dataset:{}},addEventListener(){},querySelector(){}},
    window:{addEventListener(){}},addEventListener(){},localStorage:{getItem:()=>null,setItem(){}},
    location:{search,pathname:"/"},URLSearchParams,console:{error(){}},
    history:{pushState(){},replaceState(){}},
    fetch:async url=>{calls.push(url);return respond(url)},
    setInterval:(...a)=>timers.push(a),setTimeout(){}
  };
  vm.createContext(page);
  vm.runInContext(fs.readFileSync(path.join(__dirname,"app.js"),"utf8"),page);
  return {page,els,calls,timers};
}
const reply=(body,status=200)=>({ok:status<300,status,json:async()=>body});
const settle=()=>new Promise(r=>setImmediate(r));
const hostile='<img src=x onerror="alert(1)">';
const job=(id,o)=>({id,by:"nico",title:"Train "+id,repo:"ember",rev:"0123456789abcdef",kind:"train",gpu:true,release:null,state:"queued",position:null,after:[],reason:"",submitted:"2026-12-26T10:00:00Z",started:null,finished:null,results:"/tmp/r",runs:[],verdict:null,...o});
(async()=>{
  const list={dispatcher:"stopped",timed:true,jobs:[
    job("j0001",{state:"running",started:"2026-12-26T10:05:00Z",title:hostile}),
    job("j0003",{position:2}),job("j0002",{position:1,by:hostile}),
    job("j0004",{after:["j0001"],reason:"waiting for j0001 "+hostile}),
    job("j0005",{state:"failed",started:"2026-12-26T09:00:00Z",finished:"2026-12-26T09:30:00Z",verdict:hostile}),
    job("j0006",{state:"blocked",after:["j0005"]})]};
  const jobs=boot("?jobs",()=>reply(list));
  await settle();
  assert.deepEqual(jobs.calls,["/api/jobs"]);
  assert.equal(jobs.timers.length,0,"Jobs view never polls");
  const html=jobs.els.content.innerHTML;
  assert.doesNotMatch(html,/<img/);
  assert.match(html,/&lt;img src=x onerror=&quot;alert\(1\)&quot;&gt;/);
  assert.ok(["Running","Ready","Waiting","Recent"].map(s=>html.indexOf("<h2>"+s)).every((v,i,a)=>v>=0&&(!i||v>a[i-1])));
  assert.ok(html.indexOf('href="/?jobs=j0002"')<html.indexOf('href="/?jobs=j0003"'),"ready jobs follow their rank");
  assert.match(html,/#1/);
  assert.match(html,/Dispatcher stopped/);
  assert.match(html,/Timing reservation active/);
  assert.match(html,/Took 30 min/);
  assert.ok(html.indexOf("Blocked")>html.indexOf("<h2>Recent"));
  assert.match(html,/After <a class="rid" href="\/\?jobs=j0001">/);
  assert.equal(jobs.els.filter.hidden,true);
  assert.equal(jobs.els.pause.hidden,true);
  jobs.page.loadJobs();await settle();
  assert.equal(jobs.calls.length,2,"Refresh fetches once on demand");

  const detail=boot("?jobs=j0007",()=>reply({dispatcher:"running",timed:false,jobs:[job("j0007",{position:3,runs:["grp/run&1"]})]}));
  await settle();
  assert.deepEqual(detail.calls,["/api/jobs?id=j0007"]);
  assert.match(detail.els.content.innerHTML,/href="\/\?job=j0007&amp;run=grp%2Frun%261"/);
  assert.match(detail.els.content.innerHTML,/#3 at /);
  assert.match(detail.els.status.textContent,/^Snapshot/);
  const missing=boot("?jobs=j9999",()=>reply({},404));
  await settle();
  assert.match(missing.els.content.innerHTML,/Job not found/);
  const unset=boot("?jobs",()=>reply({},503));
  await settle();
  assert.match(unset.els.content.innerHTML,/EMBER_QUEUE_STATE/);
  const offline=boot("?jobs",()=>{throw Error("refused")});
  await settle();
  assert.equal(offline.els.status.textContent,"Offline");
  assert.match(offline.els.content.innerHTML,/Offline/);

  // A run opened from a job sends job= on every request and keeps it in its links.
  const files={"metrics.jsonl":"1-2"},scoped=boot("?job=j0007&run=grp/a&tab=controls",url=>url.startsWith("/api/runs")?
    reply([{id:"grp/a",files,splits:["train"]},{id:"grp/c",files,control_for:"grp/a"}]):reply(url.startsWith("/api/file")?{events:[],skipped:0}:[]));
  await settle();await settle();
  assert.ok(scoped.calls.length>=3&&scoped.calls.every(u=>/[?&]job=j0007(&|$)/.test(u)),scoped.calls.join());
  assert.equal(vm.runInContext("query().toString()",scoped.page),"job=j0007&run=grp%2Fa&tab=controls");
  assert.match(scoped.els.content.innerHTML,/href="\?job=j0007&amp;run=grp%2Fc&amp;tab=controls"/);
  assert.match(scoped.els.crumbs.innerHTML,/href="\/\?jobs=j0007"/);
  vm.runInContext('go("grp/c")',scoped.page);
  assert.equal(vm.runInContext("query().toString()",scoped.page),"job=j0007&run=grp%2Fc&tab=controls");
  vm.runInContext('go("")',scoped.page);
  assert.equal(vm.runInContext("jobParam",scoped.page),"");

  // HTTP 423 from the Runs API pauses live and asset updates until the user resumes.
  let locked=true;
  const timed=boot("?run=a",()=>locked?reply({},423):reply([]));
  await settle();
  assert.equal(vm.runInContext("paused&&timing",timed.page),true);
  assert.equal(timed.els.status.textContent,"Paused for timing");
  assert.match(timed.els.banner.innerHTML,/id="resume"/);
  assert.match(timed.els.banner.innerHTML,/href="\/\?jobs"/);
  const before=timed.calls.length;
  for(const [tick] of timed.timers)tick();
  await settle();
  assert.equal(timed.calls.length,before,"no polling while paused for timing");
  locked=false;timed.els.pause.onclick();await settle();
  assert.equal(vm.runInContext("paused||timing",timed.page),false);
  assert.equal(timed.els.banner.innerHTML,"");

  // The reservation can start after the run list arrives, during baseline lookup.
  locked=true;
  const mid=boot("?run=a",url=>url.startsWith("/api/baselines")?reply([],locked?423:200):reply([{id:"a",files:{},splits:["train"]}]));
  await settle();
  assert.equal(mid.els.status.textContent,"Paused for timing");
  locked=false;mid.els.pause.onclick();await settle();
  assert.equal(mid.calls.filter(u=>u.startsWith("/api/baselines")).length,2);
})().catch(e=>{console.error(e);process.exitCode=1});
