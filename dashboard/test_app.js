// Run with node dashboard/test_app.js. No browser or network required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

const elements = {};
const ctx = {
  document: { getElementById: id => elements[id] ??= {} },
  window: { addEventListener() {} },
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
