const $ = id => document.getElementById(id);
const query = new URLSearchParams(location.search);
const gaps = new Set(["weak","insufficient","skipped","unavailable","rejected"]);
const alerts = new Set(["deficit","weak_motion","missing","excess","opposed","failed","misdirected"]);
const needsReview = row => ["regressed","lost"].includes(row.change) || alerts.has(row.current?.status);
const human = s => (s || "").replaceAll("_"," ").replace(/\.([LR])$/, " · $1");
const numeric = n => Number.isFinite(n) ? n.toFixed(2) : "—";
const sizes = {detail840:"Relief · 0.84 mm",width_active:"Posed width",width_rest:"Rest width",width_change:"Width change",relief_mm:"Depth relief",blocked:"Occluded",displaced:"Absent on ray",turn_deg:"Surface turn",range_mm:"Depth",movement:"Skin travel",rest_angle:"Rest angle",overlap:"Overlap",p95_edge_mm:"Edge p95",mean_edge_mm:"Mean edge",dx:"Horizontal shift",dy:"Vertical shift"};
const words = s => sizes[s] || human(s);
let study, data, selected, stage = "after", list, rows;
let loadId = 0;
let fine = query.get("plate")==="detail";

async function get(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error("Could not verify " + path + " (" + response.status + ")");
  return response.json();
}
function setQuery(key,value) {
  if (value) query.set(key,value);
  else query.delete(key);
}
function choice(id,key,fallback) {
  const values=Array.from($(id).options, o=>o.value);
  const preferred=query.get(key);
  $(id).value=values.includes(preferred)?preferred:fallback;
}
function matrix() {
  const metric=$("overviewMetric").value;
  const subset=rows.filter(r=>!metric || r.channel===metric);
  const zones=Array.from(new Set(subset.map(r=>r.zone))).sort();
  const map=$("map");
  map.replaceChildren();
  const head=map.createTHead().insertRow();
  for(const name of ["Region",...list.map(v=>v.split("/").map(human).join(" / "))]){
    const cell=document.createElement("th");
    cell.scope="col";
    cell.textContent=name;
    head.append(cell);
  }
  const body=map.createTBody();
  for(const zone of zones) {
    const row=body.insertRow();
    row.insertCell().textContent=human(zone);
    for(const key of list) {
      const bucket=subset.filter(r=>r.zone===zone && r.sample===key);
      const cell=row.insertCell();
      if(!bucket.length)continue;
      const worse=bucket.filter(r=>["regressed","lost"].includes(r.change)).length;
      const n=bucket.filter(r=>r.current?.error!=null).length;
      const flagged=bucket.filter(r=>r.current?.error!=null && needsReview(r)).length;
      const button=document.createElement("button");
      button.className=worse?"bad":flagged?"flag":!n?"empty":"";
      button.dataset.key=key;
      button.dataset.zone=zone;
      button.setAttribute("aria-current",String(key===selected && human(zone)===$("region").value));
      button.setAttribute("aria-label",key+" "+human(zone)+", "+flagged+" flags across "+n+" measured, "+worse+" worse or lost");
      button.textContent=(n?flagged+" / "+n:"—")+(worse?" ↑"+worse:"");
      button.title=bucket.map(r=>words(r.channel)+" · "+human(r.current?.status||"unavailable")+" · "+human(r.change)).join("\n");
      button.onclick=()=>{
        $("overview").open=false;
        $("metric").value=metric;
        $("region").value=human(zone);
        $("status").value="all";
        select(key);
        $("visual").scrollIntoView({block:"center"});
      };
      cell.append(button);
    }
  }
  $("overviewStats").textContent=zones.length+" regions    /    "+list.length+" views    /    "+subset.filter(needsReview).length+" flags";
}
let layout;
function framing(mode,keep=false) {
  if (!["whole","width","native"].includes(mode)) mode="whole";
  const height=$("visual").scrollHeight;
  const position=height?$("visual").scrollTop/height:0;
  layout=mode;
  $("visual").className=mode;
  for(const k of ["whole","width","native"])$(k).setAttribute("aria-pressed",k===layout);
  $("visual").scrollTop=keep?position*$("visual").scrollHeight:0;
  $("visual").scrollLeft=0;
}
function jump() {
  const sample=data[stage].cases[selected];
  if (!sample.plate)return;
  const order=sample.chart_order || [];
  const wanted=$("region").value.toLowerCase().trim();
  const index=order.findIndex(k=>human(k).toLowerCase()===wanted);
  $("chart").value=index>=0?order[index]:"";
  const path=$("plate").getAttribute("src");
  $("plate").decode().then(()=>{
    if (path!==$("plate").getAttribute("src") || data[stage].cases[selected]!==sample)return;
    const port=$("visual"),img=$("plate");
    if (index<0 || layout==="whole") {
      port.scrollTop=0;return;
    }
    const ratio=img.clientWidth/img.naturalWidth;
    port.scrollTop=Math.max(0,(560+122*index)*ratio-14);
  }).catch(()=>{});
}
function focusFilter() {
  for (const cell of $("map").querySelectorAll("button"))
    cell.setAttribute("aria-current",String(cell.dataset.key===selected&&human(cell.dataset.zone)===$("region").value));
  renderTable();
  updateAddress();
}

function updateAddress() {
  query.set("study", study.key);
  query.set("case", selected);
  query.set("stage",stage);
  setQuery("region",$("region").value);
  setQuery("status",$("status").value==="all"?"":$("status").value);
  setQuery("metric",$("metric").value);
  setQuery("zoom",layout);
  setQuery("plate",fine?"detail":"");
  setQuery("map",$("overview").open?"open":"");
  setQuery("measure",$("overviewMetric").value);
  history.replaceState(null,"","?"+query);
}
function options(control, choices) {
  control.replaceChildren(...choices.map(([key,name]) => new Option(name,key)));
}
function renderTable() {
  const filter = $("region").value.trim().toLowerCase();
  const status = $("status").value, measure = $("metric").value;
  const subset = rows.filter(r => r.sample === selected && (!measure || r.channel === measure)
    && human(r.zone).toLowerCase().includes(filter)
    && (status==="all" || (status==="attention" && needsReview(r)) ||
      (status==="gaps" && gaps.has(r.current?.status)) || r.change === status));
  const table = $("metrics");
  table.replaceChildren();
  for (const r of subset) {
    const row = table.insertRow();
    const meta = r.current || r.previous, detail = r.current?.details;
    const series = [human(r.zone),words(r.channel)+(meta.unit?" · "+meta.unit:""),
      numeric(detail?.observed),numeric(detail?.mesh),numeric(r.previous?.error),numeric(r.current?.error),
      r.current ? Math.round(r.current.coverage*100)+"%" : "—", human(r.current?.status || "unavailable"),human(r.change || "—")];
    for (const value of series) row.insertCell().textContent=value;
    row.cells[7].className = alerts.has(r.current?.status) ? "warn" : gaps.has(r.current?.status)?"muted":"";
    row.cells[8].className = r.change || "";
    if (detail) row.title = Object.entries(detail).map(([k,v])=>human(k)+"   "+(typeof v==="object"?JSON.stringify(v):v)).join("\n");
  }
  if (!subset.length) {
    const cell=table.insertRow().insertCell();
    cell.colSpan=9;
    cell.textContent="No measurements match these filters.";
  }
  $("notes").textContent=study.kind==="face"
    ? "Surface turn and depth compare the same camera rays before and after the action. Skin travel follows visible material points. Error includes direction, so similar magnitudes can still disagree. Weak signals and missing evidence cannot establish a match. Values always describe the candidate."
    : study.kind==="eye" ? "Gold follows the estimated lid outline. Grey-blue is a mirrored estimate. Turquoise is visible globe and purple is the exposed inner lid. The crosses show reference and mesh pupil centres. Compare the rest fit separately from the upper and lower margin motion."
    : ["frequency","fixture"].includes(study.kind) ? "Switch to Fine relief for the smaller folds. The signed maps show one component of the change in surface direction. The score uses both components at the same camera rays. The normal and depth estimates come from the reference images. Weak signals and rejected views remain unverified. Hover over a row for the observed and modelled scale, agreement and uncertainty."
    : study.kind==="mouth" ? "The upper row compares the photo and reopened mesh. Below it, dim areas indicate mirror disagreement. In Overlap rows, observed and mesh are projected areas in mm². Error is one minus Dice, so zero means the visible regions coincide. Hover for signed shifts and unrounded area estimates. The lining and lip limits are approximate. Occlusion measures hidden material. Absent on ray measures pixels with no such material even behind the skin."
    : study.kind==="pose" ? "The gold skeleton shows the requested motion. Mint marks image joints. Positive length differences mean the image looks longer. Short or rejected segments cannot establish tissue shape. These angles are projections."
    : study.kind==="body" ? "The surface charts follow measured joints at fixed transverse scale. Turn and depth relief remove average tilt. Width requires visible, paired outline crossings. Weak rows and disagreements between cameras need review. The outfit is part of the observed surface."
    : "Read errors with their units and coverage. Missing measurements cannot establish a match. Values always describe the candidate.";
}
function view(side) {
  stage = data[side]?.cases[selected] ? side : (data.after.cases[selected] ? "after" : "before");
  const sample=data[stage].cases[selected];
  const [pose,bearing]=selected.split("/");
  $("title").textContent=human(pose)+"   /   "+human(bearing);
  for (const x of ["before","after"]) {
    $(x).hidden=!data[x]?.cases[selected];
    $(x).setAttribute("aria-pressed",x===stage);
    $(x).textContent=(x==="before"?"Earlier · ":"Candidate · ")+(data[x]?.stage||"");
  }
  $("scaleChoice").hidden=!sample.detail;
  $("fine").setAttribute("aria-pressed",!!sample.detail&&fine);
  $("anatomy").setAttribute("aria-pressed",!fine||!sample.detail);
  $("open").hidden=!sample.plate;
  $("message").hidden=!!sample.plate;
  $("message").textContent=sample.rejected || "No plate for this comparison.";
  if (sample.plate) {
    const path="/run/"+study[stage].label+"/"+(fine&&sample.detail?sample.detail:sample.plate);
    $("open").href=path;
    $("plate").src=path;
    $("plate").alt=human(pose)+", "+human(bearing)+", "+data[stage].stage;
  }
  const order=sample.chart_order || [];
  $("chartLabel").hidden=!order.length;
  options($("chart"),[["","Full pose"],...order.map(z=>[z,human(z)])]);
  document.querySelector(".plateTools").hidden=!sample.plate;
  jump();
  const metrics = rows.filter(r=>r.sample===selected);
  const number=change=>metrics.filter(r=>r.change===change).length;
  $("caption").textContent=[study.actor+" · "+study.split,
    ...(sample.residual_mm!=null?["Median registration residual "+numeric(sample.residual_mm)+" mm"]:[]),
    ...(study.before?[number("regressed")+" regressed",number("lost")+" lost coverage",number("improved")+" improved"]:[]),
    metrics.filter(r=>gaps.has(r.current?.status)).length+" weak or unavailable"].join("     /     ");
  updateAddress();
}
function select(key) {
  selected=key;
  for (const button of $("cases").children) button.setAttribute("aria-pressed",button.dataset.key===key);
  view(stage);
  focusFilter();
}
async function load(id) {
  const requestId=++loadId;
  const match=await get("/pair/"+id);
  const [after,before]=await Promise.all(["after","before"].map(k=>match[k]?get("/run/"+match[k].label+"/report.json"):null));
  if (requestId!==loadId)return;
  if (study&&study.key!==match.key)for(const k of ["measure","region","status","metric","zoom"])query.delete(k);
  study=match;
  data={before,after};
  $("scope").textContent=after.actor+" · "+after.split+" · "+after.asset.slice(0,9);
  $("study").value=id;
  const info=study.changes?.rows||{};
  const priority=r=>({lost:0,regressed:1}[r.change]??(needsReview(r)?2:r.change==="improved"?3:gaps.has(r.current?.status)?5:4));
  rows=Object.keys({...before?.rows,...after.rows}).map(k=>{
    const [a,v,zone,channel]=k.split("/");
    return {sample:a+"/"+v,zone,channel,current:after.rows[k],previous:before?.rows[k],change:info[k]?.change};
  }).sort((a,b)=>priority(a)-priority(b));
  const channels=Array.from(new Set(rows.map(r=>r.channel))).sort();
  options($("metric"),[["","All measures"],...channels.map(s=>[s,words(s)])]);
  list=Object.keys({...before?.cases,...after.cases});
  $("count").textContent=list.length+" cases";
  $("region").value=query.get("region")||"";
  choice("metric","metric","");
  choice("status","status","all");
  options($("overviewMetric"),[["","All measures"],...channels.map(s=>[s,words(s)])]);
  choice("overviewMetric","measure","");
  $("overview").open=query.get("map")==="open";
  framing(query.get("zoom")||(["body","mouth"].includes(match.kind)?"width":"whole"));
  $("cases").replaceChildren(...list.map(key=>{
    const btn=document.createElement("button"), name=document.createElement("span"), count=document.createElement("small");
    const problems=rows.filter(r=>r.sample===key && needsReview(r)).length;
    btn.dataset.key=key;
    btn.onclick=()=>select(key);
    name.textContent=key.split("/").map(human).join("   /   ");
    const rejected=!!after.cases[key]?.rejected;
    count.textContent=rejected?"skipped":String(problems);
    count.className=problems?"warn":"muted";
    count.title="Flags for review, including regressions and coverage loss";
    btn.append(name,count);
    return btn;
  }));
  select(list.includes(query.get("case"))?query.get("case"):list[0]);
  matrix();
}
function failure(e) {
  $("error").hidden=false;
  $("error").textContent=e.message;
}
async function start() {
  const all=await get("/list");
  if (!all.length) throw Error("No inspection runs published yet.");
  options($("study"),all.map(row=>[row.key,[row.actor,row.key,row.stage].join(" · ")]));
  $("study").onchange=()=>load($("study").value).catch(failure);
  for(const k of ["before","after"]) $(k).onclick=()=>view(k);
  for(const k of ["region","status","metric"]) $(k).oninput=()=>{
    focusFilter();
    if(k==="region") jump();
  };
  $("fine").onclick=()=>{fine=true;view(stage);updateAddress()};
  $("anatomy").onclick=()=>{fine=false;view(stage);updateAddress()};
  $("chart").onchange=()=>{
    $("region").value=human($("chart").value);
    if(layout==="whole")framing("width");
    $("status").value="all";
    focusFilter();
    jump();
  };
  $("overviewMetric").onchange=()=>{matrix();updateAddress()};
  $("overview").ontoggle=()=>{if(study&&selected)updateAddress()};
  for(const k of ["whole","width","native"]) $(k).onclick=()=>{framing(k,true);updateAddress();jump()};
  $("plate").onerror=()=>failure(Error("Cannot verify image. Check the local evidence."));
  stage=query.get("stage")==="before"?"before":"after";
  await load(all.find(r=>r.key===query.get("study"))?.key||all[0].key);
}
start().catch(failure);
