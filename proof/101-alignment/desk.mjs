const $ = id => document.getElementById(id);
const query = new URLSearchParams(location.search);
const gaps = new Set(["weak","insufficient","skipped","unavailable","rejected"]);
const alerts = new Set(["deficit","weak_motion","missing","excess","opposed","failed","misdirected"]);
const needsReview = row => ["regressed","lost"].includes(row.change) || alerts.has(row.current?.status);
const human = s => (s || "").replaceAll("_"," ").replace(/\.([LR])$/, " · $1");
const numeric = n => Number.isFinite(n) ? n.toFixed(2) : "—";
const sizes = {to_globe:"Nearest eye ray without lids",to_eye:"Nearest exposed eye",to_pupil:"Nearest visible pupil",centre:"Pupil centre",travel:"Skin travel",relative:"Relative to crown",paired:"Two-view support",lift:"Upward travel",lateral:"Horizontal length",vertical:"Vertical length",lateral3d:"Horizontal length in 3D",vertical3d:"Vertical length in 3D",source_conflict:"Source disagreement",rest_offset:"Neutral outline",posed_offset:"Posed outline",excursion:"Outline travel",detail840:"Relief · 0.84 mm",width_active:"Posed width",width_rest:"Rest width",width_change:"Width change",relief_mm:"Depth relief",blocked:"Occluded",displaced:"Absent on ray",turn_deg:"Surface turn",range_mm:"Depth",movement:"Skin travel",rest_angle:"Rest angle",overlap:"Overlap",p95_edge_mm:"Edge p95",mean_edge_mm:"Mean edge",dx:"Horizontal shift",dy:"Vertical shift"};
const words = s => {
  const match=/^(live|fixed|interval)(\d+)$/.exec(s);
  return match ? human(match[1])+" · L"+match[2] : sizes[s] || human(s);
};
let study, data, selected, stage = "after", list, rows;
let loadId = 0;
let fine = query.get("plate")==="detail";
let showFilm=query.has("frame");
let atFrame=Number(query.get("frame"))||1;
let filmCase="";
let metadata;
const film=$("film");
function clampFrame(f) {
  return Math.max(1,Math.min(metadata.duration,Math.round(f)||1));
}
function counter(f) {
  atFrame=clampFrame(f);
  $("position").textContent=atFrame+" / "+metadata.duration;
  $("scrub").value=String(atFrame);
}
function seek(f) {
  if (!metadata?.clip)return;
  film.pause();
  counter(f);
  if (film.readyState>=1)film.currentTime=(atFrame-1+0.12)/metadata.fps;
  updateAddress();
}
function exchange(sample) {
  const key=study.key+" "+selected;
  if (key!==filmCase) {
    if (filmCase || !query.has("frame"))atFrame=sample.frame||1;
    filmCase=key;
  }
  metadata=sample;
  const enabled=!!sample.clip;
  const watching=enabled&&showFilm;
  $("watch").hidden=!enabled;
  $("watch").textContent=watching?"Still image":"Motion";
  $("watch").setAttribute("aria-pressed",watching);
  $("reel").hidden=!watching;
  $("open").hidden=watching||!sample.plate;
  for (const id of ["whole","width","native"])$(id).hidden=watching;
  film.pause();
  if (!watching) {
    if (!enabled)showFilm=false;
    if(film.hasAttribute("src")){film.removeAttribute("src");film.load()}
    return;
  }
  $("filmError").hidden=true;
  const path="/run/"+study[stage].label+"/"+sample.clip;
  $("scrub").max=String(sample.duration);
  counter(atFrame);
  if(film.getAttribute("src")!==path)film.src=path;
  else seek(atFrame);
}
function showAt(f) {
  showFilm=true;
  atFrame=f;
  view(stage);
  $("visual").scrollIntoView({block:"center"});
}
film.onloadedmetadata=()=>{
  if (!showFilm||!metadata?.clip)return;
  if (Math.abs(film.duration*metadata.fps-metadata.duration)>.55){
    $("filmError").textContent="Unexpected take length. Check the movie and its ledger.";
    $("filmError").hidden=false;
    return;
  }
  film.playbackRate=Number($("rate").value);
  seek(atFrame);
};
film.ontimeupdate=()=>{
  if (metadata?.clip&&showFilm&&!film.seeking&&!film.paused)
    counter(Math.floor(film.currentTime*metadata.fps+.002)+1);
};
film.onplay=()=>{$("play").textContent="Pause"};
film.onpause=()=>{
  $("play").textContent="Play";
  if(showFilm&&metadata?.clip){
    if (!film.seeking&&film.readyState>1)counter(Math.floor(film.currentTime*metadata.fps+.002)+1);
    updateAddress();
  }
};
film.onerror=()=>{
  if(!film.hasAttribute("src"))return;
  $("filmError").textContent="Playback unavailable. Check MP4 support and the verified local clip.";
  $("filmError").hidden=false;
};
$("watch").onclick=()=>{showFilm=!showFilm;view(stage)};
$("play").onclick=()=>{
  if(film.paused)film.play().catch(e=>{if(e.name!=="AbortError")failure(e)});
  else film.pause();
};
$("backFrame").onclick=()=>seek(atFrame-1);
$("nextFrame").onclick=()=>seek(atFrame+1);
$("scrub").oninput=()=>seek(Number($("scrub").value));
$("rate").onchange=()=>{film.playbackRate=Number($("rate").value)};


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
        if (layout==="whole" && data[stage].cases[key]?.chart_order?.includes(zone))framing("width");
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
  exchange(sample);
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
    port.scrollTop=Math.max(0,((sample.chart_top??560)+(sample.chart_step??122)*index)*ratio-14);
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
  setQuery("frame",showFilm&&metadata?.clip?String(atFrame):"");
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
    && (human(r.zone).toLowerCase().includes(filter) || r.zone.toLowerCase().includes(filter))
    && (status==="all" || (status==="attention" && needsReview(r)) ||
      (status==="gaps" && gaps.has(r.current?.status)) || r.change === status));
  const table = $("metrics");
  const headers=table.closest("table").tHead.rows[0].cells;
  const interaction=study.kind==="interactions", sight=study.kind==="sight";
  const crossed = data[stage].rules==="neutral-projection-v1";
  const source = study.kind==="source" && !crossed;
  const titles = crossed ? ["Target", "Tested px", "Earlier miss", "Trial miss"]
    : study.kind==="projection" ? ["Yaw (°)", "Tested px", "Earlier %", "New %"]
    : study.kind==="support" ? ["Photo signal", "Mesh signal", "Old offset", "Max offset"]
    : source ? ["Rigid min", "Rigid max", "Recorded", "Trial"]
    : interaction ? ["Isolated RMS", "Combined RMS", "Earlier effect", "New effect"]
    : sight ? ["Blocked frames", "Bearing (°)", "Earlier blocked", "New blocked"]
    : ["Observed", "Candidate", "Earlier error", "New error"];
  titles.forEach((title,i)=>headers[i+2].textContent=title);
  table.replaceChildren();
  for (const r of subset) {
    const row = table.insertRow();
    const displayed=source&&stage==="before"?r.previous:r.current;
    const meta = displayed || r.current || r.previous, detail = displayed?.details;
    const paired = r.comparison?.common!==undefined ? r.comparison : null;
    const series = [human(r.zone),words(r.channel)+(meta.unit?" · "+meta.unit:""),
      numeric(crossed?(r.channel==="cavity"?0:100):source?detail?.low:interaction?detail?.isolated_rms:sight?detail?.blocked_frames:detail?.observed),
      numeric(crossed?displayed?.positive_px:source?detail?.high:interaction?detail?.combined_rms:sight?detail?.yaw:detail?.mesh),numeric(paired?paired.old:r.previous?.error),numeric(paired?paired.new:r.current?.error),
      displayed ? Math.round(displayed.coverage*100)+"%" : "—", human(displayed?.status || "unavailable"),human(r.change || "—")];
    for (const value of series) row.insertCell().textContent=value;
    row.cells[7].className = alerts.has(displayed?.status) ? "warn" : gaps.has(displayed?.status)?"muted":"";
    row.cells[8].className = r.change || "";
    if(data[stage]?.cases[selected]?.clip) {
      const current = r[stage==="before"?"previous":"current"]?.details;
      if(current?.frame) {
        const button=document.createElement("button");
        button.className="locate";
        button.textContent="F "+current.frame;
        button.title="Show this measurement on the "+stage+" take";
        button.onclick=()=>showAt(current.frame);
        row.cells[1].append(button);
      }
    }
    if (paired) {
      row.cells[6].textContent+=" · "+paired.common+" paired";
      row.cells[6].title=paired.dropped+" lost, "+paired.added+" new";
    }
    if (detail) row.title = Object.entries(detail).map(([k,v])=>human(k)+"   "+(typeof v==="object"?JSON.stringify(v):v)).join("\n");
  }
  if (!subset.length) {
    const cell=table.insertRow().insertCell();
    cell.colSpan=9;
    cell.textContent="No measurements match these filters.";
  }
  $("notes").textContent=crossed
    ? "Visible uses the first surface along each ray. Arch removes other tissue from the depth test. Enamel and Same give the percentage of reference pixels missed by any upper tooth and the assigned upper tooth respectively. Cavity counts projected enamel pixels inside the apparent opening. Lower misses are better. The labels are provisional. Both factors crosses cameras and shapes after bringing both heads into a common frame. The final column uses both changes."
    : source
    ? "Recorded and Trial use the same photographs. Projection measures the miss with each camera fixed. Predict view withholds that observation. Removing a common shift uses the other seams to test sensitivity. No shift is applied to the sculpt. Rigid min and max cover the same observations on two known meshes. Hover for offsets, tooth assignments and exclusions."
    : study.kind==="arch" ? "Green marks measured gaps. Orange marks projections with a single camera for the head and teeth. Each row on the right withholds all smile gaps at that angle. Lens saw view is a diagnostic with the original joint calibration retained. Omit contact estimates the curve without that gap in any image and locates it on the curve from the other angles. Predict uses a bite image at the same angle. The centre column changes one camera with fixed geometry. The last refits everything. Rows over the provisional six-pixel RMS target are marked for review. These are development tests. No camera or sculpt has been replaced."
    : study.kind==="pupil" ? "Green marks the dark core of a photographed pupil. Gold marks the centre of visible pupil pixels on the same eye in the reopened build. Camera angles are absolute yaw. Precam uses the earlier head. Fixedcam refines that trial with neutral surface fields. Postcam estimates a lens on the later head with fitted ears. Only the camera changes across columns. A hidden pupil fails visibility and has no centre measurement. Distances are in the image plane. Gaze, lid shape, head shape and camera can all affect this test."
    : study.kind==="projection" ? "The upper teeth rows measure missed reference pixels. Any accepts all upper teeth. Ordered permits the best one-to-one relabeling in order. Fixed counts from the incisors. Upper removes other tissues. Isolated removes other teeth as well. Individual ranks report off-ray misses, competing teeth and blockers. The first visible rank in a profile can be ambiguous. The rig numbers come from connected components in the reopened build."
    : study.kind==="support" ? "Offsets measure the peak relative to a seam in the same image. Both raw and mirrored estimates must agree. Contact strips appear in green when the normal test passes and orange when it fails. Signal is a horizontal normal turn in degrees or depth below the local chord in mm. The mesh control uses its own visible seams. This checks how a seam is measured. It cannot certify tooth identity, absolute depth or a match to the photo."
    : study.kind==="face"
    ? "Surface turn and depth compare the same camera rays before and after the action. Skin travel follows visible material points. Error includes direction, so similar magnitudes can still disagree. Weak signals and missing evidence cannot establish a match. Values always describe the candidate."
    : study.kind==="clearance" ? "Fixed holds the neutral triangle layout through the action. Live uses the triangles Blender draws in the pose. Numbers count intersecting pairs, including hidden surfaces. The All row counts each pair once. Orange rings mark fixed crossings and red rings mark live crossings, at the same material patches on both faces. Hover over a row for parent quad identities and layer tests. Expected eye assembly and tooth-root contacts are separate."
    : study.kind==="mechanics" ? "Volume tracks enclosed shape with shared cuts. Compressed and stretched are percentages of material area with a principal length below 0.5 or above 1.65 times bind. Shrink and elongation show the shortfall or excess at the 3rd and 97th percentiles. Acceleration is centred on the measured frame relative to the moving joint. Select a frame number to inspect it. Switching revisions holds time. These checks do not infer muscle activation or test photographic agreement."
    : study.kind==="orbit" ? "The lower maps identify the first visible surface. Violet shows the lid, teal the visible eye, gold the first two bands inside and orange the deeper socket. Risk is the projected area of deep tissue or a recess greater than 3 mm. A smaller opening can hide a gap. Always check eyelid contours and blink contacts independently."
    : study.kind==="parallax" ? "The first two columns compare projected original photographs. The next two show a filtered normal component. Each value is correlation on blocks excluded from the shift search. Higher is better. Error uses one minus the unshifted correlation. A transverse miss survives the depth test. Inspect camera and gesture consistency before changing anatomy."
    : study.kind==="lines" ? "The gold points on the sculpt map show missing response, red shows a reversal, blue shows too much and violet shows motion on quiet skin. Turn compares changes in surface angle since rest. Observed gives the median magnitude, mesh the median response in the expected direction. Depth must agree with the turn before grading. Shoulders and continuity test nearby samples with the 75th percentile error."
    : study.kind==="eye" ? "Gold follows the estimated lid outline. Grey-blue is a mirrored estimate. Turquoise is visible globe and purple is the exposed inner lid. The crosses show reference and mesh pupil centres. Compare the rest fit separately from the upper and lower margin motion."
    : ["frequency","fixture"].includes(study.kind) ? "Switch to Fine relief for the smaller folds. The signed maps show one component of the change in surface direction. The score uses both components at the same camera rays. The normal and depth estimates come from the reference images. Weak signals and rejected views remain unverified. Hover over a row for the observed and modelled scale, agreement and uncertainty."
    : study.kind==="mouth" ? "The upper row compares the photo and reopened mesh. Below it, dim areas indicate mirror disagreement. In Overlap rows, observed and mesh are projected areas in mm². Error is one minus Dice, so zero means the visible regions coincide. Hover for signed shifts and unrounded area estimates. The lining and lip limits are approximate. Source checks flag disputed enamel and separate side contour errors at rest from motion errors. Occlusion measures hidden material. Absent on ray measures pixels with no such material even behind the skin."
    : study.kind==="pose" ? "The gold skeleton shows the requested motion. Mint marks image joints. Positive length differences mean the image looks longer. Short or rejected segments cannot establish tissue shape. These angles are projections."
    : study.kind==="markers" ? "The same rest location is followed separately in the photos and the mesh. Two-view support means another bearing agrees in one shared direction. Travel error uses both coordinates. Relative to crown subtracts median cranium travel in each. Check the anchor scatter and raw discrepancy before attributing motion to expression. Lift is positive upward, depth toward camera. Turn compares changes in the normal along each path. Length change above zero means stretch. Blue shows compression, gold stretch. The 3D estimate uses two depth readings of the same photo. Gaps and red conflicts require investigation. Hover for sample counts and vector details."
    : study.kind==="sight" ? "Blocked shows the highest percentage of the region obscured by the body, measured against the visible head alone at that instant. Blocked frames counts frames above 1%. A missing region has no isolated support. Both cameras stay in the results. Hover for the body parts in front and the original source frame."
    : study.kind==="interactions" ? "The body, face, both together and neither were evaluated on the same vertices. Effect shows the difference in expression caused by moving the body, measured in head coordinates. An interaction can be intentional. Inspect the chin and neck against the camera. Peak shows the worst point. P95 uses area weights. The first columns show the RMS length of each expression at the selected peak. Select a frame to replay it."
    : study.kind==="profiles" ? "Width measures both outline crossings. Depth and integrated normal slopes estimate the rise above each chord. Form reports tilt-adjusted rise as a percentage of width. Hover for the rigid replay and the response beyond that control. Changes compare the same stations in both versions. Weak or displaced sections cannot establish muscle motion."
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
    $(x).textContent=data[stage].rules==="neutral-projection-v1" ? (data[x]?.meta?.group||x)
      : study.kind==="source" ? (x==="before"?"Recorded cameras":"Trial cameras")
      : (x==="before"?"Earlier · ":"Candidate · ")+(data[x]?.stage||"");
  }
  $("scaleChoice").hidden=!sample.detail;
  $("fine").textContent=study.kind==="arch"?"Neutral head":study.kind==="projection"?"Trial cameras":study.kind==="source"?(sample.detail_title||"Context"):study.kind==="markers"?"Skin strain":study.kind==="mouth"?"Source check":["mechanics","interactions"].includes(study.kind)?"Time traces":"Fine relief";
  $("anatomy").textContent=study.kind==="arch"?"Smile":study.kind==="projection"?"Tooth order":study.kind==="source"?"Evidence":study.kind==="mouth"?"Surfaces":"Whole action";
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
  const trace=$("trace");
  trace.hidden=study.kind!=="source" || data[stage].rules==="neutral-projection-v1";
  if (!trace.hidden) {
    const verdict=data[stage].meta.decision;
    const here=row=>row.path.startsWith(selected+"/");
    const flags=verdict.holds.filter(here);
    const disputed=flags.filter(f=>f.stage==="association").map(f=>f.path.split("/")[2]);
    const reason=verdict.excluded.some(r=>here(r)&&r.stage==="acquisition") ? "Excluded before fitting. This exposure could not affect the positions of the teeth."
      : disputed.length ? "Check "+disputed.join(", ")+". Changing just the side cameras alters the assigned tooth or its support in another view."
      : flags.some(f=>f.stage==="action") ? "The upper incisor edge moves relative to the head across expressions. Inspect both columns and the alignment above the mouth."
      : flags.some(f=>f.stage==="multiview") ? "The whole set has a larger projection error than the rigid controls. The cause is unresolved."
      : verdict.unknown.some(here) ? "Insufficient evidence to assess this view."
      : pose==="influence" ? "Diagnostic replay. The original build is unchanged. Check new contact states before interpreting a change in shape."
      : verdict.excluded.some(r=>here(r)&&r.stage==="selection") ? "The far-side labels marked × were scored but did not enter the fit as separate teeth. Whole-row constraints are independent."
      : "No attribution flag for this view. That alone cannot establish likeness.";
    trace.textContent=reason;
  }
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
function cohort(panel) {
  $("study").value = study.key;
  const members=Object.entries(panel.meta.columns);
  const items=Object.entries(panel.rows).map(([id,row])=>{
    const [gesture,view,zone,metric]=id.split("/");
    const values=Object.values(row.cells);
    return {gesture,view,zone,metric,id,row,values,
      risk:values.filter(v=>v.change==="lost"||v.change==="regressed").length,
      flags:values.filter(v=>alerts.has(v.status)).length};
  }).sort((a,b)=>b.risk-a.risk||b.flags-a.flags||a.id.localeCompare(b.id));
  const select=(key,choices)=>{
    const node=$(key);
    options(node,[["","All "+(key==="motions"?"actions":key==="instruments"?"measures":"views")],
      ...Array.from(choices).sort().map(x=>[x,words(x)])]);
    choice(key,key,"");
  };
  select("motions",new Set(items.map(x=>x.gesture)));
  select("instruments",new Set(items.map(x=>x.metric)));
  select("bearings",new Set(items.map(x=>x.view)));
  $("find").value=query.get("find")||"";
  choice("concern","concern","all");
  $("scope").textContent=members.length+" actors · "+items.length+" comparisons";
  $("repeated").textContent=panel.meta.repeated.length+" regional checks are flagged in multiple views of the same actor. Each cell compares two versions of that actor. Select a result to see the images.";
  const title=$("columns");
  title.replaceChildren();
  for (const [label,description] of [["Region","Measure"],["Action","Camera"],...members.map(([name,k])=>[name,k.split+"  ·  "+k.before+" → "+k.after])]){
    const cell=document.createElement("th");
    cell.scope="col";
    cell.textContent=label;
    const sub=document.createElement("small");
    sub.textContent=description;
    cell.append(sub);
    title.append(cell);
  }
  const repeated=new Set(panel.meta.repeated.map(k=>[k.action,k.zone,k.metric].join("/")));
  function paint() {
    const filter=$("find").value.toLowerCase().trim();
    const m=$("instruments").value, a=$("motions").value, b=$("bearings").value;
    const type=$("concern").value;
    const keep=item=>(!m||m===item.metric)&&(!a||a===item.gesture)&&(!b||b===item.view)&&
      (!filter||human(item.zone).toLowerCase().includes(filter)||item.zone.toLowerCase().includes(filter))&&
      (type==="all"||type==="risk"&&item.risk||type==="flags"&&item.flags||
        type==="multiple"&&repeated.has([item.gesture,item.zone,item.metric].join("/"))||
        type==="gaps"&&item.values.some(x=>gaps.has(x.status))||
        type==="gain"&&item.values.some(x=>x.change==="improved"));
    const match=items.filter(keep);
    $("totals").textContent=match.length+" rows   /   "+match.filter(q=>q.risk).length+" with a regression or lost coverage";
    const address=new URLSearchParams({study:study.key});
    for(const k of ["motions","bearings","instruments","find","concern"]) {
      if($(k).value)address.set(k,$(k).value);
    }
    history.replaceState(null,"","?"+address);
    const rows=document.createDocumentFragment();
    for(const item of match) {
      const row=document.createElement("tr");
      for(const [text,mini] of [[human(item.zone),words(item.metric)],[human(item.gesture),human(item.view)]]){
        const td=row.insertCell();
        td.textContent=text;
        const sub=document.createElement("small");
        sub.textContent=mini;
        td.append(sub);
      }
      for(const [name,info] of members) {
        const c=item.row.cells[name],cell=row.insertCell();
        const link=document.createElement("a");
        const query=new URLSearchParams({study:info.study,case:item.gesture+"/"+item.view,metric:item.metric,
          region:human(item.zone),return:address.toString()});
        if(["detail840","source_conflict","rest_offset","posed_offset","excursion"].includes(item.metric))query.set("plate","detail");
        link.href="?"+query;
        const sub=document.createElement("small");
        if(c.rejection || gaps.has(c.status)&&c.change!=="lost") {
          link.textContent=c.rejection?"Camera rejected":human(c.status);
          sub.textContent=c.rejection||"No reliable comparison";
          link.className="muted";
        } else {
          const unit=item.row.measured_unit==="deg"?"°":" "+item.row.measured_unit;
          link.textContent=numeric(c.old)+" → "+numeric(c.new)+unit;
          sub.textContent=human(c.change)+"  ·  "+human(c.status);
          link.className=["lost","regressed"].includes(c.change)?"lost":alerts.has(c.status)?"warn":c.change==="improved"?"improved":"";
        }
        link.title=info.study+" · "+human(c.view_role)+" · coverage "+Math.round(c.coverage*100)+"%";
        link.append(sub);
        cell.append(link);
      }
      rows.append(row);
    }
    $("castRows").replaceChildren(rows);
  }
  for(const key of ["motions","bearings","instruments","find","concern"])$(key).oninput=paint;
  paint();
}

async function load(id) {
  film.pause();
  const requestId=++loadId;
  const match=await get("/pair/"+id);
  const [after,before]=await Promise.all(["after","before"].map(k=>match[k]?get("/run/"+match[k].label+"/report.json"):null));
  if (requestId!==loadId)return;
  if (study&&study.key!==match.key)for(const k of ["measure","region","status","metric","zoom"])query.delete(k);
  if (study&&study.key!==match.key){showFilm=false;query.delete("frame")}
  study=match;
  data={before,after};
  $("cohort").hidden=after.kind!=="cohort";
  $("evidence").hidden=after.kind==="cohort";
  if(after.kind==="cohort")return cohort(after);
  $("return").hidden=!query.get("return");
  if(query.get("return"))$("return").href="?"+new URLSearchParams(query.get("return"));
  $("scope").textContent=after.actor+" · "+after.split+" · "+after.asset.slice(0,9);
  $("study").value=id;
  const info=study.changes?.rows||{};
  const priority=r=>({lost:0,regressed:1}[r.change]??(needsReview(r)?2:r.change==="improved"?3:gaps.has(r.current?.status)?5:4));
  rows=Object.keys({...before?.rows,...after.rows}).map(k=>{
    const [a,v,zone,channel]=k.split("/");
    return {sample:a+"/"+v,zone,channel,current:after.rows[k],previous:before?.rows[k],change:info[k]?.change,comparison:info[k]};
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
  framing(query.get("zoom")||(["body","mouth","lines","profiles"].includes(match.kind)?"width":"whole"));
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
  $("fine").onclick=()=>{showFilm=false;fine=true;view(stage);updateAddress()};
  $("anatomy").onclick=()=>{showFilm=false;fine=false;view(stage);updateAddress()};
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
