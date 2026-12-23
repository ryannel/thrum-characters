import test from 'node:test'
import assert from 'node:assert/strict'
import {checkRecord,contourCuts,workflow,nativeFrame,parseWalk,walkURL,pickStep,pickCamera,
  fitView,changePage,focusTargets,followRegion,prediction,displayPrediction,zoomAt,firstStep,traceCamera,
  cropRecord,cropPlacement,qualityRecord,detailScore,selectedMap,probeView,coverView,studyView,frontStops,shownStop,frameRegion,frontRegions,inputLayer,referenceView} from '../proof/81-sculpt/walk.js'
import {originalMap,sampleCentre,pairedReading,errorPixels,jointWindow,probe,sampleIndex,nativePoint,inputPoint,bodyOrigin,changeAt,fingerSample,bankAt,sectionSamples,sectionGrid,sectionLocation,sectionRelief,traceNormals}
  from '../proof/81-sculpt/overlay.js'
import {viewport} from '../proof/81-sculpt/state.js'

const hash=i=>String(i).repeat(64)
const keys=[hash(1),hash(2),hash(3)]
const report={
  subject:'orla',studies:{orbitSelected:hash(4),orbitAudit:hash(5)},
  locks:{cases:{three:{
    trial:{name:'three',builds:keys,order:['a','b','c']},
    scores:keys.map((build,i)=>({build,components:1,view:['Front','Left','Rear'][i],triangles:10+3*i,incoming:[.9]})),
    proof:{cameras:3,closed:{closed:true},steps:keys.map((build,i)=>({build,stable:i,before:i,area:i+1}))}
  }}}
}
const flow=workflow(report,'three')
test('clearing a mark while moving to a new detail leaves a replayable link',()=>{
  const base=parseWalk('?walk='+hash(6)+'&run=three',flow,1)
  const moved={...base,mx:null,my:null,note:'',cause:'',region:'hand0'}
  const url=walkURL(moved)
  assert.doesNotMatch(url,/\b(mx|my|cause|note)=/)
  assert.equal(parseWalk(url,flow,1).region,'hand0')
  assert.match(walkURL({...moved,mx:0,my:0,note:'Origin'}),/mx=0&my=0&note=Origin/)
})
const record=(k=1)=>({
  sequence:{index:k,total:3,family:hash(6),reference:hash(4),control:['Test']},
  parent:k===1?null:keys[k-2],glb:hash(k)+'.glb',span:1.7,
  diagnostic:{stage:{view:['Front','Left','Rear'][k-1]}},
  frames:['Front','Left','Rear','Test'].map((name,i)=>({name,shape:[12,8],job:'abcd'[i],used:i<k})),
  stats:{topology:{triangles:7+k*3},views:{Front:{},Left:{},Rear:{},Test:{}}},
  inputs:{a:hash(1),b:hash(2),c:hash(3),d:hash(4)}
})


test('full-frame map links preserve the exact pair, zoom and mark and keep scores separate',()=>{
  const report=structuredClone(alternatives)
  const item={width:682,height:1024,label:'One pass',
    images:{depth:hash(4)+'.png',normal:hash(5)+'.png',slope:hash(6)+'.png'}}
  const {depth,slope}=item.images
  report.front.sensors={source:hash(1),order:['raw','mono'],items:{raw:item,mono:{...item,images:{depth,slope}}}}
  const front=workflow(report,'clean')
  const url='?walk='+hash(9)+'&run=clean&page=inputs&sensor=raw&peer=normal&field=slope&z=2.2&mx=.46&my=.2&note=eye'
  const state=parseWalk(url,front,0)
  assert.deepEqual(parseWalk(walkURL(state),front,0),state)
  assert.equal(state.sensor,'raw')
  assert.equal(state.peer,'normal')
  const other=url.replace('sensor=raw','sensor=mono&against=raw')
  const different=parseWalk(other,front,0)
  assert.equal(different.against,'raw')
  assert.deepEqual(parseWalk(walkURL(different),front,0),different)
  assert.equal(changePage(different,'sculpt',1).against,undefined)
  for(const bad of [url+'&against=mono',url+'&against=missing',other.replace('peer=normal','peer=target'),
                    other.replace('peer=normal','')])assert.throws(()=>parseWalk(bad,front,0))
  const next=changePage(state,'sculpt',1)
  assert.equal(next.sensor,undefined)
  assert.equal(next.peer,undefined)
  assert.equal(next.field,'depth')
  assert.equal(next.note,'eye')
  for(const bad of [url.replace('inputs','sculpt'),url+'&raw=1',url.replace('raw','typo'),
                    url.replace('raw','mono'),url.replace('slope','mask')])
    assert.throws(()=>parseWalk(bad,front,0))
  assert.throws(()=>parseWalk(url,workflow(alternatives,'clean'),0))
  for(const invalid of [{width:681},{images:{depth:'https://example.org/a.png',slope}},{images:{depth}}]){
    report.front.sensors.items.mono={...item,...invalid}
    assert.throws(()=>workflow(report,'clean'))
  }
})
test('simulated residuals use the pinned mesh, depth and normals and no slope field',()=>{
  const report=structuredClone(alternatives)
  const images={depth:hash(4)+'.png',normal:hash(5)+'.png'}
  const item={width:1364,height:2046,label:'Sampling only',images}
  const residual={method:'clean',build:report.front.methods.clean.build}
  const series=report.front.sensors={source:hash(1),order:['self'],items:{self:item},residual}
  const front=workflow(report,'clean')
  const url='?walk='+hash(9)+'&run=clean&page=inputs&sensor=self&peer=depth&field=normal'
  const state=parseWalk(url,front,0)
  assert.deepEqual(parseWalk(walkURL(state),front,0),state)
  assert.throws(()=>parseWalk(url.replace('normal','slope'),front,0))
  for(const key of [null,{method:'bad',build:residual.build},{method:'clean',build:hash(9)}]){
    series.residual=key
    assert.throws(()=>workflow(report,'clean'))
  }
  series.residual=residual
  for(const bad of [{depth:images.depth},{...images,slope:hash(6)+'.png'}]){
    item.images=bad
    assert.throws(()=>workflow(report,'clean'))
  }
})

test('paired native windows must agree with their own registered size on each side',()=>{
  const report=structuredClone(alternatives)
  const images={depth:hash(4)+'.png',normal:hash(5)+'.png',slope:hash(6)+'.png'}
  const head={box:[10,4,36,48],width:9,height:12,images}
  const item={width:60,height:90,images,label:'Model'}
  const parts={windows:{head},label:'Parts'}
  const series={source:hash(1),order:['model','parts'],size:[60,90],items:{model:item,parts}}
  report.front.sensors=series
  const front=workflow(report,'clean')
  const url='?walk='+hash(9)+'&run=clean&page=inputs&sensor=model&peer=depth&against=parts&region=head'
  const state=parseWalk(url,front,0)
  assert.deepEqual(parseWalk(walkURL(state),front,0),state)
  assert.deepEqual(selectedMap(series,state.against,state.region).box,head.box)
  assert.throws(()=>parseWalk(url.replace('head','foot1'),front,0))
  assert.throws(()=>parseWalk(url.replace('&region=head',''),front,0))
  for(const box of [[-1,4,36,48],[40,4,36,48],[10,4,35,48],[10,4,0,0],[10,4,36]]){
    head.box=box
    assert.throws(()=>workflow(report,'clean'))
  }
})
const query='?walk='+hash(7)+'&run=three'
const start=parseWalk(query,flow,1)
function roundtrip(s){assert.deepEqual(parseWalk(walkURL(s),flow,1),s)}

test('a marked triangle traces to the first export that contains its index',()=>{
  assert.equal(firstStep(flow.stages,3,null),null)
  for(const [face,step] of [[0,1],[9,1],[10,2],[12,2],[13,3],[15,3]])
    assert.equal(firstStep(flow.stages,3,face).index,step)
  assert.throws(()=>firstStep(flow.stages,2,13))
  const selected={...pickStep(start,3),mx:0,my:.7,note:'edge',z:3,yaw:25}
  const traced=traceCamera(selected,2)
  assert.equal(traced.pin,true)
  assert.equal(traced.v,2)
  assert.equal(traced.changes,true)
  assert.equal(traced.note,'edge')
  roundtrip(traced)
  assert.throws(()=>traceCamera(start,2))
})

test('step highlight uses the actual parent triangle interval',()=>{
  assert.equal(flow.stages[0].previous,0)
  assert.equal(flow.stages[2].previous,13)
  assert.equal(checkRecord(flow,3,record(3),record(1)).parent,hash(2))
  const broken=structuredClone(report)
  broken.locks.cases.three.proof.steps[2].stable=0
  assert.throws(()=>workflow(broken,'three'))
})
test('unrelated camera, wrong prefix or reused check is rejected',()=>{
  for(const damage of [
    r=>r.parent=keys[2],r=>r.glb='other',r=>r.sequence.index=1,r=>r.sequence.family=hash(7),
    r=>r.inputs.d=r.inputs.a,r=>r.frames[3].used=true,r=>r.frames[1].shape=[108,72],
    r=>r.frames[0].job='b',r=>r.frames[0].name='Changed',r=>r.stats.topology.triangles++
  ]){
    const row=record(2)
    damage(row)
    assert.throws(()=>checkRecord(flow,2,row,record()))
  }
})
test('the original must have the same photo, field of view and frame shape',()=>{
  const front={source:hash(1),images:{colour:hash(1)+'.png'},size:[80,120],crop:[0,0,80,120],job:'a'}
  const native={frames:{Front:front}}
  assert.equal(nativeFrame(native,record(),0),front)
  const audit={frames:{Angle:{...front,source:hash(4),job:'d',images:{colour:hash(4)+'.png'}}}}
  assert.equal(nativeFrame(native,record(),3,audit),audit.frames.Angle)
  assert.throws(()=>nativeFrame(native,record(),3,native))
  front.crop[0]=1
  assert.throws(()=>nativeFrame(native,record(),0))
  front.crop[0]=0
  front.images.colour=hash(3)+'.png'
  assert.throws(()=>nativeFrame(native,record(),0))
})
test('the viewing camera and active step can move separately at an annotated spot',()=>{
  const s={...start,source:'normal',mode:'depth',z:6,x:.12,y:-.18,light:23,mx:.31,my:.2,note:'wrist & edge',cause:'cast?'}
  const next=pickStep(s,2)
  assert.equal(next.v,1)
  assert.equal(next.source,'normal')
  assert.equal(next.mx,undefined)
  assert.equal(next.z,1)
  const pinned=pickStep(pickCamera(s,0),3)
  assert.equal(pinned.v,0)
  assert.equal(pinned.note,s.note)
  assert.equal(pinned.z,6)
  roundtrip(s)
  roundtrip(pinned)
  roundtrip({...pinned,before:true,mode:'clay',changes:true})
  const follow=pickCamera(pinned,2,true)
  assert.equal(follow.v,2)
  assert.equal(follow.pin,false)
  assert.equal(follow.mx,undefined)
  roundtrip(follow)
  roundtrip(pickStep({...pinned,before:true},1))
  assert.equal(fitView(pinned).step,3)
  assert.equal(fitView(pinned).note,s.note)
  assert.equal(fitView({...pinned,yaw:65}).note,undefined)
})
test('selected input advances the build and checks stay outside it',()=>{
  assert.equal(parseWalk(query+'&page=checks',flow,1).step,3)
  const photo=pickCamera(changePage(start,'inputs',3),2)
  assert.equal(photo.step,3)
  assert.equal(photo.pin,false)
  const next=changePage(photo,'sculpt',3)
  assert.equal(next.v,2)
  roundtrip(photo)
  roundtrip(next)
  const check=changePage(next,'checks',3)
  assert.equal(check.v,3)
  const earlier=pickStep(check,2)
  assert.equal(earlier.v,3)
  roundtrip(earlier)
  const back=changePage(earlier,'sculpt',3)
  assert.equal(back.v,1)
  roundtrip(back)
})
test('corrupt links never silently open another result',()=>{
  for(const bad of ['&a=x','&v=100','&step=0','&step=2&v=0','&v=3&pin=1','&step=4','&step=2.5',
                    '&before=1','&changes=1','&pin=yes','&page=checks&v=0','&page=inputs&yaw=8',
                    '&field=unknown','&mode=bogus','&region=fake','&raw=3','&step=2&mode=depth&changes=1'])
    assert.throws(()=>parseWalk(query+bad,flow,1),bad)
})
test('pointer zoom is reversible at a fixed image location in a tall pane',()=>{
  const frame={shape:[1023,682],camera:{scale:10,offset:[400,480,0]}}
  const bounds=s=>viewport(s,frame,365,549)
  const p=zoomAt(start,bounds(start),365,549,144,157,6)
  for(const [k,v] of Object.entries(zoomAt(p,bounds(p),365,549,144,157,1)))
    typeof v==='number'?assert.ok(Math.abs(v-start[k])<1e-8):assert.equal(v,start[k])
})
test('hand shortcuts follow image sides, skipping unreliable joints',()=>{
  const joints=Array.from({length:63},(_,i)=>i<21?[15,25,.1]:[i<42?90:20,60,.9])
  const targets=focusTargets({size:[100,150],joints})
  assert.deepEqual(targets.map(p=>p.label),['Hand on left','Hand on right'])
  assert.ok(targets[0].x<0&&targets[1].x>0)
  assert.deepEqual(focusTargets({}),[])
  const right=targets[1]
  const follow=followRegion(start,right.id,{size:[100,150],joints:joints.map(([x,y,c])=>[100-x,y,c])})
  assert.ok(follow.x<0)
  roundtrip(follow)
  assert.equal(followRegion(follow,right.id,{}).z,1)
  assert.equal(fitView(follow).region,'')
})
test('model predictions use an explicitly registered full frame',()=>{
  const normal=hash(8)+'.png'
  const f={images:{normal},size:[400,600],placement:{normal:[0,0,400,600]}}
  assert.equal(prediction(f,'normal'),normal)
  assert.throws(()=>prediction(f,'depth'))
  f.placement.normal=[100,100,200,300]
  assert.throws(()=>prediction(f,'normal'))
  roundtrip({...changePage(start,'inputs',3),raw:true,field:'normal'})
  const rgba=new Uint8ClampedArray([10,130,200,255,18,18,18,255])
  displayPrediction(rgba,'normal')
  assert.deepEqual([...rgba],[245,130,200,255,0,0,0,255])
})

test('native crops require the same photo, map archive, aspect and exact window',()=>{
  const placement={nearNormal:[40,30,60,80]},images={nearNormal:hash(1)+'.png'}
  const photo={size:[200,300],source:hash(4),job:'b',maps:hash(5),placement,images}
  const hand={...photo,window:{box:[40,30,100,110]}}
  const get=sample=>cropRecord(photo,{frames:{'Front hand':sample}},'Front','hand0','normal')
  const crop=get(hand)
  assert.deepEqual(crop.box,[40,30,60,80])
  assert.deepEqual(cropPlacement({left:-2,top:-1,width:400,height:600},crop.box,photo.size),
    {left:78,top:59,width:120,height:160})
  assert.equal(cropRecord(photo,null,'Front','torso','normal').key,crop.key)
  for(const damage of [{source:hash(2)},{job:'c'},{maps:hash(2)},{window:{box:[41,30,101,110]}},
      {size:[400,600]},{placement:{nearNormal:[40,30,70,80]}}])
    assert.throws(()=>get({...hand,...damage}))
  roundtrip({...start,region:'hand1',source:'normal',crop:true})
  for(const suffix of ['&crop=1','&crop=1&raw=1&region=head','&crop=1&region=feet','&crop=1&region=head&page=checks'])
    assert.throws(()=>parseWalk(query+suffix,flow,1))
})

test('links pin error overlays, thresholds, selected camera and quality table',()=>{
  const s={...start,err:'depth',mode:'errors',qa:hash(2),band:0}
  roundtrip(s)
  roundtrip({...s,panel:'quality',err:'normal',band:1})
  roundtrip(pickCamera(pickStep(s,2),0))
  roundtrip(changePage(s,'inputs',3))
  roundtrip(traceCamera({...s,mx:.5,my:.2},1))
  for(const suffix of ['&err=depth','&err=normal&mode=errors','&band=1','&panel=test',
       '&panel=quality&qa=bad','&err=depth&qa='+hash(4)+'&mode=errors&band=3',
       '&err=depth&qa='+hash(4)+'&mode=errors&page=inputs'])
    assert.throws(()=>parseWalk(query+suffix,flow,1))
})

test('conflict is a pinned comparison of two normal predictions from the same crop',()=>{
  const c={...start,page:'inputs',field:'normal',qa:hash(1),crop:true,region:'head',conflict:true}
  roundtrip(c)
  roundtrip({...c,panel:'details'})
  roundtrip(changePage(c,'sculpt',3))
  for(const damage of [{field:'depth'},{qa:''},{crop:false},{region:'torso'}])
    assert.throws(()=>parseWalk(walkURL({...c,...damage}),flow,1))
  const sample={valid:10,missing:1,both:3,whole:6,crop:5,conflict:4,
    image:hash(2)+'.png',box:[0,0,3,4]}
  const review=r=>detailScore({detail:{[keys[0]]:{head:r}}},flow.stages[0],'head')
  assert.equal(review(sample),sample)
  for(const damage of [{image:'wrong'},{missing:3},{conflict:8},{crop:2},{valid:0}])
    assert.throws(()=>review({...sample,...damage}))
})

test('diagnostic bytes preserve direction and count misses at every tolerance',()=>{
  const pixels=Uint8Array.from([0,1,2,3,4,5,6+16,7+12])
  assert.equal(probe(pixels,[2,4],.5,.5),'Depth 5–20 mm farther · Normal ≤5°')
  assert.equal(probe(pixels,[2,4],.82,.8),'Depth >20 mm closer · Normal >25°')
  assert.equal(probe(pixels,[2,4],.55,.1),'Missing surface')
  assert.equal(probe(pixels,[2,4],1,.1),'Outside the image')
  const rec={image:hash(1)+'.png',depth:[1,2,3],normal:[3,3,3],valid:5}
  const metric={valid:5,covered:4,agreeing:3}
  const score={depth:metric,angle:metric,missed:1,outside:1}
  const colors=(k,i)=>errorPixels(pixels,rec,score,k,i)
  const rgb=(data,i)=>Array.from(data.slice(i*4,i*4+3))
  const strict=colors('depth',0)
  assert.deepEqual(rgb(strict,5),[255,92,95])
  assert.deepEqual(rgb(strict,6),[164,120,255])
  assert.deepEqual(rgb(colors('depth',2),6),rgb(strict,4))
  assert.deepEqual(rgb(colors('normal',1),7),[255,197,72])
  assert.throws(()=>errorPixels(pixels,{...rec,depth:[1,2,4]},score,'depth',2))
  const row=record()
  row.stats.views.Front=score
  const q={schema:1,report:hash(7),run:'three',depthMm:[1,5,20],normalDeg:[5,10,25],steps:{[keys[0]]:{Front:rec}}}
  const inspect=q=>qualityRecord(q,hash(7),flow,flow.stages[0],row,0)
  assert.deepEqual(inspect(q),rec)
  for(const damage of [{run:'ten'},{report:hash(6)},{depthMm:[1,5,21]},{steps:{}}])
    assert.throws(()=>inspect({...q,...damage}))
})

test('joint map keeps impossible readings separate from depth and normal misses',()=>{
  // All pass, depth only, normal only, both, incompatible and missing.
  const a=Uint8Array.of(4,5,8,9,9,2,0),b=Uint8Array.of(4,4,4,5,9,2,0)
  const record={valid:6,depth:[2,5,5],normal:[2,5,5],repeat:[3,5,5],
    pair:[2,5,5],allThree:[1,5,5],conflicts:[1,0,0]}
  const frame={valid:6,covered:5,agreeing:5}
  const score={depth:frame,angle:frame,missed:1,outside:0}
  const map=(k=0,edit={})=>errorPixels(a,{...record,...edit},score,'allThree',k,b)
  const rgb=(data,i)=>Array.from(data.slice(4*i,4*i+3))
  const strict=map(),loose=map(1)
  for(const [i,tint] of [[109,138,143],[255,197,72],[164,120,255],[251,249,245],[255,92,95],[67,198,255]].entries()){
    assert.deepEqual(rgb(strict,i),tint)
    if(i<5)assert.deepEqual(rgb(loose,i),rgb(strict,0))
  }
  const labels=['All pass','Depth miss','Normal miss','Depth and normal miss','Depths incompatible','Missing surface']
  for(const [i,label] of labels.entries())
    assert.ok(probe(a,[1,7],(i+.5)/7,.5,b,0,'allThree').startsWith(label))
  assert.throws(()=>map(0,{allThree:[2,5,5]}))
  assert.throws(()=>map(0,{pair:[1,5,5]}))
  const local={box:[1,0,6,1],valid:5,missed:1,pair:[1,4,4],both:[0,4,4]}
  const crop=r=>jointWindow(a,b,[1,7],r)
  assert.deepEqual(crop(local).allThree,[0,4,4])
  assert.throws(()=>crop({...local,valid:4}))
  assert.throws(()=>crop({...local,box:[1,0,8,1]}))
  assert.throws(()=>crop({...local,pair:[2,4,4]}))
})

test('the two-depth map separates joint misses and contradictory observations',()=>{
  const first=Uint8Array.of(4,5,4,21,2,3)
  const repeated=Uint8Array.of(4,4,9,21,2,3)
  const record={valid:5,depth:[2,4,4],normal:[4,4,4],repeat:[2,4,4],pair:[1,4,4],conflicts:[1,0,0]}
  const frame={valid:5,covered:4,agreeing:4}
  const score={depth:frame,angle:frame,missed:1,outside:0}
  const check=(field=record,data=repeated)=>errorPixels(first,field,score,'pair',0,data)
  const rgba=check()
  const rgb=i=>Array.from(rgba.slice(4*i,4*i+3))
  assert.deepEqual(rgb(0),[109,138,143])
  assert.deepEqual(rgb(1),[255,197,72])
  assert.deepEqual(rgb(2),[255,92,95])
  assert.deepEqual(rgb(4),[67,198,255])
  assert.match(probe(first,[1,6],.4,.5,repeated,0),/Mean 1–5 mm · Readings >2 mm apart/)
  assert.doesNotMatch(probe(first,[1,6],.4,.5,repeated,1),/apart/)
  for(const damage of [{pair:[2,4,4]},{repeat:[3,4,4]},{conflicts:[0,0,0]}])
    assert.throws(()=>check({...record,...damage}))
  for(const bad of [repeated.slice(1),repeated.with(4,3),repeated.with(0,8),repeated.with(2,95)])
    assert.throws(()=>check(record,bad))
})

test('normal errors keep the full-frame count and expose held crop support',()=>{
  const first=Uint8Array.of(4,4+4,4+8,2,3)
  const map=Uint8Array.of(4,5+64+32,5+1+8,2,3)
  const cross={available:2,held:1,resolved:[1,0,0],confirmed:[1,1,2]}
  const record={valid:4,normal:[1,2,3],directions:cross}
  const score={angle:{valid:4,covered:3,agreeing:3},missed:1,outside:0}
  const check=(field=record,data=map,band=0)=>errorPixels(first,field,score,'normal',band,data)
  const rgba=check()
  assert.deepEqual(Array.from(rgba.slice(4,7)),[164,120,255])
  assert.deepEqual(Array.from(rgba.slice(8,11)),[255,197,72])
  check(record,map,1)
  check(record,map,2)
  assert.equal(probe(first,[1,5],.1,.5,map,0,'normal'),'Full ≤5° · No crop check')
  assert.equal(probe(first,[1,5],.3,.5,map,0,'normal'),'Full 5–10° · Tight ≤5° · Wider ≤5° · Raw 10–25° · Held')
  assert.throws(()=>check({...record,directions:{...cross,held:0}}))
  assert.throws(()=>check({...record,directions:{...cross,resolved:[2,0,0]}}))
  for(const bad of [map.slice(1),map.with(0,0),map.with(1,133),map.with(3,3),map.with(2,4)])
    assert.throws(()=>check(record,bad))
})

test('incident triangles include the chosen normal and cannot change support',()=>{
  const first=Uint8Array.of(4,4+4,4+8,2,3)
  const fan=Uint8Array.of(4,4+2,4+3+4,2,3)
  const record={valid:4,depth:[3,3,3],normal:[1,2,3],fan:[1,1,2],anyCorner:[2,3,3]}
  const m={valid:4,covered:3,agreeing:3}
  const score={depth:m,angle:m,missed:1,outside:0}
  const check=(field=record,data=fan,band=0)=>errorPixels(first,field,score,'fan',band,data)
  const rgba=check()
  const rgb=i=>Array.from(rgba.slice(4*i,4*i+3))
  assert.deepEqual(rgb(0),[109,138,143])
  assert.deepEqual(rgb(1),[255,197,72])
  assert.deepEqual(rgb(2),[255,92,95])
  assert.deepEqual(rgb(3),[67,198,255])
  check(record,fan,1)
  check(record,fan,2)
  assert.equal(probe(first,[1,5],.3,.5,fan,0,'fan'),'Best ≤5° · First 5–10° · Worst 10–25°')
  assert.throws(()=>check({...record,fan:[2,2,3]}))
  assert.throws(()=>check({...record,anyCorner:[3,3,3]}))
  for(const bad of [fan.slice(1),fan.with(4,2),fan.with(0,8),fan.with(1,4),fan.with(2,20)])
    assert.throws(()=>check(record,bad))
})

test('combined errors count both metrics on each ray, even when the totals agree',()=>{
  const pixels=Uint8Array.of(4,4+16+1,4+4,4+8+1,2,3)
  const record={valid:5,depth:[2,4,4],normal:[2,3,4],both:[1,3,4]}
  const frame={valid:5,covered:4,agreeing:4}
  const score={depth:frame,angle:frame,missed:1,outside:0}
  const rgba=errorPixels(pixels,record,score,'both',0)
  const rgb=i=>Array.from(rgba.slice(4*i,4*i+3))
  assert.deepEqual(rgb(0),[109,138,143])
  assert.deepEqual(rgb(1),[255,92,95])
  assert.deepEqual(rgb(2),[255,197,72])
  assert.deepEqual(rgb(3),[164,120,255])
  assert.deepEqual(rgb(4),[67,198,255])
  assert.deepEqual(rgb(5),[49,59,64])
  for(const damage of [{both:[2,3,4]},{depth:[1,4,4]},{normal:[1,3,4]}])
    assert.throws(()=>errorPixels(pixels,{...record,...damage},score,'both',0))
  assert.throws(()=>parseWalk('?walk='+hash(9)+'&run=clean&mode=errors&err=both&qa='+hash(5),
    workflow(alternatives,'clean'),0))
})

const firstTrial=(build,quality)=>({
  label:'Trial',triangles:10,build,quality,valid:12,depth:[1,6,12],normal:[3,7,10],
  outline:.99,first:{step:1,state:'needs-work'}
})
const alternatives={
  schema:1,subject:'orla',studies:{orbitSelected:hash(4)},
  front:{order:['previous','clean'],choice:'clean',archive:hash(8),
    methods:{previous:firstTrial(hash(1),hash(3)),clean:firstTrial(hash(2),hash(5))}}
}
test('wider window scores cannot be assigned to a different export or hide missing rays',()=>{
  const report=structuredClone(alternatives)
  const win={count:20,missing:1,raw:12,aligned:18,tilt:9.9,median:6.4,cosine:.88}
  const control=build=>({build,regions:{head:{...win},hand0:{...win},hand1:{...win}},
    lid:17.2,mesh:hash(1)+'.glb',relief:{centre:{median:-.5}}})
  const consistency={previous:control(hash(1)),clean:control(hash(2))}
  Object.assign(report.front,{consistency,sampling:hash(7)})
  const flow=workflow(report,'clean')
  checkRecord(flow,1,sheet())
  assert.throws(()=>checkRecord(flow,1,{...sheet(),glb:hash(7)+'.glb'}))
  for(const field of [{count:19},{aligned:20},{raw:NaN},{median:-1},{missing:3},{cosine:2}]){
    consistency.clean.regions.head={...win,...field}
    assert.throws(()=>workflow(report,'clean'))
  }
  consistency.clean=control(hash(1))
  assert.throws(()=>workflow(report,'clean'))
})

test('one exposure compares both hands and both feet against the same wider sensors',()=>{
  const report=structuredClone(alternatives)
  const images={depth:hash(4)+'.png',normal:hash(5)+'.png',slope:hash(6)+'.png'}
  const item={width:60,height:90,images,label:'Four offsets'}
  const sensors={source:hash(1),order:['four'],items:{four:item}}
  const win={count:20,missing:1,raw:12,aligned:18,tilt:9.9,median:6.4,cosine:.88}
  const controls=build=>({build,mesh:hash(1)+'.glb',regions:Object.fromEntries(
    ['head','hand0','hand1','foot0','foot1'].map(id=>[id,{...win}]))})
  const wider={previous:controls(hash(1)),clean:controls(hash(2))}
  Object.assign(report.front,{wider,sensors,samples:hash(7)})
  assert.throws(()=>workflow(report,'clean'))
  report.studies.orbitSelectedDetail=hash(6)
  const flow=workflow(report,'clean')
  checkRecord(flow,1,sheet())
  const url='?walk='+hash(9)+'&run=clean&region=foot0&panel=quality&qa='+hash(5)+'&band=0'
  const state=parseWalk(url,flow,0)
  assert.deepEqual(parseWalk(walkURL(state),flow,0),state)
  const point=walkURL({...state,panel:'details'})
  assert.equal(new URLSearchParams(point).has('band'),false)
  assert.equal(parseWalk(point,flow,0).band,2)
  for(const field of [{tilt:8.7},{count:19},{missing:3},{cosine:2}]){
    wider.clean.regions.foot1={...win,...field}
    assert.throws(()=>workflow(report,'clean'))
  }
  delete wider.clean.regions.foot1
  assert.throws(()=>workflow(report,'clean'))
})

function measuredFront(order=['previous','joint','locally','confirm'],choice='confirm'){
  const project=structuredClone(alternatives),front=project.front
  const images={depth:hash(4)+'.png',normal:hash(5)+'.png',slope:hash(6)+'.png'}
  const sensors={source:hash(1),order:['four'],size:[4000,6000],
    items:{four:{width:60,height:90,images,label:'Four offsets'}}}
  const win={count:20,missing:1,raw:12,aligned:18,tilt:9.9,median:6.4,cosine:.88}
  const constraint={marginMm:1,threshold:5,valid:12,inside:10,incompatible:1}
  const relief={report:hash(1),image:sensors.source,methods:{},offsetChecks:[{},constraint],
    proposed:3,selectedXY:[[4,5],[6,7]],box:[1000,0,2536,2048],lids:{leftLower:[1800,800]}}
  project.studies.orbitSelectedDetail=hash(6)
  Object.assign(front,{order,choice,methods:{},
    sensors,relief,samples:hash(7),wider:{},contradictions:[{},constraint]})
  for(const [i,name] of front.order.entries()){
    const build=hash(i+1),mesh=hash(((20-i)%16).toString(16))+'.glb'
    front.methods[name]=firstTrial(build,hash((i+4).toString(16)))
    front.wider[name]={build,mesh,regions:Object.fromEntries(
      ['head','hand0','hand1','foot0','foot1'].map(id=>[id,win]))}
    relief.methods[name]={build,mesh,spots:{centre:{n:2,median:.2,negative:1}},
      height:{valid:12,missing:0,original:{within1:1},offset:{within1:8}},eyes:{leftLower:{degrees:17}}}
  }
  const reading={Upper:null,Waist:null,Lower:null}
  const views=Object.fromEntries(Object.keys(reading).map(k=>[k,{x:0,y:0,z:5}]))
  front.edges={observed:reading,source:sensors.source,views,grid:[60,90],models:{}}
  front.balance={}
  for(const name of front.order){
    const t=front.methods[name],mesh=front.wider[name].mesh
    t.both=[1,5,10]
    front.edges.models[name]={build:t.build,mesh,readings:reading}
    front.balance[name]={...t,mesh,offset:[8,10,12],allThree:[1,4,10],worstXY:[8,77],worstMm:12}
  }
  return project
}

test('a different fit on the same exposure reopens the photo mark with the new scores',()=>{
  const front=measuredFront(),flow=workflow(front,'confirm')
  const s=parseWalk('?walk='+hash(9)+'&run=confirm&mode=clay&region=head&mx=.41&my=.2&note=Lid&z=17&panel=quality&band=0',flow,0)
  const pin={report:hash(4),run:'joint',compare:'previous',quality:front.front.methods.joint.quality}
  const out=studyView(s,pin)
  const next=parseWalk(walkURL(out),workflow(front,'joint'),0)
  assert.equal(next.walk,pin.report)
  assert.equal(next.qa,pin.quality)
  for(const key of ['mx','my','note','z','band','panel','region'])assert.equal(next[key],s[key])
  assert.equal(next.before,true)
  assert.equal(next.versus,'previous')
  assert.equal(studyView({...s,pitch:9},pin).mx,undefined)
  assert.throws(()=>studyView(s,{...pin,report:'older'}))
  assert.throws(()=>studyView(s,{...pin,compare:pin.run}))
})

test('camera comparisons check projection, held slopes and exported depths together',()=>{
  const project=measuredFront(['previous','body','detail','narrow'],'narrow'),front=project.front
  const camera={scale:1024,inverse_distance:.25,center:[30,42]}
  const slope={count:50,parallel:8,candidate:2}
  const charts={}
  front.optics={camera,charts,factor:.5,focal:2048,parallelReport:hash(1),parallelMethod:'fingers',
    held:70,slopes:{toes:slope,all:slope},parallelPx:[4,7],pinholePx:[1,3]}
  for(const k of front.order){
    front.balance[k].measuredMissing=0
    charts[k]={valid:12,fitted:hash(7),intended:hash(8),maxUm:.62,changed:5,front:14}
  }
  const fitted=structuredClone(project)
  const o=fitted.front.optics
  o.factor=.75
  o.camera.inverse_distance=.375
  o.training=100
  assert.throws(()=>workflow(fitted,'narrow'))
  o.slopeFit={inverse:.375,training:100,provisional:2,full:4,parts:Object.fromEntries(
    ['feet','toes','hands','head','trunk'].map(k=>[k,{count:32,inverse:.3}]))}
  workflow(fitted,'narrow')
  o.slopeFit.inverse=.374
  assert.throws(()=>workflow(fitted,'narrow'))
  const flow=workflow(project,'narrow'),r=sheet('narrow')
  r.frames[0].camera=camera
  r.diagnostic.chart=charts.narrow
  checkRecord(flow,1,r)
  for(const key of ['lid','forehead']){
    const spot=probeView(front,key)
    assert.equal(spot.versus,key==='lid'?'body':'detail')
  }
  for(const mutate of [o=>o.camera.inverse_distance=.2,o=>o.factor=.3,o=>o.slopes.toes.count=80,
    o=>o.charts.narrow.maxUm=2.1,o=>o.charts.body.valid=9,o=>delete o.charts.previous]){
    const bad=structuredClone(project)
    mutate(bad.front.optics)
    assert.throws(()=>workflow(bad,'narrow'))
  }
  for(const mutate of [q=>q.frames[0].camera.center[0]=29,q=>q.diagnostic.chart.maxUm=.33]){
    const bad=structuredClone(r)
    mutate(bad)
    assert.throws(()=>checkRecord(flow,1,bad))
  }
})

test('the jaw comparison uses its own measured centre, counts and exported surfaces',()=>{
  const project=measuredFront(['previous','body','narrow','detail','paired','continuous','strip','follow'],'follow')
  const f=project.front
  const slope={count:20,parallel:8,candidate:2}
  const camera={scale:1024,inverse_distance:.25,center:[30,42]}
  f.optics={camera,factor:.5,focal:2048,parallelReport:hash(1),parallelMethod:'fingers',
    held:70,slopes:{toes:slope,all:slope},parallelPx:[4,7],pinholePx:[1,3],charts:{}}
  for(const key of f.order){
    f.balance[key].measuredMissing=0
    f.optics.charts[key]={valid:12,fitted:hash(7),intended:hash(8),maxUm:.62,changed:5,front:14}
  }
  const jaw=f.jaw={point:[.01,-.31],radius:10,nativePixels:24000000,report:hash(2),methods:{}}
  const part={points:8,both:3,normal:5,depth:4,angleOver25:1,depthOver5:2}
  for(const key of ['continuous','paired','strip','follow']){
    jaw.methods[key]={...part,extended:{...part,points:10},mesh:f.balance[key].mesh,
      raw:{count:11,within5:1},aligned:{count:11,within5:8},nativeChanges:0,outsideChanges:0,
      tangentDegrees:[1,2,3],inferred:6,gapMm:[1,3,5]}
  }
  const flow=workflow(project,'follow')
  const base=parseWalk('?walk='+hash(9)+'&run=follow&mode=clay',flow,0)
  const state=parseWalk(walkURL({...base,...probeView(f,'jaw')}),flow,0)
  assert.deepEqual([state.x,state.y,state.versus,state.z],[.01,-.31,'paired',13])
  for(const change of [r=>r.mesh=f.balance.strip.mesh,r=>r.nativeChanges=2,
    r=>r.extended.both=8,r=>r.gapMm[0]=0,r=>r.raw.count=13]){
    const bad=structuredClone(project)
    change(bad.front.jaw.methods.follow)
    assert.throws(()=>workflow(bad,'follow'),/jaw/)
  }
})

test('face comparisons reopen at the measured pixels and reject reassigned probes',()=>{
  const project=measuredFront(),front=project.front
  const flow=workflow(project,'confirm')
  const source=parseWalk('?walk='+hash(9)+'&run=confirm&mode=clay',flow,0)
  for(const [id,vs,px,py] of [['forehead','locally',1011,13],['lid','joint',1800,800]]){
    const next={...source,...probeView(front,id)}
    const state=parseWalk(walkURL(next),flow,0)
    assert.equal(state.versus,vs)
    assert.equal(state.before,true)
    assert.ok(Math.abs((state.x+.5)*4000-px)<.01)
    assert.ok(Math.abs((state.y+.5)*6000-py)<.01)
  }
  const combined=workflow(project,'confirm')
  const url='?walk='+hash(9)+'&run=confirm&mode=errors&err=both&qa='+front.methods.confirm.quality+'&band=1'
  const state=parseWalk(url,combined,0)
  assert.deepEqual(parseWalk(walkURL(state),combined,0),state)
  for(const change of [r=>r.both=[0,5,9],r=>r.allThree=[1,4,9],r=>r.mesh=hash(8)+'.glb',r=>r.worstXY=[8,90]]){
    const altered=structuredClone(project)
    change(altered.front.balance.confirm)
    assert.throws(()=>workflow(altered,'confirm'))
  }
  for(const change of [r=>r.image=hash(2),r=>r.methods.confirm.mesh=hash(4)+'.glb',
    r=>r.methods.previous.height.original.within1=4,r=>r.methods.joint.spots.centre.n=3,
    r=>r.offsetChecks[1].incompatible=11,r=>r.selectedXY[0][0]=900]){
    const altered=structuredClone(project)
    change(altered.front.relief)
    assert.throws(()=>workflow(altered,'confirm'))
  }
})

function sheet(method='clean'){
  const r=record()
  r.sequence={...r.sequence,total:1,profile:method,control:[]}
  r.frames=[{...r.frames[0],job:'blend48'}]
  r.inputs={blend48:hash(1)}
  r.stats.topology={triangles:10,components:1,boundaryEdges:20,nonmanifoldEdges:0}
  r.stats.views.Front={iou:.99,depth:{valid:12,covered:12,agreeing:12},angle:{valid:12,covered:12,agreeing:10}}
  return r
}

test('colour edge checks follow the original rays and opened mesh',()=>{
  const project=structuredClone(alternatives),front=project.front
  const observed={Upper:{count:33,turn:{edge:6,nearby:3,excess:2}},Waist:null,Lower:null}
  const focus={x:-.1,y:-.2,z:5}
  const e=front.edges={grid:[1364,2046],source:hash(1),observed,models:{},
    views:{Upper:focus,Waist:focus,Lower:focus}}
  for(const name of front.order){
    e.models[name]={build:front.methods[name].build,mesh:sheet().glb,readings:structuredClone(observed)}
  }
  const flow=workflow(project,'clean')
  checkRecord(flow,1,sheet())
  const initial=parseWalk('?walk='+hash(9)+'&run=clean&before=1&versus=previous',flow,0)
  const state=parseWalk(walkURL({...initial,...coverView(front,'Upper')}),flow,0)
  assert.equal(state.region,'torso')
  assert.equal(state.before,false)
  assert.equal(state.x,focus.x)
  assert.throws(()=>coverView(front,'missing'))
  assert.throws(()=>checkRecord(flow,1,{...sheet(),glb:hash(7)+'.glb'}))
  assert.throws(()=>checkRecord(flow,1,{...sheet(),inputs:{blend48:hash(4)}}))
  for(const change of [r=>r.models.previous.build=hash(8),r=>r.views.Upper.x=.6,
    r=>r.observed.Upper.count=31,r=>r.models.clean.readings.Upper.turn.nearby=NaN]){
    const bad=structuredClone(project)
    change(bad.front.edges)
    assert.throws(()=>workflow(bad,'clean'))
  }
})

test('front alternatives share one measured camera and never masquerade as consecutive locks',()=>{
  const front=workflow(alternatives,'clean')
  const baseline=sheet('previous')
  assert.equal(front.count,1)
  checkRecord(front,1,sheet(),baseline)
  assert.throws(()=>checkRecord(front,1,baseline))
  assert.throws(()=>checkRecord(front,1,sheet(),{...baseline,span:1.75}))
  assert.throws(()=>workflow(alternatives,'ten'))
  const broken=structuredClone(alternatives)
  broken.front.methods.previous.valid=15
  assert.throws(()=>workflow(broken,'clean'))
  const closed=sheet()
  closed.stats.topology.boundaryEdges=0
  assert.throws(()=>checkRecord(front,1,closed))
  const url='?walk='+hash(9)+'&run=clean&before=1&mode=errors&err=normal&qa='+hash(5)+'&band=0&mx=.45&my=.2&note=eyelid'
  const state=parseWalk(url,front,0)
  assert.deepEqual(parseWalk(walkURL(state),front,0),state)
  assert.throws(()=>parseWalk(url+'&step=2',front,0))
  assert.throws(()=>parseWalk(url.replace(hash(5),hash(3)),front,0))
  assert.throws(()=>parseWalk(url+'&page=checks',front,0))
  assert.throws(()=>parseWalk(url.replace('clean','previous').replace(hash(5),hash(3)),workflow(alternatives,'previous'),0))
})

test('named sides of the front comparison round trip with camera, mark and error location',()=>{
  const project=structuredClone(alternatives)
  project.front.methods.dense=firstTrial(hash(6),hash(7))
  project.front.order.push('dense')
  const flow=workflow(project,'dense')
  const url='?walk='+hash(9)+'&run=dense&before=1&versus=clean&mode=errors&err=normal&qa='+hash(7)+
    '&region=head&band=0&mx=.45&my=.2&note=eyelid&z=9'
  const state=parseWalk(url,flow,0)
  assert.equal(state.versus,'clean')
  assert.deepEqual(parseWalk(url+'&pin=1',flow,0),state)
  assert.throws(()=>parseWalk(url.split('&mx=')[0]+'&pin=1',flow,0))
  assert.deepEqual(parseWalk(walkURL(state),flow,0),state)
  for(const bad of [url.replace('clean','dense'),url.replace('clean','nope'),url.replace('&before=1',''),
                    url+'&page=inputs',url.replace(hash(7),hash(5))])
    assert.throws(()=>parseWalk(bad,flow,0))
  assert.ok(!walkURL({...state,before:false}).includes('versus'))
})

test('the front table, overlay and incoming first-hit score must all agree',()=>{
  const flow=workflow(alternatives,'clean')
  const r=alternatives.front.methods.clean
  const scores={image:hash(1)+'.png',depth:r.depth,normal:r.normal,valid:r.valid}
  const qa={schema:1,report:hash(8),run:'clean',first:r.first,depthMm:[1,5,20],
    normalDeg:[5,10,25],steps:{[r.build]:{Front:scores}}}
  const examine=q=>qualityRecord(q,hash(9),flow,flow.stages[0],sheet(),0)
  assert.equal(examine(qa),scores)
  assert.throws(()=>examine({...qa,first:{state:'exact'}}))
  assert.throws(()=>examine({...qa,run:'previous'}))
  assert.throws(()=>examine({...qa,report:hash(9)}))
  scores.normal=[6,7,10]
  assert.throws(()=>examine(qa))
})

test('sharing an orbit keeps the exact point while fitting clears it',()=>{
  const base='?walk='+hash(6)+'&run=three&z=12'
  const view=parseWalk(base+'&yaw=18&pivot=.31,.72,-.01',flow,1)
  assert.deepEqual(view.pivot,[.31,.72,-.01])
  assert.deepEqual(parseWalk(walkURL(view),flow,1),view)
  assert.equal(fitView(view).pivot,undefined)
  assert.equal(parseWalk(base+'&yaw=18',flow,1).pivot,undefined)
  assert.doesNotMatch(walkURL({...view,yaw:0}),/pivot/)
  assert.throws(()=>parseWalk(base+'&pivot=1,2,3',flow,1))
  for(const wrong of ['1,2','1,,2','x,2,0','1,2,NaN','1,2,0,4','10001,0,2'])
    assert.throws(()=>parseWalk(base+'&yaw=30&pivot='+wrong,flow,1))
})

test('a rotated crop is tied to its run, camera and source',()=>{
  const front={...workflow(alternatives,'clean')}
  front.front={...front.front,pairs:{fans:{clean:{crops:{head:{}}}}}}
  const uri='?walk='+hash(9)+'&run=clean&source=normal&mode=normal&region=head&crop=1&aligned=1'
  const view=parseWalk(uri,front,0)
  assert.equal(view.aligned,true)
  assert.deepEqual(parseWalk(walkURL(view),front,0),view)
  assert.doesNotMatch(walkURL({...view,source:'depth'}),/aligned/)
  for(const other of ['&before=1','&page=inputs'])assert.throws(()=>parseWalk(uri+other,front,0))
  for(const change of [['crop=1','crop=0'],['head','foot1'],['source=normal','source=depth']])
    assert.throws(()=>parseWalk(uri.replace(...change),front,0))
  assert.throws(()=>parseWalk(uri,workflow(alternatives,'clean'),0))
})

test('front inspection locations are ordinary recoverable views',()=>{
  const front={choice:'candidate',optics:{},balance:{candidate:{worstXY:[739,106]}},
    sensors:{size:[5632,8448]},edges:{grid:[1364,2046]},relief:{lids:{leftLower:[2675,870]}}}
  const stops=frontStops(front)
  assert.equal(stops.length,8)
  assert.equal(new Set(stops.map(t=>t.id)).size,8)
  for(const stop of stops){
    const v=stop.view
    assert.equal(shownStop(stops,v).id,stop.id)
    assert.equal(v.run,front.choice)
    assert.equal(v.mx,null)
    assert.equal(v.page,'sculpt')
  }
  const stop=id=>stops.find(t=>t.id===id).view
  assert.equal(stop('lid').mode,'normal')
  assert.equal(stop('lid').crop,true)
  assert.equal(stop('head').versus,'body')
  assert.equal(stop('error').err,'pair')
  assert.equal(stop('error').band,0)
  assert.equal(Math.floor((stop('error').x+.5)*1364),739)
  assert.equal(shownStop(stops,{region:'foot1',z:6}).id,'foot')
  assert.equal(shownStop(stops,{region:'hand0',z:12}).id,'hand')
})

test('normal sections integrate outward in both directions in the fitted camera, stopping at gaps',()=>{
  const rows=Array.from({length:9},()=>({z:150,slope:2}))
  const solve=k=>traceNormals(rows,4,k,t=>t.slope)
  assert.deepEqual(solve(0),[-8,-6,-4,-2,0,2,4,6,8])
  const p=solve(.8)
  for(let i=0;i<9;i++){
    const expected=1250-(1250-150)*Math.exp(-2*(i-4)/1250)-150
    assert.ok(Math.abs(p[i]-expected)<1e-10)
  }
  rows[2].edge=true
  rows[6].slope=null
  assert.deepEqual(solve(0),[null,null,null,-2,0,2,null,null,null])
  rows[5]=null
  assert.equal(solve(.8)[5],null)
  rows[4].z=null
  assert.ok(solve(.8).every(v=>v==null))
})

test('a reproduced mark reads the same row on every display and error map',()=>{
  const x=685/1364,y=345/2046-Number.EPSILON/8
  const grid={shape:[2046,1364],box:[0,0,5632,8448]}
  const codes=new Uint8Array(1364*2046)
  codes[345*1364+685]=2
  assert.equal(Math.floor(y*2046),344)
  assert.equal(sampleIndex(y,2046),345)
  assert.deepEqual(sectionLocation({size:[5632,8448]},grid,[x,y]),[685,345])
  assert.equal(probe(codes,grid.shape,x,y),'Missing surface')
  assert.equal(probe(codes,grid.shape,x,y-1e-10),'Background')
  assert.equal(probe(codes,grid.shape,1,1),'Outside the image')
})

test('cross sections use actual pixel centres and decode separate slope, angular and height units',async()=>{
  const frame={shape:[3,5],box:[0,0,100,60],tiles:{'0-0':'a','1-0':'b','2-0':'c'}}
  const head={...frame,box:[20,15,80,45]}
  const t={size:[100,60],block:2,grids:{frame,head},inverse:0}
  const tiles={
    a:{x:0,y:0,w:2,h:2,index:[2,3],values:[[1000,1e6,-2e6,623,1100,2100,1],[2000,1e6,-2e6,623,2100,3100,0]]},
    b:{x:2,y:0,w:2,h:2,index:[2,3],values:[[3000,1e6,-2e6,623,3100,4100,0],[4000,1e6,-2e6,623,4100,5100,2]]},
    c:{x:4,y:0,w:1,h:2,index:[1],values:[[0,1e6,-2e6,623,5100,6100,8]]}
  }
  const pixel=870/8448-.5
  assert.deepEqual(sectionLocation({size:[5632,8448]},{shape:[1024,768],box:[2058,0,3594,2048]},
    [2675/5632,pixel+.5]),[308,435])
  assert.equal(sectionGrid(t,[.199,.5],'head'),undefined)
  assert.equal(sectionGrid(t,[.2,.25],'hand0'),'head')
  assert.equal(sectionLocation(t,head,[.8,.5]),null)
  let calls=0
  const get=k=>{calls++;return tiles[k]}
  const a=await sectionSamples(t,'frame',[.5,.5],false,get,2)
  assert.equal(calls,3)
  assert.deepEqual(a.centre,[2,1])
  assert.deepEqual(a.positions[0].point,[.1,.5])
  assert.deepEqual(a.curves.surface,[-2,-1,0,1,null])
  assert.deepEqual(a.curves.normal,[null,-1,0,null,null])
  assert.equal(a.mid.angle,6.23)
  assert.equal(a.mid.v,-2)
  assert.equal(a.mid.mean,4.1)
  assert.equal(a.mid.first,3.1)
  assert.equal(a.rows.at(-1).angle,null)
  assert.deepEqual(sectionRelief(a,2).curves,{})
  for(const tile of Object.values(tiles))tile.values=tile.values.map(v=>[...v.slice(0,4),2e6,-3e6,1915,v.at(-1)])
  const b=await sectionSamples(t,'head',[.5,.5],false,get,2)
  assert.equal(b.mid.wide,19.15)
  assert.equal(b.mid.wv,-3)
  assert.deepEqual(b.curves.wide,[null,-2,0,2,null])
  assert.deepEqual(sectionRelief(b,1).curves,{surface:[0,0,0],wide:[0,0,0]})
  tiles.b.x=1
  await assert.rejects(sectionSamples(t,'head',[.5,.5],true,get,1),/does not match/)
})

test('local relief retains a fine feature through independent range shifts and tilts',()=>{
  const rows=Array.from({length:9},()=>({z:1}))
  const curves={surface:rows.map((_,i)=>2*i-(i===4?.5:0)),normal:rows.map((_,i)=>39-4*i-(i===4?.5:0))}
  const src={rows,radius:4,positions:rows,curves}
  const q=sectionRelief(src)
  assert.deepEqual(q.curves.surface,q.curves.normal)
  assert.equal(q.curves.surface[4],-.5)
  assert.equal(curves.surface[4],7.5)
  rows[6].edge=true
  assert.deepEqual(sectionRelief(src).curves,{})
  assert.throws(()=>sectionRelief(src,6))
})

test('compare the prior mesh on the same uninterrupted section with its own offset and tilt',()=>{
  const rows=Array.from({length:5},()=>({z:1}))
  const src={rows,radius:2,positions:rows,centre:[3,9],pitch:.3,vertical:true,
    curves:{surface:[20,21,22.2,23,24]}}
  const prior={...src,rows:rows.map(r=>({...r})),curves:{surface:[10,8,6.1,4,2]}}
  const q=sectionRelief(src,2,prior)
  assert.ok(Math.abs(q.curves.surface[2]-.2)<1e-8)
  assert.ok(Math.abs(q.curves.prior[2]-.1)<1e-8)
  assert.throws(()=>sectionRelief(src,2,{...prior,centre:[4,9]}),/locations/)
  assert.throws(()=>sectionRelief(src,2,{...prior,vertical:false}),/locations/)
  prior.rows[1].edge=true
  assert.deepEqual(sectionRelief(src,2,prior).curves,{surface:q.curves.surface})
})

test('a profile link reopens on the measured front and retains its exact mark and cut',()=>{
  const plain=workflow(alternatives,'clean')
  const f={...plain,front:{...plain.front,sections:{}}}
  const base='?walk='+hash(9)+'&run=clean&mx=.5&my=.2&note=Upper+lid'
  const url=base+'&panel=section&cut=crop-y-fold'
  const v=parseWalk(url,f,0)
  assert.equal(v.cut,'crop-y-fold')
  assert.deepEqual(parseWalk(walkURL(v),f,0),v)
  assert.throws(()=>parseWalk(url,plain,0))
  assert.throws(()=>parseWalk(url+'&yaw=20',f,0))
  assert.throws(()=>parseWalk(url+'&page=inputs',f,0))
  assert.throws(()=>parseWalk(base+'&cut=frame-y',f,0))
  assert.throws(()=>parseWalk(url.replace('crop-y-fold','crop-x-raw'),f,0))
  assert.doesNotMatch(walkURL({...v,panel:''}),/cut=/)
  const split=url.replace('crop-y-fold','pairs-y-fold')
  assert.throws(()=>parseWalk(split,f,0))
  const withPairs={...f,front:{...f.front,sections:{offsets:{}}}}
  const same=parseWalk(split,withPairs,0)
  assert.equal(same.cut,'pairs-y-fold')
  assert.deepEqual(parseWalk(walkURL(same),withPairs,0),same)
})

test('native readouts preserve an excluded observation before display mapping',async()=>{
  const bytes=Buffer.alloc(34)
  ;[.125,-.875,.125,2.25,1,0,0,-12].forEach((v,i)=>bytes.writeFloatLE(v,4*i))
  bytes[32]=1
  const grid={size:[2,1],tiles:{'0-0':hash(4)},box:[2,1,6,3]}
  const item={items:{frame:{box:[0,0,8,4]},part:grid},block:96,reasons:['Included','Grazing']}
  const tile={x:0,y:0,w:2,h:1,values:bytes.toString('base64')}
  const get=key=>{assert.equal(key,hash(4));return tile}
  assert.deepEqual(await nativePoint(item,'part',[.375,.5],get),
    {pixel:[0,0],normal:[.125,-.875,.125],depth:2.25,reason:'Grazing'})
  assert.equal((await nativePoint(item,'part',[.5,.5],get)).depth,-12)
  assert.equal(await nativePoint(item,'part',[.75,.5],get),null)
  await assert.rejects(nativePoint(item,'part',[.3,.5],()=>({...tile,x:1})),/Wrong native tile/)
  await assert.rejects(nativePoint(item,'part',[.3,.5],()=>({...tile,values:'AAAA'})),/Wrong native tile/)
  bytes.writeFloatLE(NaN,12)
  await assert.rejects(nativePoint(item,'part',[.3,.5],()=>({...tile,values:bytes.toString('base64')})),/Invalid original/)
})

test('masked and full sensor links remain separate and never leak into a clay comparison',()=>{
  const f=workflow(alternatives,'clean')
  const g={...f,front:{...f.front,nativeMaps:{}}}
  const link='?walk='+hash(9)+'&run=clean&region=head&source=normal'
  for(const name of ['masked','backdrop']){
    const q=link+'&'+name+'=1'
    assert.throws(()=>parseWalk(q,f,0))
    const v=parseWalk(q,g,0)
    assert.equal(v[name],true)
    assert.deepEqual(parseWalk(walkURL(v),g,0),v)
    assert.doesNotMatch(walkURL({...v,source:'source'}),/masked|backdrop/)
    assert.doesNotMatch(walkURL({...v,before:true}),/masked|backdrop/)
  }
  assert.throws(()=>parseWalk(link+'&masked=1&backdrop=1',g,0))
})

test('one click frames the requested side without changing either panel',()=>{
  const joints=Array.from({length:63},(_,i)=>[i<21?45:i<42?81:13,20,.96])
  const regions=frontRegions({joints,size:[100,200]})
  assert.deepEqual(regions.map(r=>r.id),['','head','torso','hand1','hand0','foot0','foot1'])
  assert.equal(regions[3].label,'Left hand')
  const s={source:'normal',mode:'depth',v:0,z:15,x:.3,y:.1,region:'',yaw:0,pitch:0,mx:.4,my:.15,note:'finger',scored:true}
  const out=frameRegion(s,regions[3])
  assert.equal(out.region,'hand1')
  assert.equal(out.crop,true)
  for(const k of ['mode','source','mx','my','note','scored'])assert.equal(out[k],s[k])
  assert.equal(frameRegion({...out,crop:false},regions[4]).crop,false)
  assert.equal(frameRegion({...out,before:true},regions[4]).before,true)
  assert.equal(frameRegion(out,regions[0]).z,1)
  assert.equal(frameRegion(out,regions[0]).region,'')
})

test('links keep the actual input separate from masks and comparisons',()=>{
  const plain=workflow(alternatives,'clean')
  const inputs={normal:{body:{}},local:{head:{rotation:{}}},depth:{rim:{}}}
  const maps={inputs,inspection:{},items:{head:{scoreMask:'test'}}}
  const f={...plain,front:{...plain.front,nativeMaps:maps,choice:'clean'}}
  const base='?walk='+hash(9)+'&run=clean&source=normal&region=head'
  const view=parseWalk(base+'&feed=rotation&crop=1&edge=photo',f,0)
  assert.deepEqual(parseWalk(walkURL(view),f,0),view)
  assert.equal(inputLayer(maps,view),inputs.local.head.rotation)
  for(const bad of ['&feed=rotation','&feed=body&crop=1','&feed=absent','&feed=toString',
    '&feed=body&backdrop=1','&feed=body&masked=1','&feed=rim','&feed=body&before=1','&feed=body&page=inputs']){
    assert.throws(()=>parseWalk(base+bad,f,0))
  }
  assert.throws(()=>parseWalk(base+'&feed=body',plain,0))
  const scored=parseWalk(base+'&crop=1&scored=1&edge=sculpt',f,0)
  assert.deepEqual(parseWalk(walkURL(scored),f,0),scored)
  assert.throws(()=>parseWalk(base+'&scored=1&crop=1&backdrop=1',f,0))
  const pixel=base+'&mx=.5&my=.2&panel=details&surface=1'
  const reading=parseWalk(pixel,f,0)
  assert.deepEqual(parseWalk(walkURL(reading),f,0),reading)
  for(const s of ['&surface=1','&surface=1&panel=details','&mx=.5&my=.2&panel=quality&surface=1'])
    assert.throws(()=>parseWalk(base+s,f,0))
  assert.doesNotMatch(walkURL({...reading,panel:''}),/surface/)
  const trace=base+'&panel=details&weights=1'
  assert.throws(()=>parseWalk(trace,f,0))
  inputs.trace={}
  const point=parseWalk(trace,f,0)
  assert.deepEqual(parseWalk(walkURL(point),f,0),point)
  assert.doesNotMatch(walkURL({...point,panel:''}),/weights/)
  assert.doesNotMatch(walkURL({...view,source:'source'}),/feed=/)
})

test('the contour trial has its own outline and never borrows a quality overlay',()=>{
  const plain=workflow(alternatives,'clean')
  const base='?walk='+hash(9)+'&run=clean&source=normal&region=head'
  const f={...plain,front:{...plain.front,choice:'clean',nativeMaps:{inspection:{trial:{changes:true}},inputs:{normal:{body:{}}}}}}
  const trial='&before=1&versus=contour'
  for(const params of [trial,trial+'&mode=normal&yaw=10','&edge=contour&feed=body','&edge=contour&panel=details','&edge=difference']){
    const view=parseWalk(base+params,f,0)
    assert.deepEqual(parseWalk(walkURL(view),f,0),view)
    assert.throws(()=>parseWalk(base+params,plain,0))
  }
  for(const bad of [trial+'&mode=errors',trial+'&edge=contour',trial+'&feed=body','&versus=contour'])
    assert.throws(()=>parseWalk(base+bad,f,0))
})

test('input tiles preserve inferred samples, units, lossless precision and empty grid cells',async()=>{
  for(const width of [4,8]){
    const bytes=Buffer.alloc(2+width*2)
    bytes[1]=2
    const n=width===4?-.125:Math.PI
    if(width===4)bytes.writeFloatLE(n,2+width)
    else bytes.writeDoubleLE(n,2+width)
    const grid={channels:1,width,units:'metres',size:[2,1],tiles:{'0-0':hash(4)},box:[2,1,6,3]}
    const maps={items:{frame:{box:[0,0,8,4]}},inputs:{block:96,states:['Excluded','Input','Inferred support']}}
    const get=()=>({x:0,y:0,w:2,h:1,values:bytes.toString('base64')})
    assert.deepEqual(await inputPoint(maps,grid,[.5,.5],get),
      {pixel:[1,0],reason:'Inferred support',numbers:[n],units:'metres'})
    assert.deepEqual(await inputPoint(maps,grid,[.375,.5],get),{pixel:[0,0],reason:'Excluded'})
    assert.deepEqual(await inputPoint(maps,{...grid,tiles:{}},[.375,.5],get),{pixel:[0,0],reason:'Excluded'})
    assert.equal(await inputPoint(maps,grid,[.75,.5],get),null)
    await assert.rejects(inputPoint(maps,grid,[.5,.5],()=>({...get(),w:1})),/Different sculpt/)
    bytes[1]=20
    await assert.rejects(inputPoint(maps,grid,[.5,.5],get),/Unrecognised/)
  }
})

test('offset pairs cannot silently change the original section or use a cutout',async()=>{
  const frame={shape:[1,1],box:[0,0,4,4],tiles:{'0-0':'tile'},offsets:true}
  const section={size:[4,4],block:96,grids:{frame,head:frame},inverse:0}
  const row=[2000,0,0,700,4000,3000,3500,2500,12,2300,0]
  const get=()=>({w:1,h:1,x:0,y:0,index:[0],values:[row]})
  const read=(pairs,source='frame')=>sectionSamples(section,source,[.5,.5],true,get,1,pairs)
  const original=await read(false),paired=await read(true)
  assert.deepEqual(original.mid,paired.mid)
  assert.equal(original.curves.first[1],2)
  assert.equal(original.curves.mean[1],1)
  assert.equal(original.curves.even,undefined)
  assert.equal(paired.curves.first,undefined)
  assert.equal(paired.curves.even[1],1.5)
  assert.equal(paired.curves.odd[1],.5)
  assert.equal(paired.mid.support,.75)
  assert.equal(paired.mid.matched,2.3)
  await assert.rejects(read(true,'head'),/offsets/)
  row[8]=0
  await assert.rejects(read(false),/support/)
})

test('inferred positions disclose their source, omitted pixels and calibrated heights',async()=>{
  const items={frame:{size:[2,2],box:[0,0,8,8],tiles:{'0-0':hash(7)}}}
  const body={size:[4,4],box:items.frame.box,tiles:{'0-0':'depth'},width:4,channels:1,units:'metres'}
  const trace={shape:[4,4],tiles:{'0-0':'origins'},scale:2,zero:3}
  const maps={items,block:96,reasons:['Included','Border'],inputs:{trace,block:96,depth:{body},states:['Excluded','Input']}}
  const native=Buffer.alloc(4*17),height=Buffer.alloc(16*5)
  for(const [i,x] of [2.5,2.25,2.75,90].entries())native.writeFloatLE(x,16*i+12)
  native[67]=1
  height[5]=1
  height.writeFloatLE(1,16+4*5)
  const row=[1,1,0,1]
  const get=id=>id==='origins'?{x:0,y:0,w:4,h:4,index:[6],values:[row]}:
    id==='depth'?{x:0,y:0,w:4,h:4,values:height.toString('base64')}:
      {x:0,y:0,w:2,h:2,values:native.toString('base64')}
  const read=()=>bodyOrigin(maps,{pixel:[2,1]},{numbers:[.4]},get)
  const a=await read()
  assert.equal(a.borrowed,true)
  assert.deepEqual(a.source,[1,1])
  assert.deepEqual(a.parts.map(x=>x.weight),[9,3,3,0])
  assert.equal(a.mass,15)
  assert.equal(a.z,1)
  row[3]=0
  await assert.rejects(read(),/donor/)
  row[3]=1
  height.writeFloatLE(2,16+4*5)
  await assert.rejects(read(),/registered depth/)
})

test('a contact can only change the photo mask at the documented hand pixels',()=>{
  const topology={vertices:6,triangles:4,components:1,nonmanifoldEdges:0,boundaryEdges:6}
  const a={region:'hand0',xy:[13,21],inside:[2113,2014],pixels:4,scored:0}
  const c={choice:'keep',total:11,lost:0,holes:0,cells:[a]}
  const cuts=(contact,t=topology)=>contourCuts({contact,changes:true,topology:t},[100,90])
  assert.deepEqual(contourCuts({},[100,90]),[])
  assert.deepEqual(cuts(c),[2014,2113])
  assert.throws(()=>cuts({...c,cells:[a,a]}))
  assert.throws(()=>cuts({...c,cells:[{...a,inside:[2326]}]}))
  assert.throws(()=>cuts({...c,cells:[{...a,region:'head'}]}))
  assert.throws(()=>cuts(c,{...topology,components:2}))
  const changed={...c,lost:1,cells:[{...a,scored:1}]}
  assert.throws(()=>cuts(changed))
  assert.deepEqual(cuts({...changed,choice:'colour'}),[2014,2113])
})

test('the map comparison always names the original grid and keeps its position across reload',()=>{
  const plain=workflow(alternatives,'clean')
  const base='?walk='+hash(9)+'&run=clean&source=normal&region=head'
  const maps={items:{frame:{normal:'body',depth:'depth',size:[6,9]},head:{normal:'crop',size:[12,16]}},
    inputs:{comparison:{},normal:{body:{},detail:{},normal1536:{image:'high',size:[12,18]}},local:{head:{rotation:{}}}}}
  const f={...plain,front:{...plain.front,choice:'clean',nativeMaps:maps}}
  for(const [suffix,src] of [['','body'],['&feed=body','body'],['&feed=rotation&crop=1','crop'],['&feed=detail','high']]){
    for(const n of [0,42,100]){
      const view=parseWalk(base+suffix+'&split='+n,f,0)
      assert.equal(view.split,n)
      assert.equal(originalMap(maps,view).image,src)
      assert.deepEqual(parseWalk(walkURL(view),f,0),view)
      assert.doesNotMatch(walkURL({...view,source:'source'}),/split=/)
      assert.doesNotMatch(walkURL({...view,backdrop:true}),/split=/)
    }
  }
  for(const value of ['','01','101','2.3','-1','50&backdrop=1','50&masked=1'])
    assert.throws(()=>parseWalk(base+'&split='+value,f,0))
  assert.throws(()=>parseWalk(base+'&split=40',plain,0))
})

test('compare heights in common units and distinguish sample centres and direction bases',()=>{
  const grid={box:[0,0,200,300],size:[100,150]}
  const p={trace:{zero:2,scale:1.5},camera:{inverse_distance:.5},calibration:[-1,2.1]}
  const maps={items:{frame:{...grid,size:[50,75]}},inputs:p}
  const model={pixel:[2,5],normal:[1,0,0],depth:1.9}
  const picked={pixel:[5,10],units:'log metres',numbers:[-Math.log1p(-.05)/.5]}
  const compare=extra=>pairedReading(maps,'frame',model,grid,{...picked,...extra})
  assert.deepEqual(sampleCentre(grid,picked.pixel),[10.5,20.5])
  const h=compare()
  assert.equal(h.separation,Math.SQRT2)
  assert.ok(Math.abs(h.original-.15)<1e-10)
  assert.ok(Math.abs(h.selected-.1)<1e-10)
  assert.ok(Math.abs(compare({units:'model',numbers:[2]}).selected-.1)<1e-10)
  assert.equal(compare({units:'direction',numbers:[0,1,0]}).angle,90)
  assert.equal(compare({units:'chart',numbers:[0,1,0]}).angle,undefined)
  assert.equal(compare({numbers:null}).selected,undefined)
  assert.equal(pairedReading(maps,'frame',null,grid,picked),null)
})

test('a contact mark follows the triangle sample in the registered close-up',async()=>{
  const id='5'.repeat(64),row={x:4,y:0,w:2,h:4,index:[5],values:[[46000,16000,32300,5178,2500]]}
  const grid={size:[6,5],readings:{block:4,tiles:{'1-0':id}}}
  const get=async k=>{assert.equal(k,id);return row}
  assert.deepEqual(await fingerSample(grid,[5,2],get),{centre:[4.6,1.6],sample:[3.23,.5178],prior:.25})
  assert.equal(await fingerSample(grid,null,get),null)
  await assert.rejects(fingerSample(grid,[5,3],get),/Invalid finger/)
  await assert.rejects(fingerSample(grid,[1,2],get),/Missing finger/)
  await assert.rejects(fingerSample(grid,[5,2],async()=>({...row,w:1})),/Different finger/)
})

test('joint displacement uses a signed difference on a visible body grid only',async()=>{
  const fit={shape:[3,7],block:4,tiles:{'1-0':hash(1)},movementUm:[100,515,1207]}
  const p={numbers:[0,0,1],pixel:[6,2]}
  const row={x:4,y:0,w:3,h:3,index:[0,8],values:[[9,1000],[-112,501]]}
  const get=async id=>{assert.equal(id,hash(1));return row}
  assert.deepEqual(await changeAt(fit,p,p,get),{mm:-.112,weight:.501})
  assert.equal(await changeAt(fit,{},p,get),null)
  assert.equal(await changeAt(fit,p,null,get),null)
  assert.equal(await changeAt(null,p,p,get),null)
  await assert.rejects(changeAt(fit,p,{...p,pixel:[5,2]},get),/Missing displacement/)
  await assert.rejects(changeAt(fit,p,p,async()=>({...row,h:4})),/Different displacement/)
  row.values[1]=[42,0]
  await assert.rejects(changeAt(fit,p,p,get),/Invalid displacement/)
})

test('jaw inspector distinguishes a fixed location from a missing head prediction',async()=>{
  const table={shape:[3,7],tiles:{'1-0':hash(1)}}
  const method={movement:{mm:[.04,.8,17]}}
  const fit={jaw:{table,methods:{boundedbanks:method,banks:method}},block:4}
  const p={numbers:[0,0,1],pixel:[6,2]}
  const t={x:4,y:0,w:3,h:3,index:[8],values:[[-473,-3945,-16966,329111,-16299,1,345,457,981]]}
  const get=async id=>{assert.equal(id,hash(1));return t}
  assert.deepEqual(await bankAt(fit,p,p,get),{mm:-16.966,prior:-.473,bounded:-4.418,weight:1,
    head:-16.299,raw:.329111,crops:3.45,tight:4.57,wide:9.81})
  for(const x of [0,4]){
    const pt={...p,pixel:[x,2]}
    assert.deepEqual(await bankAt(fit,pt,pt,get),{mm:0,weight:0})
  }
  assert.equal(await bankAt(fit,p,{},get),null)
  await assert.rejects(bankAt(fit,p,{...p,pixel:[0,2]},get),/Different jaw pixel/)
  await assert.rejects(bankAt(fit,p,p,async()=>({...t,h:4})),/Different jaw grid/)
  t.values[0].push(-17440,1418)
  const exact=await bankAt(fit,p,p,get)
  assert.equal(exact.mean,1.418)
  assert.equal(exact.current,-17.44)
  t.values[0][9]+=3
  await assert.rejects(bankAt(fit,p,p,get),/Invalid jaw/)
  t.values[0].length=9
  t.values[0][5]=0
  await assert.rejects(bankAt(fit,p,p,get),/Invalid jaw/)
  t.values[0].splice(3,2,0,0)
  assert.equal((await bankAt(fit,p,p,get)).head,null)
  t.values[0][2]=17101
  await assert.rejects(bankAt(fit,p,p,get),/Invalid jaw/)
})

test('native references keep the saved mark and distinguish the scoring view from the hand',()=>{
  const plain=workflow(alternatives,'clean')
  const items={hand1:{size:[768,1024]},frame:{size:[682,1023]}}
  const nativeMaps={inputs:{},outline:'alpha',items}
  const f={...plain,front:{...plain.front,choice:'clean',nativeMaps}}
  const old='?walk='+hash(9)+'&run=clean&region=hand1&z=10&x=.4&mx=.91&my=.42&page=inputs&field=normal'
  const original=parseWalk(old,f,0)
  assert.equal(original.ref,undefined)
  const next=referenceView(original,items,'normal')
  assert.equal(next.ref,'photo')
  assert.equal(next.crop,true)
  for(const field of ['depth','normal','mask']){
    const entry=referenceView(next,items,field)
    assert.deepEqual(parseWalk(walkURL(entry),f,0),entry)
    for(const k of ['mx','my','z','x','region'])assert.equal(entry[k],original[k])
    assert.equal(changePage(entry,'sculpt',1).ref,undefined)
  }
  const whole=referenceView(next,items,'depth','frame')
  assert.equal(whole.crop,false)
  assert.equal(whole.region,'hand1')
  for(const bad of ['&ref=bad','&ref=original&raw=1','&ref=photo&crop=1&conflict=1'])
    assert.throws(()=>parseWalk(old+bad,f,0))
  assert.throws(()=>parseWalk(old+'&ref=photo',plain,0))
})
