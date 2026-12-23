import test from 'node:test'
import assert from 'node:assert/strict'
import {restore, serialize, viewport, matched, defaultPair, choices, historyLabel,sequenceSteps,pairedGain,fixedLimit,cameraUse,cameraRole} from '../proof/81-sculpt/state.js'

test('a later guide is already part of the shape, only the checks stay withheld',()=>{
  const frames=[{name:'Front',job:'one',used:true},{name:'Left',job:'two',used:false},{name:'Other',job:'three',used:false}]
  const first={frames,sequence:{control:['Other']}}
  const guide={...first,settings:{trial:{inputs:['one','two']}}}
  const offset={...first,settings:{trial:{recipe:{calibrate:[1]}}}}
  assert.equal(cameraRole(guide,0),'Locked')
  assert.equal(cameraRole(guide,1),'Shape guide')
  assert.equal(cameraRole(first,1),'Later step')
  assert.equal(cameraUse([first,guide],2),'Withheld')
  assert.equal(cameraUse([offset,guide],1),'A landmarks · B shape guide')
  assert.equal(cameraRole({...guide,sequence:null},1),'Withheld')
  assert.equal(cameraRole({frames},0),'Fit')
  const trial={frames,task:'3.1',stage:'first-control',sequence:{total:1}}
  assert.equal(cameraRole(trial,0),'Fit')
  assert.equal(cameraRole({...trial,sequence:{total:10}},0),'Locked')
})
import {projectMask, difference} from '../proof/81-sculpt/overlay.js'
import {comparisons} from '../proof/81-sculpt/guide.js'
const catalog=['new','old'].map(key=>({key,subject:'sample',calibration:'fixed'}))
test('ordered review compares the actual incoming frame and never adds an unused camera',()=>{
  const rows=[3,2,1].map(n=>({subject:'sample-sequence',key:'s'+n,fitCount:n,calibration:'set',
    stage:'near-0'+n,views:4}))
  const record={...rows[1],sequence:{profile:'near',index:2,total:3},
    frames:['Front','Side','Back','Check'].map(name=>({name}))}
  const others=[{...rows[0],key:'other',stage:'range-03'},{...rows[0],key:'wrong',calibration:'other'}]
  assert.deepEqual(sequenceSteps(record,'s2',[...others,...rows]),[
    {name:'Front',a:'s1',b:'s1',v:0},{name:'Side',a:'s1',b:'s2',v:1},
    {name:'Back',a:'s2',b:'s3',v:2}
  ])
  assert.deepEqual(defaultPair(rows),{a:'s1',b:'s3'})
  assert.equal(historyLabel(rows),'3 steps · near')
  assert.equal(historyLabel(rows,{sequence:{total:3,profile:'paired'}}),'3 steps · paired')
  assert.deepEqual(sequenceSteps({},'',rows),[])
})
test('multi-word profile names resolve only steps with the exact same family',()=>{
  const sequence={profile:'lock-ten',family:'a'.repeat(64),index:1,total:2}
  const record={sequence,subject:'subject',calibration:'v1',frames:[{name:'Front'},{name:'Left'}]}
  const rows=['lock-ten-bbbbbbbbbbbbbbbb-02','lock-ten-aaaaaaaaaaaaaaaa-extra-02','lock-ten-aaaaaaaaaaaaaaaa-02']
    .map((stage,i)=>({subject:'subject',calibration:'v1',stage,fitCount:2,key:'key'+i}))
  assert.deepEqual(sequenceSteps(record,'start',rows)[1],{name:'Left',a:'start',b:'key2',v:1})
})
test('a rear update can improve depth without changing the boundary',()=>{
  const stats=(z,n)=>({views:{Rear:{iou:.91,depth:{within:z},angle:{within:n}}}})
  const a={stats:stats(.34,.59)},b={parent:'a',stats:stats(.74,.74),sequence:{index:3},
    diagnostic:{stage:{view:'Rear'},chart:{minimumMm:1}}}
  assert.equal(pairedGain(a,b,'a'),'Rear · overlap 91.0% → 91.0% · depth 34.0% → 74.0% · normals 59.0% → 74.0%')
  assert.equal(pairedGain(a,b,'other'),null)
  assert.equal(pairedGain(a,{...b,parent:null},'a'),null)
})
test('adding a locked sheet leaves the earlier outside rays visible',()=>{
  const stage={view:'Left',before:{inside:9200,outside:800}}
  const shape={diagnostic:{sheet:true,stage}}
  assert.equal(fixedLimit(shape).label,'Overlap limit 92.0%')
  assert.match(fixedLimit(shape).reason,/800 pixels.*Left/)
  assert.equal(fixedLimit({diagnostic:{stage}}),null)
  assert.equal(fixedLimit({diagnostic:{sheet:true,stage:{}}}),null)
  const stats={views:{Left:{iou:.82,depth:{within:.67},angle:{within:.78}}}}
  const b={...shape,parent:'a',stats,sequence:{index:2}}
  assert.match(pairedGain({stats},b,'a'),/overlap 82.0%.*depth 67.0%.*normals 78.0%/)
  assert.equal(pairedGain({stats},b,'c'),null)
})
test('review location pins both builds, camera, mark, light and separate conjecture',()=>{
  const s=restore('?a=old&b=new&v=2&light=0&pitch=-6.2&x=.3&z=4&mode=normal&source=depth&mx=0&my=.2&note=hole&cause=A%26B',catalog)
  assert.deepEqual(restore(serialize(s),catalog.slice().reverse()),s)
  assert.equal(s.cause,'A&B')
  assert.equal(s.mx,0)
})
test('unavailable or inconsistent evidence is never replaced with the latest',()=>{
  for(const s of ['?a=missing&b=new','?a=old','?subject=other','?v=-1','?z=Infinity','?mx=0']){
    assert.throws(()=>restore(s,catalog))
  }
  assert.throws(()=>restore('?a=new&b=old',[catalog[0],{...catalog[1],calibration:'other'}]))
})
test('image and orthographic camera share pixel centres at arbitrary crop',()=>{
  const frame={shape:[70,95],camera:{scale:100,offset:[46.7,30.2]}}
  for(const [w,h] of [[333,500],[350,255]]){
    const r=viewport({x:.22,y:-.04,z:2.7},frame,w,h)
    const [l,right,top,bottom]=r.frustum
    assert.ok(Math.abs((.12-l)/(right-l)*w-(r.left+(46.7+12+.5)*r.width/95))<1e-10)
    assert.ok(Math.abs((top-.1)/(top-bottom)*h-(r.top+(30.2-10+.5)*r.height/70))<1e-10)
  }
})
test('off-centre perspective and mask project onto the same cropped sensor pixels',()=>{
  const camera={R:[[1,0,0],[0,1,0],[0,0,1]],scale:100,offset:[51,31,.02],center:[48.2,33.3],inverse_distance:.5}
  const frame={shape:[70,95],camera}
  const points=[[.12,.1,.2],[-.12,.14,-.2],[0,-.11,.1]]
  const uv=points.map(([x,y,z])=>[48.2+(100*x+51-48.2)/(1-.5*z),33.3+(-100*y+31-33.3)/(1-.5*z)])
  for(const [w,h] of [[333,500],[350,255]]){
    const r=viewport({x:.22,y:-.04,z:2.7},frame,w,h)
    const [l,right,top,bottom]=r.frustum,[a,b,d]=r.lens
    for(const [i,[x,y,z]] of points.entries()){
      assert.ok(Math.abs(((x-a)*d/(d-z)-l)/(right-l)*w-(r.left+(uv[i][0]+.5)*r.width/95))<1e-10)
      assert.ok(Math.abs((top-(y-b)*d/(d-z))/(top-bottom)*h-(r.top+(uv[i][1]+.5)*r.height/70))<1e-10)
    }
  }
  const other={...frame,camera:{R:camera.R,scale:1,offset:[0,0,0]}}
  assert.deepEqual(projectMask(frame,points.flat(),[0,1,2]),projectMask(other,uv.flatMap(([u,v])=>[u,-v,0]),[0,1,2]))
  assert.throws(()=>projectMask(frame,[0,0,2],[]))
  assert.throws(()=>viewport({x:0,y:0,z:1},{...frame,camera:{...camera,center:[1]}},300,300))
})
test('a marked orbit has a canonical, repeatable URL across fresh sessions',()=>{
  const state={...restore('?a=old&b=new',catalog),mx:.6,my:.7,note:'Overlap?',cause:'x & y',z:1.55,light:24}
  const link=serialize(state)
  assert.equal(serialize(restore(link,catalog)),link)
})
test('fixed metric fields allow a withheld-to-fit comparison only at identical calibration',()=>{
  const a={subject:'sample',calibration:'coarse',registration:'r',absolute:true,frames:[{name:'top',used:false,depth:'d',camera:{scale:10}}],stats:{views:{top:{depth:{tolerance:.03}}}}}
  const b=structuredClone(a)
  b.calibration='fine'
  b.frames[0].used=true
  assert.ok(matched(a,b))
  b.frames[0].camera.scale=11
  assert.ok(!matched(a,b))
  b.frames[0].camera.scale=10
  b.frames[0].depth='other'
  assert.ok(!matched(a,b))
  b.frames[0].depth='d'
  b.absolute=false
  assert.ok(!matched(a,b))
})
test('diagnostic replays leave the full trial and the ten-view control easy to find',()=>{
  const rows=(names,calibration,fitCount,other={})=>names.split(' ').map(stage=>({
    key:calibration+stage,stage,subject:'study',calibration,fitCount,views:10,...other,
  }))
  const partial=rows('both depth strict','test',4)
  const aligned=rows('guided fit both nominal strict','full',10)
  assert.deepEqual(defaultPair([...partial,...aligned]),{a:'fullfit',b:'fullguided'})
  assert.deepEqual(defaultPair(partial),{a:'teststrict',b:'testboth'})
  assert.equal(historyLabel(partial),'4 fit · 6 withheld')
  const controls=[['extra',11,.017],['fine',10,.0085],['original',10,.017]]
    .flatMap(([key,n,step])=>rows('stop open both depth strict',key,n,{step,views:12,absolute:true}))
  assert.deepEqual(defaultPair(controls),{a:'originalstrict',b:'originalboth'})
  assert.equal(historyLabel(controls),'17.0 mm · 11 fit')
})
test('an old pin survives a new check on identical bytes',()=>{
  const rows=catalog.map(r=>({...r,glb:'same.glb',stage:'one'}))
  assert.equal(choices(rows,'new').length,1)
  assert.deepEqual(choices(rows,'old'),rows)
})
test('findings link only to available measured builds when local revisions exist',()=>{
  const report={trials:{orla:{fit:'old',guided:'new'}}}
  const entries=[{...catalog[1],key:'later'}, ...catalog]
  const links=comparisons(report,entries)
  assert.equal(links.length,1)
  const s=restore(links[0].href,entries)
  assert.deepEqual([s.a,s.b,s.v],['old','new',2])
  assert.deepEqual(comparisons(report,entries.slice(0,2)),[])
})
test('outline differences include each edge once, even with repeated or reversed triangles',()=>{
  const frame={shape:[4,5],camera:{scale:2,offset:[1,1,0],R:[[1,0,0],[0,1,0],[0,0,1]]}}
  const vertices=[0,0,0,1,0,0,0,-1,0]
  const projected=projectMask(frame,vertices,[0,1,2,2,1,0,0,0,1])
  assert.deepEqual([...projected],[0,0,0,0,0, 0,1,1,1,0, 0,1,1,0,0, 0,1,0,0,0])
  const source=projected.slice()
  source[4]=1
  source[6]=0
  const d=difference(source,projected)
  assert.equal(d.missed,1)
  assert.equal(d.outside,1)
  assert.notDeepEqual(d.rgba.slice(16,20),d.rgba.slice(24,28))
  assert.throws(()=>restore('?mode=errors&yaw=1',catalog))
})
