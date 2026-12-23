import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {photoQuery,decodeSamples,photoValue,decodeSlopes} from '../proof/82-references/state.js'
import {deflateSync} from 'node:zlib'
test('a map shortcut expands to a complete comparison before a pixel is shared',()=>{
  const geometry='1'.repeat(64), a='2'.repeat(64), source='3'.repeat(64)
  const menu={schema:1,methods:[a],source}
  const view=parse(photoQuery('?fields='+geometry+'&region=Face',menu))
  assert.equal(view.person,'orla')
  assert.equal(view.a,a)
  assert.equal(view.b,a)
  assert.equal(view.l,'normal')
  assert.equal(view.r,'depth')
  assert.equal(view.region,'Face')
  assert.equal(view.geometry,geometry)
  const saved=url({...view,l:'colour',r:'agreement',mx:111,my:222,on:'a'})
  assert.equal(parse(saved).r,'agreement')
  assert.equal(parse(saved).l,'colour')
  assert.equal(parse(saved).mx,111)
  assert.equal(parse(saved).geometry,geometry)
  assert.equal(photoQuery(saved,null),saved)
  for(const id of ['bad',geometry+'&orbit='+geometry,geometry+'&a='+a])
    assert.throws(()=>photoQuery('?fields='+id,menu))
})
test('numeric samples reproduce signed 16-bit directions and height, with a distinct background',async()=>{
  const bytes=new Uint8Array(27)
  const values=new DataView(bytes.buffer)
  for(const [i,t] of [1,32768,32768,65535].entries())values.setUint16(9+2*i,t,true)
  bytes[17]=12
  const packed={width:3,height:1,bytes:deflateSync(bytes).toString('base64')}
  const read=await decodeSamples(packed)
  assert.deepEqual(read(1,0),{normal:[-1,0,0],mm:250,leading:12})
  assert.deepEqual(photoValue(bytes.subarray(9)),read(1,0))
  assert.equal(read(2,0),null)
  assert.throws(()=>read(-1,0))
  assert.throws(()=>read(1.5,0))
  values.setUint16(15,0,true)
  assert.throws(()=>photoValue(bytes,9))
  for(const width of [1,4,0,-1,257])await assert.rejects(decodeSamples({...packed,width}))
})
test('the public viewer pointers refer to the current pair and its numerical readings',()=>{
  const read=file=>readFileSync(new URL('../proof/'+file,import.meta.url),'utf8')
  const pair=JSON.parse(read('83-body/photo-front.json'))
  const inspect=JSON.parse(read('83-body/photo-inspector.json'))
  const viewer=read('82-references/reference.js')
  assert.equal(pair.menu,inspect.menu)
  assert.ok(viewer.includes("const photoMenu='"+pair.menu+"'"))
  assert.ok(viewer.includes("const slopeIndex='"+inspect.index+"'"))
  assert.deepEqual(Object.keys(inspect.counts).sort(),Object.keys(pair.keys).sort())
  assert.equal(inspect.counts.maps.reduce((a,b)=>a+b),10808531)
})

test('a slope reading distinguishes a missing neighbour, the background and a real 0° angle',async()=>{
  const values=Buffer.alloc(32)
  for(const [index,n] of [32768,32768,65535,0,65535,32768,32768,1834,0,0,0,65535].entries())
    values.writeUInt16LE(n,index*2)
  const load=()=>decodeSlopes({width:4,height:1,bytes:deflateSync(values).toString('base64')})
  const read=await load()
  assert.deepEqual(read(0,0),{slope:[0,0,1],degrees:0})
  assert.deepEqual(read(1,0),{slope:[1,0,0],degrees:18.34})
  assert.deepEqual(read(2,0),{slope:null,degrees:null})
  assert.equal(read(3,0),null)
  values.writeUInt16LE(18001,14)
  const invalid=await load()
  assert.throws(()=>invalid(1,0))
})

import {faceComparison,geometryKeys} from '../proof/82-references/state.js'
test('one photograph can switch geometry methods without losing the comparison or mark',()=>{
  const a='1'.repeat(64),b='2'.repeat(64),source='3'.repeat(64),geometry='4'.repeat(64)
  const row={a,b,geometry,person:'orla',region:'Face',l:'slope',r:'normal',on:'a',mx:2675,my:847}
  for(const [key,value] of Object.entries(row))assert.equal(parse(url(row))[key],value)
  const index={source,schema:1,methods:[a,b]}
  assert.deepEqual(geometryKeys(index,source,a,b),[a,b])
  assert.deepEqual(geometryKeys(null,source,a,a),[a])
  for(const bad of [{source:b},{methods:[a,a,b]},{methods:[a,b,'../x']},{methods:[b]},{schema:2}]){
    assert.throws(()=>geometryKeys({...index,...bad},source,a,b))
  }
  for(const bad of [{person:'other'},{poses:geometry},{geometry:'bad'},{a:null,b:null}]){
    assert.throws(()=>parse(url({...row,...bad})))
  }
})
test('face windows follow both original photographs and reject a different build',()=>{
  const a='1'.repeat(64),b='2'.repeat(64),faces='3'.repeat(64)
  const state={a,b,faces,person:'orla',region:'Face',areas:'1',prompts:'1'}
  for(const [k,v] of Object.entries(state))assert.equal(parse(url(state))[k],v)
  for(const extra of [{person:'other'},{poses:faces},{faces:'fake'},{a:null,b:null}]){
    assert.throws(()=>parse(url({...state,...extra})))
  }
  const pixels=key=>({Front:{images:{colour:key+'.png'}}})
  const rows=[{role:'signed-design',frames:pixels(a)},
    {frames:pixels(b),scanFront:{signed:a,shot:b,comparison:{label:'Second'}}}]
  const sample=(k,label)=>({source:k+'.png',label,boxes:Array(4).fill([0,5,20,20]),
    values:{nose:2,cheeks:5,left:1,right:2,forehead:1}})
  const report={order:[a,b],signed:a,samples:{[a]:sample(a,'First'),[b]:sample(b,'Second')}}
  assert.equal(faceComparison(report,rows,[a,b]),report)
  assert.equal(faceComparison(report,rows.slice().reverse(),[b,a]),report)
  assert.throws(()=>faceComparison(report,rows,[b,a]))
  assert.throws(()=>faceComparison(report,rows,[a,a]))
  for(const edit of [{source:a+'.png'},{boxes:[[0,1,1,1]]},{label:'New'},{values:{}}]){
    const next=structuredClone(report)
    Object.assign(next.samples[b],edit)
    assert.throws(()=>faceComparison(next,rows,[a,b]))
  }
})
test('capture diagrams restore anatomical hands, camera membership and pose selections',()=>{
  const a='1'.repeat(64),b='2'.repeat(64),poses='3'.repeat(64)
  const state={a,b,poses,person:'orla',region:'Hand',u:'Low L',v:'Top R',free:'1',l:'tiltTen',r:'tiltTwelve'}
  const copy=parse(url(state))
  for(const [k,v] of Object.entries(state))assert.equal(copy[k],v)
  const hand=[5,12,23],other=[100,80,40],box=[0,0,100,120]
  assert.deepEqual(focus({box,poseTargets:{Hand:hand,'Other hand':other}},'Hand','body'),hand)
  assert.deepEqual(focus({box,poseTargets:{Hand:hand,'Other hand':other}},'Other hand','body'),other)
  for(const change of [{a:undefined},{person:'arun'},{set:a},{poses:'not a key'}])
    assert.throws(()=>parse(url({...state,...change})))
})
import {nativeSampleQuery,comparePrompts,rearComparison,paintBodySources,jointWindow,regionChannel,footStudy,lockStep} from '../proof/82-references/state.js'
test('a saved lock position belongs to one complete sequence and reopens exactly',()=>{
  const orbit='a'.repeat(64)
  const args={orbit,lock:'offset',shot:3,step:4,window:'hands'}
  const copy=parse(url(args))
  for(const [k,v] of Object.entries(args))assert.equal(copy[k],v)
  for(const tail of ['&shot=1','&shot=11&lock=axis','&lock=three&shot=4','&lock=toString','&lock=five&shot=1.5'])
    assert.throws(()=>parse('?orbit='+orbit+tail))
  assert.throws(()=>parse('?lock=axis&shot=4'))
  const builds=['first','second','third']
  const scores=builds.map(build=>({build,components:1,incoming:[.91],ceiling:.94}))
  const steps=builds.map((build,i)=>({build,area:i+1,stable:i,before:i}))
  const trial={name:'three',builds},proof={steps,cameras:3,closed:{closed:true}}
  const record={cases:{three:{trial,scores,proof}}}
  const get=()=>lockStep(record,'three',2)
  assert.equal(get().share,2/3)
  assert.equal(get().earlier.build,'first')
  assert.equal(get().final.build,'third')
  assert.throws(()=>lockStep(record,'three',4))
  steps[2].stable--
  assert.throws(get)
  steps[2].stable++
  scores[1].ceiling=.9
  assert.throws(get)
})
test('foot controls share a fixed baseline, four check cameras and every promised view lock',()=>{
  const control={alias:'k',token:'a',feet:[90,80,70],anchor:'a',views:[1,2,3,4],shifted:[.4,.4,.6,.6]}
  const result={alias:'z',locks:5,changed:[]}
  const options={5:{models:{original:control,fine:control,toes:{...control,token:'b'},tips:control},
    cameras:{'0.0':{test:[18]},'0.75':{test:[10]}},sole:{source:'b',results:{0:result,2:result,5:result}}}}
  const report={ground:{options,amount:.75},shortlist:{trials:{5:{fits:{head:{build:'a'}}}}}}
  assert.equal(footStudy({},5),null)
  assert.equal(footStudy(report,4),null)
  const trial=footStudy(report,5)
  assert.deepEqual(trial.scores[0],{name:'original',rates:[.9,.8,.7],adjusted:.5})
  assert.equal(trial.lens,10)
  result.changed=['Front']
  assert.throws(()=>footStudy(report,5))
  result.changed=[]
  control.views.pop()
  assert.throws(()=>footStudy(report,5))
})
import {editionIndex,edgeQuery,bodySampleQuery,patchQuery,parse,url,viewport,focus,coverageBoxes,countCoverage,conflictQuery,pairedDecision,subsets,sumRays,paintRays,openingGuide,scoreOpening} from '../proof/82-references/state.js'

test('body region shortcuts use fields that contain the requested region',()=>{
  const f={images:{normal:'a',nearNormal:'b',depth:'c',nearDepth:'d'},joints:[1]}
  assert.equal(regionChannel(f,'Feet','nearNormal'),'normal')
  assert.equal(regionChannel(f,'Hand','nearDepth'),'depth')
  assert.equal(regionChannel(f,'Face','nearNormal'),'normal')
  assert.equal(regionChannel(f,'Hips','nearNormal'),'nearNormal')
  const slope={...f,images:{slope:'whole',nearSlope:'torso'}}
  assert.equal(regionChannel(slope,'Hips','nearSlope'),'nearSlope')
  assert.equal(regionChannel(slope,'Face','nearSlope'),'slope')
  assert.equal(regionChannel({...f,window:{}},'Fit','nearNormal'),'nearNormal')
  assert.equal(regionChannel(f,'Other hand','colour'),'colour')
})

test('a joint window follows the same hand when it changes sides in the frame',()=>{
  const photo=rear=>({size:[1000,1500],box:[100,100,800,1300],joints:Array.from({length:63},(_,i)=>
    [((i>=42)!==rear?825:175),700+4*(i%21),.9])})
  const a=photo(false),b=photo(true)
  assert.deepEqual(focus(a,'Hand','body'),focus(b,'Hand','body'))
  assert.equal(focus(a,'Hand','body',true)[0],175)
  assert.equal(focus(b,'Hand','body',true)[0],825)
  assert.equal(focus(b,'Other hand','body',true)[0],175)
  b.joints.forEach(p=>p[2]=.12)
  assert.equal(jointWindow(b,'Hand'),null)
  assert.deepEqual(focus(b,'Hand','body',true),focus(b,'Hand','body'))
  const state=parse('?follow=1&region=Hand&on=a&mx=124&my=138&note=thumb')
  assert.deepEqual(parse(url(state)),state)
  assert.throws(()=>parse('?follow=other'))
})

test('body coverage retains both ten-camera masks and the exact marked ray',()=>{
  const saved=parse('?u=Low&v=Low&keepA=0&keepB=1023&on=b&mx=501&my=1234&z=2.5&note=crease')
  assert.deepEqual(parse(url(saved)),saved)
  for(const s of ['keepB=1024','keepA=3.5','keepA=-1','chooseA=1023'])assert.throws(()=>parse('?'+s))
  const packed=Uint8Array.of(0,0,0,255,0,2,1,255,1,2,1,255,1,0,2,255)
  const rgb=new Uint8Array(packed.length)
  paintBodySources(rgb,packed,513)
  assert.deepEqual([...rgb],[18,18,18,255,238,166,59,255,44,197,158,255,221,88,153,255])
  paintBodySources(rgb,packed,0)
  assert.deepEqual([...rgb.slice(-4)],[59,116,218,255])
})

test('submitted prompt comparisons keep decimal values and exact text through a bookmarked change',()=>{
  const texts=['Keep <Picture 1>.  A 1.5 m panel.\nOne photograph.', 'One photograph. A 1.5 m panel.']
  const [a,b]=comparePrompts(...texts)
  assert.deepEqual([a,b].map(row=>row.map(d=>d.text).join('')),texts)
  assert.deepEqual(a.map(s=>s.changed),[true,false,false])
  assert.ok(b.every(s=>!s.changed))
  const s=parse('?u=Original&v=Single&region=Hips&prompts=1&free=1&on=b&mx=1&my=2&l=colour&r=textureMargin')
  assert.equal(s.prompts,'1')
  assert.deepEqual(parse(url(s)),s)
  assert.throws(()=>parse('?prompts=not-a-flag'))
})

test('rear summary compares the selected pair and distinguishes area from useful colour',()=>{
  const a={job:'old',posterior:{area:.0077901},rearRead:{clear:{10:.543551},upper:.483963,fade:40}}
  const b={job:'new',posterior:{area:.0067744},rearRead:{clear:{10:.54723},upper:.471033,fade:87}}
  assert.equal(rearComparison(a,b),'B vs A · Blue area −13.0% · Candidate colour 54.36% → 54.72% · Upper window 48.40% → 47.10%')
  assert.match(rearComparison(b,a),/Blue area \+15.0% · Candidate colour 54.72% → 54.36%/)
  assert.equal(rearComparison(b,b),'Candidate colour 54.72% · Upper window 47.10% · Top fade 87 px')
  assert.equal(rearComparison({},a),'')
})

test('the evidence guide restores the chosen topic and rejects invalid links',()=>{
  const s=parse('?batch=approved&guide=1&chapter=clothing&tab=shift')
  assert.deepEqual(parse(url(s)),s)
  assert.equal(s.chapter,'clothing')
  assert.throws(()=>parse('?chapter=missing'))
  assert.throws(()=>parse('?edition=missing'))
})

test('the swim brief revision has independent snapshots and never borrows a missing field',()=>{
  const before={key:'a'},after={key:'b'},survey={key:'c'}
  const original={contour:before,'v2-contour':after,'survey-approved':survey}
  const first=editionIndex(original),revised=editionIndex(original,'briefs')
  assert.equal(first.contour,before)
  assert.equal(revised.contour,after)
  assert.equal(first['survey-approved'],survey)
  assert.equal(revised['survey-approved'],undefined)
  assert.equal(revised['v1-survey-approved'],survey)
  assert.equal(first['v2-contour'],after)
  assert.equal(revised['v1-contour'],before)
  assert.equal(editionIndex({contour:before},'briefs').contour,undefined)
  const q=parse('?study=angles&person=arun&edition=briefs&chooseA=125&chooseB=187')
  assert.deepEqual(parse(url(q)),q)
})

test('opening probes restore independent positions and reject incompatible ranges',()=>{
  const s=parse('?region=Neckline&opening=v&drop=26&dropB=31&mx=145&my=257&on=b')
  assert.deepEqual(parse(url(s)),s)
  assert.equal(parse('?opening=hip').drop,44)
  for(const q of ['drop=26','opening=v&dropB=44','opening=leg','opening=hip&drop=20','opening=v&drop=NaN'])assert.throws(()=>parse('?'+q))
})

test('a coverage gallery pins every diagnostic separately from the assessments',()=>{
  const maps=['1','3','2','7','9','6','5'].map(k=>k.repeat(64)).join('.')
  const pair=parse('?batch=approved&tab=shift&maps='+maps)
  assert.equal(pair.maps,maps)
  assert.deepEqual(parse(url(pair)),pair)
  for(const q of ['?maps='+maps,'?batch=approved&maps='+maps,'?batch=first&tab=shift&maps=a'])assert.throws(()=>parse(q))
})
test('coverage windows count half-open pixel centres and report the last third separately',()=>{
  const width=100,height=100,data=new Uint8ClampedArray(width*height*4)
  const packed=new Uint8ClampedArray(data.length)
  for(let i=0;i<width*height;i++){
    if(i<width*27)packed[4*i]=3
    else packed[4*i+1]=1
  }
  paintRays(data,packed,255)
  const window=openingGuide([0,0,width,height],'v',31)
  const d=scoreOpening({width,height,data},window)
  assert.equal(d.total,60)
  assert.equal(d.eligible,d.repeated)
  assert.equal(d.atTip,d.blue)
  assert.ok(d.atTip>0)
  assert.equal(d.usableTip,0)
  const hips=openingGuide([0,0,width,height],'hip',44)
  // The base at y=53.5 excludes the final row of pixel centres.
  for(const triangle of hips)assert.equal(scoreOpening({width,height,data},[triangle]).total,30)
  packed.fill(2)
  paintRays(data,packed,255)
  assert.equal(scoreOpening({width,height,data},window).total,0)
})

test('native observations restore the exact pair, mismatched angles and a pixel report',()=>{
  const keys={a:'a'.repeat(64),b:'b'.repeat(64)}
  const s={...parse(''),...keys,u:'Left',v:'R 45',l:'depth',r:'normal',on:'a',mx:11,my:333,note:'Two toes & gap?',cause:'Camera',X:.25,z:5}
  assert.deepEqual(parse(url(s)),s)
  for(const bad of ['?a=missing','?a='+keys.a,'?z=0','?y=NaN','?mx=1','?region=invalid'])assert.throws(()=>parse(bad))
})
test('native scale accounts for pixel ratio and the two eyes align at matched scale',()=>{
  const f={box:[10,15,35,80],face:{eyes:[14,30],pupil:10}}
  const pose=parse('?region=Face&native=1')
  assert.equal(viewport(pose,0,f,'body',900,720,2).scale,.5)
  assert.deepEqual(focus(f,'Face','body'),[14,30.5,39.5])
  delete pose.native
  const g={...f,face:{eyes:[66,90],pupil:30}}
  const a=viewport(pose,0,f,'body',900,720,2),b=viewport(pose,1,g,'face',900,720,2)
  assert.ok(Math.abs(a.scale/b.scale-3)<1e-8)
  assert.ok(Math.abs((a.top+30*a.scale)-(b.top+90*b.scale))<1e-8)
})

test('a reflected panel keeps original pixel coordinates through scale, pan and copy',()=>{
  const frame={box:[10,5,280,830],face:{eyes:[151,69],pupil:22}}
  const state=parse('?region=Face&X=-.15&Z=2&on=b&mx=100&my=42')
  const shot=viewport(parse(url(state)),1,{...frame,reflected:true},'body',640,510,2)
  const normal=viewport(state,1,frame,'body',640,510,2)
  const anchor=f=>151*f.sx+f.left
  assert.ok(Math.abs(anchor(shot)-anchor(normal))<1e-8)
  const displayX=(state.mx+.5)*shot.sx+shot.left
  assert.ok(displayX>anchor(shot))
  assert.equal(Math.floor((displayX-shot.left)/shot.sx),100)
  const cheek=reflected=>focus({...frame,reflected},'Cheek','body')[0]
  assert.equal(cheek(true)+cheek(false),302)
})
test('angle lock and different regions survive a review link',()=>{
  const s=parse('?free=1&u=Front&v=Back+of+hand&r=canonical&region=Hand')
  assert.deepEqual(parse(url(s)),s)
  assert.equal(s.v,'Back of hand')
  assert.equal(s.free,'1')
})

test('a second angle can add a sample or veto one, and zero cameras stay off on replay',()=>{
  const hist=[[1,4,.6],[3,0,.2],[0,2,.1],[0,0,.1]]
  assert.equal(sumRays(hist,0).none,1)
  assert.equal(sumRays(hist,3).supported,.8)
  assert.equal(sumRays(hist,3).repeated,.2)
  assert.equal(sumRays(hist,7).conflict,.6)
  assert.equal(sumRays(hist,7).supported,.2)
  const s=parse('?study=angles&chooseA=0&chooseB='+subsets['Six colour'])
  assert.deepEqual(parse(url(s)),s)
  assert.throws(()=>parse('?chooseB=-1'))
  assert.throws(()=>parse('?chooseA=256'))
  assert.throws(()=>parse('?chooseB=1.5'))
  const target=new Uint8ClampedArray(16)
  paintRays(target,[1,4,0,255,3,0,0,255,3,4,1,255,0,0,2,255],7)
  assert.deepEqual([...target],[229,98,141,255,76,206,176,255,105,110,124,255,14,21,24,255])
  const cost=JSON.parse(readFileSync(new URL('../proof/82-references/subsets.json',import.meta.url)))
  assert.equal(subsets['Six rear'],cost.presets.six)
  assert.equal(subsets['Six colour'],cost.best.repeated[5].mask)
})

test('a seam example pins both field pixels in the right camera with a reproducible mark',()=>{
  const example={pixel:[513,728],medianExcess:16.5}
  const row={edges:{Rear:{bands:{Waistband:{example}}}},frames:{Rear:{box:[10,90,1038,1599]}}}
  const k='d'.repeat(64)
  const s=parse(url(edgeQuery('sanaa',k,row,'Rear','Waistband')))
  assert.deepEqual([s.a,s.b,s.u,s.v,s.r,s.study],[k,k,'Rear','Rear','bend','edges'])
  for(const i of [0,1]){
    const v=viewport(s,i,row.frames.Rear,'body',610,512,1)
    assert.ok(Math.abs((s.mx+.5)+v.left-305)<1e-8)
    assert.ok(Math.abs((s.my+.5)+v.top-256)<1e-8)
  }
})

test('coverage windows use figure height and exclude the white background',()=>{
  const s=parse('?region=Hips&areas=1')
  assert.equal(parse(url(s)).areas,'1')
  const boxes=coverageBoxes([20,12,300,1000])
  assert.deepEqual(boxes.Neckline,[[151,242,39,70]])
  assert.deepEqual(boxes.Hips,[[60,442,56,105],[225,442,56,105]])
  assert.deepEqual(countCoverage(new Uint8ClampedArray([255,255,255,255,36,65,84,255,195,92,75,255,0,0,0,0])),
    {total:2,visible:1})
})
test('set, selector and evidence visibility stay pinned to a saved link',()=>{
  const key='1'.repeat(64)
  const s=parse('?set='+key+'&tab=transfer&r=transfer&evidence=1&areas=1')
  assert.deepEqual(parse(url(s)),s)
  assert.equal(s.tab,'transfer')
  assert.equal(s.set,key)
  assert.throws(()=>parse('?set=bad-path'))
})

test('a surface conflict reopens both corresponding native pixel centres',()=>{
  const pair=[{angle:'Front',pixel:[1341,1413]},{angle:'L 45',pixel:[760,1103]}]
  const survey={boxes:{Front:[20,40,1700,3125],'L 45':[430,70,1000,3250]},
    inputs:{colour:'a'.repeat(64),relaxed:'b'.repeat(64)},probes:{relaxed:{examples:{test:{pair,triangle:321}}}}}
  const s=parse(url(conflictQuery('orla',survey,'test')))
  assert.equal(s.mx,1341)
  assert.equal(s.v,'L 45')
  assert.equal(s.on,'a')
  for(const [i,p] of pair.entries()){
    const v=viewport(s,i,{box:survey.boxes[p.angle]},'body',620,450,2)
    assert.equal(v.scale,.5)
    assert.ok(Math.abs((p.pixel[0]+.5)*v.scale+v.left-310)<1e-8)
    assert.ok(Math.abs((p.pixel[1]+.5)*v.scale+v.top-225)<1e-8)
  }
})

test('batch links retain all seven wrappers in order without losing the last hash',()=>{
  const keys=Array.from('abcdef1',c=>c.repeat(64)).join('.')
  const s=parse(url({batch:keys,tab:'slopes'}))
  assert.equal(s.batch,keys)
  assert.equal(s.tab,'slopes')
  assert.throws(()=>parse('?batch='+keys+'.'+'a'.repeat(64)))
  assert.throws(()=>parse('?batch=current&set='+'a'.repeat(64)))
  assert.throws(()=>parse('?batch=../data'))
})

test('named review groups expand into immutable keys before sharing',()=>{
  const s=parse('?batch=development&guide=1')
  assert.equal(s.batch.split('.').length,5)
  assert.ok(!url(s).includes('development'))
  assert.deepEqual(parse(url(s)),s)
  assert.throws(()=>parse('?batch=constructor'))
})

test('both original test records have their own link and a round trip to the approval',()=>{
  const first=JSON.parse(readFileSync(new URL('../proof/82-references/first.json',import.meta.url)))
  const keys=parse('?batch=first').batch.split('.')
  assert.deepEqual(keys,Object.values(first.subjects).map(row=>row.set))
  const cast=parse('?batch=approved').batch.split('.')
  assert.equal(new Set(cast).size,7)
  assert.equal(cast.slice(0,5).join('.'),parse('?batch=development').batch)
  assert.equal(pairedDecision(cast[0]),undefined)
  assert.deepEqual(keys.map(pairedDecision),cast.slice(5))
  assert.deepEqual(cast.slice(5).map(pairedDecision),keys)
  assert.ok(keys.every(k=>!cast.includes(k)))
})

test('body samples return to the two cameras at the actual native pixel centres',()=>{
  const pair=[{angle:'Rear',pixel:[1313,854]},{angle:'R 135',pixel:[573,806]}]
  const data={source:'a'.repeat(64),mesh:'b'.repeat(64)+'.glb',windows:{Shin:{pair}},
    boxes:{Rear:[10,40,1643,3200],'R 135':[55,72,1033,3122]}}
  const s=parse(url(bodySampleQuery('arun',data,'Shin')))
  assert.deepEqual([s.mx,s.my,s.u,s.v,s.a,s.b],[1313,854,'Rear','R 135',data.source,data.source])
  for(const [i,p] of pair.entries()){
    const v=viewport(s,i,{box:data.boxes[p.angle]},'body',640,480,1)
    assert.ok(Math.abs((p.pixel[0]+.5)+v.left-320)<1e-8)
    assert.ok(Math.abs((p.pixel[1]+.5)+v.top-240)<1e-8)
  }
})

test('photographic samples trace their original pixels independent of atlas coordinates',()=>{
  const sample={views:['Front','L 45'],pixels:[[3018,1015],[2691,1017]],fit:'a'.repeat(64),display:'1'.repeat(64),
    files:['2'.repeat(64),'3'.repeat(64)],jobs:['frontal','rotated']}
  const report={name:'orla',frames:Object.fromEntries(sample.views.map((v,i)=>[v,{
    box:[300+137*i,215,4900,7711],job:sample.jobs[i],source:sample.files[i],size:[5632,8448]
  }]))}
  const s=parse(url(nativeSampleQuery('orla',sample,'Cheek',report)))
  assert.deepEqual([s.a,s.b,s.u,s.v,s.on,s.mx,s.my],[sample.display,sample.display,...sample.views,'a',3018,1015])
  for(const [i,name] of sample.views.entries()){
    const v=viewport(s,i,report.frames[name],'body',610,410,2)
    const [x,y]=sample.pixels[i]
    assert.ok(Math.abs((x+.5)*v.scale+v.left-305)<1e-8)
    assert.ok(Math.abs((y+.5)*v.scale+v.top-205)<1e-8)
  }
  assert.throws(()=>nativeSampleQuery('orla',{...sample,files:sample.files.slice().reverse()},'Cheek',report))
  assert.throws(()=>nativeSampleQuery('orla',{...sample,pixels:[[0,0],[5632,0]]},'Cheek',report))
})

test('cheek trace returns both native source coordinates after affine registration',()=>{
  const front={angle:'Front',box:[0,0,500,700],transform:[[1,0,8],[0,1,6]]}
  const other={angle:'L 45',box:[70,5,500,610],transform:[[1.2,.1,17],[0,1,8]]}
  const p={head:'2'.repeat(64),trim:36,scores:{'L 45':{pair:[front,other],oblique:{offset:[7,3]},landmarkResidualPx:6}}}
  const s=parse(url(patchQuery('orla',p,'L 45',[38,41])))
  assert.deepEqual([s.mx,s.my,s.u,s.v],[82,83,'Front','L 45'])
  const grid=viewport(s,1,other,'face',500,400,1)
  assert.ok(Math.abs((122.5+grid.left)-250)<1e-7)
  assert.ok(Math.abs((88.5+grid.top)-200)<1e-7)
})

test('wardrobe view pins a lineup and preserves comparison mode',()=>{
  const key='c'.repeat(64)
  for(const tab of ['','&tab=fit','&tab=faces','&tab=changes','&tab=neck']){
    const state=parse('?looks='+key+tab)
    assert.equal(state.looks,key)
    assert.deepEqual(parse(url(state)),state)
  }
  assert.throws(()=>parse('?looks=missing'))
  assert.throws(()=>parse('?looks='+key+'&batch=development'))
  assert.throws(()=>parse('?looks='+key+'&tab=turn'))
})

test('share a finalist, a regional check and the original camera independently',()=>{
  const orbit='e'.repeat(64)
  for(const window of ['body','hands','face','feet'])for(const fitCount of [4,5,6,10]){
    const selection=parse('?orbit='+orbit+'&step=1&window='+window+'&fitCount='+fitCount)
    assert.equal(selection.fitCount,fitCount)
    assert.equal(selection.window,window)
    assert.equal(selection.step,1)
    assert.deepEqual(parse(url(selection)),selection)
  }
  for(const bad of ['?fitCount=5','?window=feet','?orbit='+orbit+'&window=hair','?orbit='+orbit+'&fitCount=7'])
    assert.throws(()=>parse(bad))
})

test('pinned Orla results retain the active step separately from reference and sculpt comparisons',()=>{
  const orbit='d'.repeat(64)
  for(const step of [1,6,10]){
    const query=parse('?orbit='+orbit+'&step='+step)
    assert.equal(query.step,step)
    assert.deepEqual(parse(url(query)),query)
  }
  for(const tail of ['&step=0','&step=1.5','&step=11','&batch=current','&u=Front','&study=selected','&a='+orbit+'&b='+orbit])
    assert.throws(()=>parse('?orbit='+orbit+tail))
  assert.throws(()=>parse('?orbit=unknown'))
  assert.throws(()=>parse('?step=2'))
})
