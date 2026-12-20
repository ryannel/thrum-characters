import test from 'node:test'
import assert from 'node:assert/strict'
import {readFocus,writeFocus,awaitingStage,destination,subjects,comparison,commonStages,priorLock} from '../proof/80-surface/people.js'

test('a zoomed inspection survives a live update and a switch to an individual view',()=>{
  const params=new URLSearchParams('view=left45&stage=2&surface=mesh')
  writeFocus(params,.742,.453,2.4)
  const link=new URL(destination('demo~clean',params),'http://localhost/')
  assert.equal(link.searchParams.get('stage'),'2')
  assert.equal(link.searchParams.get('surface'),'mesh')
  assert.deepEqual(readFocus(link.searchParams),{cx:.742,cy:.453,scale:2.4})
  writeFocus(params,.3,.2,3.8)
  assert.equal(readFocus(params).scale,3.8)
  writeFocus(params,.3,.2,1)
  assert.equal(params.toString(),'view=left45&stage=2&surface=mesh')
})

test('incomplete or off-image coordinates show the entire image',()=>{
  for(const q of ['focusY=0','focusX=&focusY=0','focusX=1.1&focusY=.7','focusX=NaN&focusY=1']){
    assert.deepEqual(readFocus(new URLSearchParams(q)),{cx:.5,cy:.5,scale:1})
  }
})

test('a pair awaiting its third export does not displace a complete three-view review',()=>{
  const first={stage:1},second={stage:2},third={stage:3}
  assert.equal(awaitingStage(third,[first,second,{...third,previous:true}]),true)
  assert.equal(awaitingStage(third,[first,second,third]),false)
  assert.equal(awaitingStage(second,[first,second]),false)
  assert.equal(awaitingStage(undefined,[first]),false)
})

test('a default pair never compares a hairless capture with an older one',()=>{
  const rows=['one','two'].flatMap(group=>[
    {id:group,group,variant:'hybrid',ready:true},
    {id:group+'~clean',group,variant:'clean',ready:group==='one'}
  ])
  assert.deepEqual(subjects(rows).map(s=>s.id),['one','two'])
  rows.at(-1).ready=true
  assert.deepEqual(subjects(rows).map(s=>s.id),['one~clean','two~clean'])
  assert.deepEqual(comparison(rows,'one~clean').map(s=>s.id),['one','one~clean'])
})

test('a third front-only portrait does not make the other two fall back to mixed captures',()=>{
  const rows=['one','two'].flatMap(group=>[
    {id:group,group,variant:'hybrid',ready:true},
    {id:group+'~clean',group,variant:'clean',ready:true}
  ])
  rows.push({id:'three~clean',group:'three',variant:'clean',ready:false})
  assert.deepEqual(subjects(rows).map(s=>s.id),['one~clean','two~clean'])
  rows.at(-1).ready=true
  assert.deepEqual(subjects(rows).map(s=>s.id),['one~clean','two~clean','three~clean'])
})

test('right ¾ is a common fourth step only after all three share its complete history',()=>{
  const keys=['front','left45','above','right45']
  const series=keys.map((_,i)=>({stage:i+1,used:keys.slice(0,i+1)}))
  const rows=[4,4,3].map(n=>({info:{steps:series.slice(0,n)}}))
  assert.equal(commonStages(rows).length,3)
  rows[2].info.steps.push({...series[3],previous:true},{stage:4,used:[...keys.slice(0,3),'left']})
  assert.equal(commonStages(rows).length,3)
  rows[2].info.steps.pop()
  rows[2].info.steps.push(series[3])
  assert.deepEqual(commonStages(rows),series)
  for(const key of keys.slice(0,3))assert.match(priorLock(series[3],key),/step 3/)
  assert.equal(priorLock(series[3],'right45'),'')
  assert.equal(priorLock(series[2],'right45'),'')
  assert.equal(priorLock(series[1],'front'),'')
  assert.equal(awaitingStage(series[3],series.slice(0,3)),true)
})


test('step labels describe the incoming camera on longer chains',async()=>{
  const {stepLabel}=await import('../proof/80-surface/people.js')
  const s={stage:6,title:'6 images · Add right profile',used:['front','left45','above','right45','left','right']}
  assert.equal(stepLabel(s,{right:{title:'Right'}},10),'6 Right')
  assert.equal(stepLabel({...s,stage:3,title:'Three views'}, {},3),'Three views')
})

test('old fit links require a saved control for that person',()=>{
  const p=new URLSearchParams('baseline=&view=right45&stage=3&normals=')
  const fresh=new URL(destination('demo~clean',p,false),'http://localhost/')
  const saved=new URL(destination('demo~clean',p,true),'http://localhost/')
  assert.equal(fresh.pathname,'/people/demo~clean/')
  assert.equal(saved.pathname,'/control/demo~clean/')
  assert.equal(saved.searchParams.get('stage'),'3')
  assert.equal(fresh.searchParams.has('baseline'),false)
})



test('a joined portrait with no raw pair still has a direct route and a stage',async()=>{
  const {currentSculpt,selectedStage,stepStatus}=await import('../proof/80-surface/people.js')
  const rows=[{id:'early',group:'one',variant:'hybrid',default:true},
    {id:'one~clean',group:'one',variant:'clean',ready:true},
    {id:'two~clean',group:'two',variant:'clean',ready:false,surface:true}]
  assert.equal(currentSculpt(rows).id,'two~clean')
  assert.deepEqual(subjects(rows).map(s=>s.id),['one~clean','two~clean'])
  const sparse=[{stage:1,joined:true},{stage:10,previous:true},{stage:10,joined:true}]
  assert.equal(stepStatus(selectedStage(sparse,10)),'Joined surface · In review')
  assert.equal(selectedStage(sparse,2),undefined)
  rows[2].surface=false
  assert.equal(currentSculpt(rows),null)
})


test('refinement is a separate comparison with the same ten inputs',async()=>{
  const {stepLabel,stepStatus}=await import('../proof/80-surface/people.js')
  const before={joined:true,stage:10,used:Array.from({length:10},(_,i)=>'sensor'+i)}
  const after={...before,stage:11,refined:true,title:'Refined'}
  const ready={info:{steps:[before,after]}}
  assert.deepEqual(commonStages([ready,{info:{steps:[before]}}]),[before])
  assert.deepEqual(commonStages([ready,ready]),[before,after])
  assert.equal(stepLabel(after,{},11),'Refined')
  assert.match(stepStatus(after),/In review/)
})


test('a first stamp can follow its upcoming sculpt without inheriting an unrelated stage',async()=>{
  const {nextSurface}=await import('../proof/80-surface/people.js')
  const id='another~clean'
  const first=new URL(destination(id,'?view=left&surface=mesh&stage=11&inspect=gaps',false,false,true),'http://localhost/')
  assert.equal(first.pathname,'/people/'+id+'/')
  assert.equal(first.searchParams.has('stage'),false)
  assert.equal(nextSurface({id,surface:false},first.search),null)
  assert.equal(nextSurface({id,surface:true},first.search),'/work/'+id+'/?view=left&surface=mesh')
  assert.equal(nextSurface({id,surface:true},'?view=rear&stage=1'),null)
  assert.equal(destination(null,first.search,false,true),'/compare/?view=left&surface=mesh&joined=')
})


test('first fit and latest keep the camera and focus but discard stale diagnostics',async()=>{
  const {fitLink,stepStatus}=await import('../proof/80-surface/people.js')
  const s='view=below&zoom=3&focusX=.72&focusY=.6&stage=10&inspect=&area=4&surface=mesh&normals='
  const pin=new URL(fitLink('demo~clean',false,s),'http://localhost/')
  assert.equal(pin.pathname,'/first/demo~clean/')
  assert.equal(pin.search,'?view=below&zoom=3&focusX=.72&focusY=.6&stage=10&surface=mesh&normals=')
  const current=new URL(fitLink('demo~clean',true,pin.search),'http://localhost/')
  assert.equal(current.pathname,'/work/demo~clean/')
  assert.equal(current.search,pin.search)
  assert.equal(fitLink('demo~clean',false,'view=rear&stage=3'),'/first/demo~clean/?view=rear')
  assert.equal(stepStatus({joined:true,refined:true,firstFit:true}),'First fit · Archived')
})


test('a matched trial keeps the same viewpoint and zoom, without old stage or marks for the old export',async()=>{
  const {trialLink,stepStatus}=await import('../proof/80-surface/people.js')
  const src='?stage=11&view=left135&inspect=&area=2&previous=&normals=&surface=mesh&cx=.4&cy=.6&scale=3'
  assert.equal(trialLink('demo~clean',src),'/trial/demo~clean/?view=left135&normals=&surface=mesh&cx=.4&cy=.6&scale=3')
  assert.equal(stepStatus({trial:'internal-code',trialTitle:'Outline fit'}),'Trial · Outline fit')
  assert.equal(stepStatus({trial:'internal-code'}),'Trial · In review')
})


test('a comparison after promotion starts on the old sculpt at matching zoom',async()=>{
  const {trialLink}=await import('../proof/80-surface/people.js')
  const src='?view=left&normals=&surface=mesh&focusX=.785881&focusY=.523245&inspect=&area=4&stage=11'
  const earlier=new URL(trialLink('lev~clean',src,true),'http://viewer.invalid')
  assert.equal(earlier.pathname,'/trial/lev~clean/')
  assert.equal(trialLink('lev~clean',earlier.search,false,true),'/candidate/lev~clean/?view=left&normals=&surface=mesh&focusX=.785881&focusY=.523245')
  assert.equal(earlier.search,'?view=left&normals=&surface=mesh&focusX=.785881&focusY=.523245&previous=')
  assert.equal(trialLink('lev~clean',earlier.search),'/trial/lev~clean/?view=left&normals=&surface=mesh&focusX=.785881&focusY=.523245')
})

