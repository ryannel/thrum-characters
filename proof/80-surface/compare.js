import {selectedStage,stepLabel,stepStatus,roster,subjects,caption,nav,destination,updateLinks,areaLabel,readFocus,writeFocus,commonStages,priorLock} from '/people.js'

const $=id=>document.getElementById(id)
const json=async path=>(await fetch(path,{cache:'no-store'})).json()
const params=new URLSearchParams(location.search)
const all=await roster()
const clean=subjects(all)
const joined=params.has('joined')&&clean.some(p=>p.surface)
const people=joined?clean.filter(p=>p.surface):clean
const pinned=!joined&&people.every(p=>p.control)&&params.has('baseline')
nav(all,null)
document.title='Thrum · Compare merges'
const rows=await Promise.all(people.map(async person=>{
  const root=(pinned?'/control/':joined?'/work/':'/people/')+person.id+'/'
  const [info,views]=await Promise.all([json(root+(person.updated?'summary.json':'steps.json')),json(root+'views.json')])
  if(info.sheet!==person.sheet||Object.values(views).some(v=>v.sheet!==info.sheet))throw Error('Different source')
  return {...person,root,info,views,title:caption(all,person)}
}))
const first=rows[0]
const steps=commonStages(rows)
const primary=['front','left45','above','right45']
if(!steps.length){
  $('state').textContent='No shared step yet'
  $('summary').textContent='The new surface builds are at different stages. Select a character to inspect a completed step.'
  setTimeout(()=>{if(!document.hidden)location.reload()},15000)
}else{
const latest=steps.at(-1)
if(rows.length>2)$('cards').classList.add('cast')
const keys=Object.keys(first.views)
const normal=params.has('normals')
const crop=readFocus(params)
const state={
  key:keys.includes(params.get('view'))?params.get('view'):joined?'front':latest.used.at(-1),
  step:steps.find(s=>s.stage===Number(params.get('stage')))?.stage??steps.at(-1).stage,
  mode:params.get('display')??(normal?'normal':'clay'),
  layer:params.get('reference')??(normal?'normal':'photo'),
  highlight:params.has('additions'),mesh:joined||params.get('surface')==='mesh',outline:params.has('outline'),
  anchors:params.has('anchors'),zoom:crop.scale>1,cx:crop.cx,cy:crop.cy
}
const selected=()=>selectedStage(steps,state.step)
const pressed=(button,on)=>button.setAttribute('aria-pressed',String(on))
function url(){
  const p=new URLSearchParams({view:state.key,reference:state.layer,display:state.mode})
  if(joined)p.set('joined','')
  if(pinned)p.set('baseline','')
  if(state.step!==steps.at(-1).stage)p.set('stage',String(state.step))
  if(state.mesh)p.set('surface','mesh')
  if(state.highlight&&state.step>1)p.set('additions','')
  if(state.outline)p.set('outline','')
  if(state.anchors)p.set('anchors','')
  writeFocus(p,state.cx,state.cy,state.zoom?2.4:1)
  return p
}
const album=$('album')
function open(row,role=row.info.plates.raw?'raw':'sheet'){
  const image=album.querySelector('img')
  const item=row.info.plates[role]
  image.style.visibility='hidden'
  image.onload=()=>{image.style.visibility=''}
  image.src=row.root+item.src
  album.querySelector('a').href=image.src
  album.querySelector('strong').textContent=row.title+' · Original sheet'
  album.querySelector('small').textContent=item.width+' × '+item.height+' · SHA-256 '+item.hash.slice(0,12)
  for(const b of album.querySelectorAll('[data-plate]')){
    b.hidden=!row.info.plates[b.dataset.plate]
    if(b.dataset.plate==='sheet')b.textContent=row.info.plates.raw?'Skin input':'Photo'
    pressed(b,b.dataset.plate===role)
    b.onclick=()=>open(row,b.dataset.plate)
  }
  if(!album.open)album.showModal()
}
$('close').onclick=()=>album.close()
album.onclose=()=>album.querySelector('img').removeAttribute('src')
function stats(row){
  const area=row.stats
  area.replaceChildren()
  row.added.hidden=true
  const report=row.report
  const waiting=!report||report.key!==state.key||report.step!==state.step
  if(waiting){area.textContent='Loading step '+state.step+'…';return}
  const fields=report.metrics
  if(!fields){area.textContent=steps.some(s=>s.used.includes(state.key))?'Measurements pending':'Reference only · This angle has not been merged.';return}
  const add=(name,value,title,warning=false)=>{
    if(!value)return
    const node=document.createElement('span'),number=document.createElement('strong')
    node.title=title;node.classList.toggle('issue',warning)
    number.textContent=value
    node.append(name+' ',number);area.append(node)
  }
  add('Missing',fields.missed.toLocaleString(),'Reference pixels with no surface')
  add('Outside',fields.spill.toLocaleString(),'Visible pixels beyond the reference')
  if(joined&&fields.agreement)add('Within '+fields.agreement.tolerance.toFixed(2)+' mm',(fields.agreement.within*100).toFixed(1)+'%','All valid reference depths, counting holes as failures.')
  if(fields.base>0)add('Inferred base',(100*fields.base/fields.domain).toFixed(2)+'%','Reference pixels covered by the removable base. They still count in the error comparison.')
  if(fields.depth!==undefined)add('Depth P95',fields.depth.toFixed(1)+' mm','95th percentile of absolute depth error on covered samples')
  const n=state.mesh?fields.surface:fields.normal
  if(n!==undefined)add(state.mesh?'Mesh':'Normals',n.toFixed(1)+'°','95th percentile of angular error')
  if(fields.openArea!=null)add('Open area',areaLabel(fields.openArea),'Uncovered area between triangles in the interior. '+fields.gaps.toLocaleString()+' pixels also missed a sample on the 4×4 grid.',fields.openArea>0)
  else if(joined&&fields.gaps!==undefined)add('Interior misses',fields.gaps.toLocaleString(),'Reference pixels one pixel inside the outline that missed any of 16 rays. This includes shape differences.'+(fields.partial==null?'':' '+fields.partial.toLocaleString()+' partial and '+fields.fullMiss.toLocaleString()+' complete misses.'),fields.gaps>0)
  else if(fields.gaps!==undefined)add('Open seams',fields.gaps.toLocaleString(),'Interior pixels missing at least one of 16 samples',fields.gaps>0)
  if(state.highlight&&state.step>1){
    const d=report.delta
    row.added.hidden=false
    if(joined){
      row.added.textContent=d?.image?'Green filled '+d.newlyCovered.toLocaleString()+' · Pink lost '+d.lost.toLocaleString()+' · Gold nearer · Blue farther':'No adjacent step yet'
      return
    }
    row.added.textContent=d?(100*d.added/Math.max(d.covered,1)).toFixed(1)+'% of this view is new · '+d.newlyCovered.toLocaleString()+' pixels filled · '+d.lost.toLocaleString()+' lost':
        priorLock(selected(),state.key)?priorLock(selected(),state.key):
        state.key==='front'&&report.fixed?report.fixed.toLocaleString()+' front samples held in place':'Gold shows the surface added at this step'
  }
}
function send(r){
  r.frame.contentWindow.postMessage({type:'pair',...state,sheet:r.sheet},location.origin)
}
function describe(){
  const ready=rows.every(r=>r.report?.key===state.key&&r.report?.step===state.step)
  const span=$('state')
  span.classList.toggle('ready',ready)
  const methods=new Set(rows.map(r=>joined?r.report?.solverKey:r.report?.solver))
  const method=pinned?'Original fit · ':state.step<2?'':methods.size===1&&!methods.has(undefined)?'Same solver · ':methods.size>1?'Different fits · ':joined?'In review · ':''
  span.textContent=!ready?'Loading step '+state.step+'…':rows.some(r=>r.report.active)?'Work in progress':method+stepStatus(selected())+' · '+first.views[state.key].title
  const used=selected()?.used??[]
  const text=selected()?.refined?'Refined compares the final shape correction against the same ten inputs. ':joined?('Each step refits one surface. '+(people.length<clean.length?'Waiting for '+clean.filter(p=>!p.surface).map(p=>p.title).join(', ')+'.':'')):selected()?.rigged?'Geometry from the exported MakeHuman heads.':!used.includes(state.key)?'This camera shows the surfaces before its reference was merged.':
    state.step===1?'Each front stamp uses the first cell of its own sheet.':
    state.step>=3?first.views[used.at(-1)].title+' adds new surface. Earlier projections stay locked.':
    'The front fixes width. The second view refines shared depth and adds hidden surfaces.'
  $('summary').textContent=text+' Depth and normal errors show the 95th percentile. Open area measures gaps between triangles inside the outline. Open seams count pixels with a missed sample on a 4×4 grid.'
}
function update(patch){
  if(patch.key||patch.zoom===false){state.cx=state.cy=.5;state.zoom=false}
  Object.assign(state,patch)
  const changes=!joined||rows.every(row=>row.info.steps.find(s=>!s.previous&&s.stage===state.step)?.changes?.[state.key]?.image)
  if(state.step===1||!changes)state.highlight=false
  history.replaceState(null,'','?'+url())
  updateLinks()
  for(const field of ['step','key','mode','layer']){
    for(const button of document.querySelectorAll('[data-'+field+']'))pressed(button,String(state[field])===button.dataset[field])
  }
  for(const key of ['mesh','highlight','outline','zoom'])pressed($(key),state[key])
  $('highlight').disabled=state.step===1||!changes
  $('highlight').textContent=joined?'What changed':'Show additions'
  $('mesh').hidden=joined
  $('other').value=primary.includes(state.key)?'':state.key
  for(const row of rows){
    row.link.href=destination(row.id,location.search,row.control,joined)+'&inspect='+(joined?'surface':state.key==='front'?'surfaceEdge':'gaps')+'&marks'
    const inspected=joined||selected()?.used.includes(state.key)
    if(!inspected)row.link.href=destination(row.id,location.search,row.control,joined)
    row.link.textContent=inspected?'Inspect differences ↗':'Inspect view ↗'
    send(row);stats(row)
  }
  describe()
}
const control=$('control')
control.hidden=joined||!people.every(p=>p.control)
pressed(control,pinned)
control.textContent=pinned?'Return to latest':'Original fit'
control.onclick=()=>{
  const q=url()
  if(pinned)q.delete('baseline')
  else q.set('baseline','')
  location.search=q.toString()
}
for(const step of steps){
  const btn=document.createElement('button')
  btn.dataset.step=step.stage
  btn.textContent=stepLabel(step,first.views,steps.length)
  btn.title=step.title
  $('sequence').append(btn)
}
for(const field of ['step','key','mode','layer']){
  for(const btn of document.querySelectorAll('[data-'+field+']'))btn.onclick=()=>update({[field]:field==='step'?Number(btn.dataset[field]):btn.dataset[field]})
}
for(const key of ['mesh','highlight','outline','zoom'])$(key).onclick=()=>update({[key]:!state[key]})
for(const key of keys.filter(k=>!primary.includes(k)))$('other').add(new Option(first.views[key].title,key))
$('other').onchange=e=>update({key:e.target.value||'left45'})
window.addEventListener('message',e=>{
  if(e.origin!==location.origin||!['review','focus'].includes(e.data?.type))return
  const row=rows.find(r=>e.source===r.frame?.contentWindow&&e.data.sheet===r.sheet)
  if(!row)return
  if(e.data.type==='focus')return update(state.zoom?{zoom:false}:{zoom:true,cx:e.data.x,cy:e.data.y})
  const initial=!row.report
  row.report=e.data
  row.head.title=row.title+' · '+e.data.model+' · '+e.data.status
  if(initial)send(row)
  stats(row);describe()
})
for(const row of rows){
  const card=document.createElement('article')
  card.innerHTML='<header><h2></h2><button>Original sheet</button><a></a></header><iframe></iframe><div class="stats"></div><p class="added" hidden></p>'
  row.head=card.querySelector('h2')
  row.head.textContent=rows.length>2?row.info.person:row.title
  row.frame=card.querySelector('iframe')
  row.frame.title=row.title+' reference and sculpt'
  row.frame.src=row.root+'?'+url()+'&pair'
  row.link=card.querySelector('a')
  row.stats=card.querySelector('.stats')
  row.added=card.querySelector('.added')
  card.querySelector('button').onclick=()=>open(row)
  $('cards').append(card)
}
update({})

// The independently built rows can finish minutes apart. Change the
// default comparison only when the same step exists for all, and preserve
// any explicit choice of earlier stage, surface or camera.
async function refreshSeries(){
  try{
    if(pinned||album.open||document.hidden)return
    const list=await roster()
    const pair=subjects(list).filter(p=>!joined||p.surface)
    const changed=pair.length!==rows.length||pair.some((p,i)=>rows[i]?.sheet!==p.sheet)
    const count=Math.min(...pair.map(p=>p.stage||steps.length))
    if(joined&&!changed&&pair.some((p,i)=>p.workUpdated!==rows[i].workUpdated)){
      const fresh=await Promise.all(rows.map(async r=>({info:await json(r.root+'summary.json')})))
      const available=commonStages(fresh)
      if(available.map(s=>s.stage).join()!==steps.map(s=>s.stage).join()){
        location.reload()
        return
      }
      rows.forEach((r,i)=>{r.workUpdated=pair[i].workUpdated})
    }
    if(changed||(!joined&&count>steps.length)){
      location.reload()
      return
    }
    if(JSON.stringify(list)!==JSON.stringify(all))nav(list,null)
  }finally{setTimeout(refreshSeries,8000)}
}
setTimeout(refreshSeries,8000)
}
