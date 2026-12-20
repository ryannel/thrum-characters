import * as T from 'three'
import {Studio} from '/web/studio.js'
import {duration,peak} from '/web/performance.js'

const $=id=>document.getElementById(id)
const query=new URLSearchParams(location.search)
const read=async path=>{
  const r=await fetch(path,{cache:'no-store'})
  if(!r.ok)throw Error('Viewer temporarily unavailable')
  return r.json()
}
const busy=message=>{
  $('status').hidden=!message
  $('status').textContent=message
}
const fail=e=>{busy(e.message||'Unable to open this build.');console.error(e)}
const choice=(where,labels,run)=>{
  for(const [key,text] of Object.entries(labels)){
    const b=document.createElement('button')
    b.textContent=text
    b.dataset.key=key
    b.onclick=()=>run(key)
    $(where).append(b)
  }
}
function select(where,key){
  for(const b of $(where).children)b.setAttribute('aria-pressed',String(b.dataset.key===key))
}
const looks={Beauty:'Skin',Albedo:'Colour',Normals:'Normals',Clay:'Clay'}
const layers={photo:'Photo',depth:'Depth',normal:'Normals'}
const valid=(val,options,fallback)=>Object.hasOwn(options,val)?val:fallback
const clean=id=>id.split('~')[0]
let id='',rows={},actor,studio,ready=false,loading=0
let view=query.get('view')||'front',layer=valid(query.get('reference'),layers,'photo')
let look=valid(query.get('display'),looks,'Beauty'),zoom=false,solo=query.has('solo')
let motion=valid(query.get('motion'),duration,'Rest'),position=0,playing=false,previous=0
function url(){
  const p=new URLSearchParams({person:clean(id),view})
  if(look!=='Beauty')p.set('display',look)
  if(layer!=='photo')p.set('reference',layer)
  if(solo)p.set('solo','')
  if(motion!=='Rest')p.set('motion',motion)
  history.replaceState(null,'','?'+p)
  $('steps').href='/work/'+id+'/?view='+view+'&display=clay'
  $('steps').textContent='Review sculpt'
}
function draw(){
  if(ready)studio.render()
}
function place(){
  if(!ready)return
  const w=$('viewport').clientWidth,h=$('viewport').clientHeight
  if(!w||!h)return
  studio.resize(0,0,w,h)
  const frame=actor.views[view], {R,scale,offset}=frame
  const turn=new T.Matrix4().set(...R[0],0,...R[1],0,...R[2],0,0,0,0,1).transpose()
  // The actual GLB is in metres relative to the recovered eye frame.
  // Place its orthographic sensor on the original pixel centres.
  const shift=new T.Vector3((frame.w-1)/2-offset[0],offset[1]-(frame.h-1)/2,0)
    .multiplyScalar(.001/scale).applyMatrix4(turn)
  const center=studio.active.eyes.clone().add(shift)
  const height=Math.max(frame.h,frame.w*h/w)*.001/scale/(zoom?1.8:1)
  const dist=height/(2*Math.tan(studio.camera.fov*Math.PI/360))
  studio.fly(center,new T.Vector3(0,0,dist).applyMatrix4(turn),false)
  const a=height*w/(2*h),b=height/2
  const lens=studio.aligned=new T.OrthographicCamera(-a,a,b,-b,.01,45)
  lens.position.copy(studio.camera.position)
  lens.quaternion.setFromRotationMatrix(turn)
  lens.updateMatrixWorld()
  $('align').hidden=true
  $('photo').style.transform=zoom?'scale(1.8)':''
  $('closer').textContent=zoom?'Fit':'Zoom'
  draw()
}
function measure(){
  select('looks',look)
  if(ready){
    studio.light($('light').value,0)
    studio.debug(look)
    draw()
    url()
  }
}
function reference(){
  select('layers',layer)
  select('views',view)
  const row=actor.views[view]
  $('photo').alt=actor.title+' · '+row.title+' · '+layers[layer]
  $('photo').src='/people/'+id+'/'+(layer==='photo'?row.photo:view+'-'+layer+'.png')
  url()
}
function setView(key){
  view=key
  reference()
  place()
}
function layout(){
  $('pair').classList.toggle('solo',solo)
  $('evidence').hidden=solo
  $('solo').textContent=solo?'Show reference':'Hide reference'
  place()
}
function pose(){
  if(!ready)return
  const rest=motion==='Rest'
  studio.drive(rest?'Idle':motion,position,1,0,rest?0:1)
  $('time').value=Math.round(position*1000)
  $('seconds').value=(position*(duration[motion]||0)).toFixed(2)+' s'
  draw()
}
function pause(){
  playing=false
  $('play').textContent='▶ Play'
  previous=0
}
function choose(next,at=peak[next]??0){
  pause()
  motion=next
  position=at
  $('motion').value=next
  pose()
  url()
}
function tick(t){
  if(!playing||!ready)return
  if(previous)position=(position+(t-previous)/1000/duration[motion])%1
  previous=t
  pose()
  requestAnimationFrame(tick)
}
function playback(){
  if(!ready)return
  if(playing)return pause()
  if(motion==='Rest')choose('Reel',0)
  playing=true
  $('play').textContent='Ⅱ Pause'
  requestAnimationFrame(tick)
}
function roster(){
  $('cast').replaceChildren()
  for(const [k,v] of Object.entries(rows)){
    const a=document.createElement('a')
    a.href='?person='+clean(k)+'&view='+view
    a.textContent=v.title
    if(k===id)a.setAttribute('aria-current','page')
    a.onclick=e=>{
      if(e.metaKey||e.ctrlKey||e.shiftKey)return
      e.preventDefault()
      if(k!==id)load(k).catch(fail)
    }
    $('cast').append(a)
  }
}
function details(){
  $('build').textContent=actor.title+' · MakeHuman · '+(actor.reviewed?'Reviewed preview':'Experimental preview')+' · '+Object.keys(actor.clips).length+' animation clips'
  $('source').textContent='Ten cameras from one hairless turnaround. Match the rest pose to compare geometry. Dragging turns the model in free view.'
  $('coverage').replaceChildren()
  for(const [k,row] of Object.entries(actor.coverage)){
    const title=document.createElement('dt'),data=document.createElement('dd')
    title.textContent=k
    data.textContent=(100*row.direct).toFixed(1)+'% sampled · '+row.size+' × '+row.size
    $('coverage').append(title,data)
  }
  $('hash').textContent='Reference '+actor.sheet.slice(0,12)+' · GLB '+actor.glb.slice(0,12)
  $('file').href='/characters/'+id+'/lod0.glb'
  $('file').download=clean(id)+'-head.glb'
  $('details').showModal()
}
async function load(key){
  const request=++loading
  ready=false
  pause()
  $('play').disabled=true
  $('viewport').querySelector('canvas').style.visibility='hidden'
  id=key
  actor=rows[id]
  if(!actor)throw Error('No animated head has been attached yet.')
  busy('Loading '+actor.title+'…')
  view=valid(view,actor.views,'front')
  $('who').textContent=actor.title+' · Paused rig test'
  document.title=actor.title+' · Thrum motion'
  roster()
  $('views').replaceChildren()
  choice('views',Object.fromEntries(Object.entries(actor.views).map(([k,v])=>[k,v.title])),setView)
  for(const b of $('views').children){
    const im=new Image()
    im.src='/people/'+id+'/'+b.dataset.key+'-photo.jpg'
    im.alt=''
    b.prepend(im)
  }
  reference()
  const rig=await studio.load(id)
  if(request!==loading)return
  if(!rig||rig.info.resources['lod0.glb']!==actor.glb||rig.info.research.inputs.sheet!==actor.sheet)
    throw Error('Head or reference changed. Please reload.')
  ready=true
  $('play').disabled=false
  $('viewport').querySelector('canvas').style.visibility=''
  measure()
  layout()
  choose(motion,query.has('at')?Math.max(0,Math.min(1,Number(query.get('at'))||0)):position||peak[motion]||0)
  busy('')
  if(query.has('play'))playback()
}
async function start(){
  rows=await read('/cast.json')
  const k=query.get('person')+'~clean'
  const first=Object.hasOwn(rows,k)?k:Object.keys(rows)[0]
  studio=new Studio(document.querySelector('canvas'))
  studio.controls.addEventListener('change',draw)
  studio.controls.addEventListener('start',()=>{$('align').hidden=false})
  new ResizeObserver(place).observe($('viewport'))
  choice('looks',looks,key=>{look=key;measure()})
  choice('layers',layers,key=>{layer=key;reference()})
  for(const name of ['Rest','Reel',...Object.keys(duration).filter(x=>x!=='Reel')])
    $('motion').add(new Option(name,name))
  $('motion').onchange=e=>choose(e.target.value)
  $('time').oninput=e=>choose(motion==='Rest'?'Reel':motion,+e.target.value/1000)
  $('play').onclick=playback
  $('rest').onclick=()=>choose('Rest')
  $('light').onchange=measure
  $('info').onclick=details
  $('align').onclick=place
  $('closer').onclick=()=>{zoom=!zoom;place()}
  $('solo').onclick=()=>{solo=!solo;layout();url()}
  document.addEventListener('visibilitychange',()=>{previous=0})
  document.addEventListener('keydown',e=>{
    if($('details').open||e.target.matches('button,input,select,a'))return
    if(e.key===' '){e.preventDefault();playback()}
    if(e.key==='Escape'){zoom=false;place()}
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
      const keys=Object.keys(actor.views)
      setView(keys[(keys.indexOf(view)+(e.key==='ArrowRight'?1:-1)+keys.length)%keys.length])
    }
  })
  await load(first)
  setInterval(async()=>{
    if(document.hidden||!ready)return
    try{
      const latest=await read('/cast.json')
      if(!latest[id])return
      if(latest[id].asset!==actor.asset)return location.reload()
      if(Object.keys(latest).join()!==Object.keys(rows).join()){
        rows=latest
        roster()
      }
    }catch{ /* Keep the last complete pair while the local server restarts. */ }
  },8000)
}
start().catch(fail)
