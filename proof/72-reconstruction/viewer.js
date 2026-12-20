import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {Studio} from './web/studio.js'
import {duration,peak} from './web/performance.js'
import {readAsset} from './web/assets.js'

const el=id=>document.getElementById(id)
const query=new URLSearchParams(location.search)
const state=await fetch('/state.json').then(r=>r.json())
const test=query.has('test'), studio=new Studio(document.querySelector('canvas'),test,150)
const vector=(...v)=>new T.Vector3(...v), rad=Math.PI/180
const shots=['Front','45°','90°','135°','Back','225°','270°','315°','Above','Below']
const detail={Face:[.189,0,-.027,0],Eyes:[.090,0,0,.002],Mouth:[.105,0,-.067,.01],
  Nose:[.064,0,-.032,.02,-15,-24], 'Ear R':[.104,-.072,-.018,-.077,-85,0],
  'Ear L':[.104,.072,-.018,-.077,85,0],Chin:[.119,0,-.1,-.03,-12,-61],
  Crown:[.161,0,.095,-.08,0,84],Skin:[.040,-.036,-.024,-.006,-22,0]}
const display={Studio:'Beauty',Unlit:'Flat',Clay:'Clay',Normals:'Normals',Depth:'Depth',Wire:'Wire'}
const grey=new T.MeshStandardMaterial({color:0xbdb7ad,roughness:.72})
const normal=new T.MeshNormalMaterial(),wire=new T.MeshBasicMaterial({wireframe:true,color:0x9be2c9})
const meshes={},names=Object.keys(state)
let id=names.includes(query.get('id'))?query.get('id'):names[0],build='Portrait',shot='Front',shade='Studio'
let origin=vector(),model=null,ready=false,loading=0,free=false,frame=0,playing=false,previous=0
let motion='Rest',time=0
const actor=()=>build==='Portrait'
const status=()=>state[id]
if(!status().actor||query.get('mode')==='sculpt')build='Sculpt'
const title=n=>n[0].toUpperCase()+n.slice(1)
const agreed=()=>!el('source').hidden
const mode=()=>actor()?shade:shades().includes(shade)?shade:'Clay'
const shades=()=>actor()?Object.keys(display):['Clay','Normals','Wire']
const enabled=()=>ready&&actor()

function group(key,labels,choose){
  for(const label of labels){
    const button=document.createElement('button')
    button.textContent=label
    button.onclick=()=>choose(label)
    el(key).append(button)
  }
}
function select(key,label,available=()=>true){
  for(const b of el(key).children){
    b.setAttribute('aria-pressed',String(b.textContent===label))
    b.disabled=!available(b.textContent)
  }
}
function ui(){
  select('who',title(id))
  select('build',build,k=>k!=='Portrait'||!!status().actor)
  select('angles',!free&&shot)
  select('shots',!free&&shot)
  select('surface',mode(),k=>shades().includes(k))
  el('badge').textContent=ready?title(id)+'  ·  '+(actor()?mode():build==='Sculpt'?'Sculpt':'Previous sculpt'):'Loading '+title(id)+'…'
  el('subtitle').textContent=actor()?(status().actorLabel||'Animated head · 52 controls · No groom'):build==='Sculpt'?
    (status().sculptLabel||'Ten-view fit · Depth and normals'):(status().previousLabel||'Study 70 · Previous geometry')
  el('state').textContent=(status().study||'Study 72')+'  /  '+(actor()?status().actor:build==='Sculpt'?status().clay:(status().previous||'baseline')).slice(0,7)
  const file=actor()?'/characters/'+id+'/lod0.glb':'/'+id+'/'+(build==='Sculpt'?'clay':'previous')+'.glb'
  el('download').href=file
  el('download').download=id+'-'+build.toLowerCase()+'.glb'
  for(const key of ['motion','play','time'])el(key).disabled=!enabled()
  for(const key of ['style','light'])el(key).disabled=!['Studio','Clay'].includes(mode())
  el('source-toggle').setAttribute('aria-pressed',String(agreed()))
  el('note').textContent=agreed()?(free?'Free orbit · Reset to match the capture.':
    'Fitted orthographic camera · Drag to orbit.'): 'Drag to orbit · Scroll to zoom'
  el('play').textContent=playing?'Ⅱ':'▶'
  el('play').setAttribute('aria-label',playing?'Pause':'Play')
  el('motion').value=motion
  if(agreed()){
    const n=shots.indexOf(shot)+1
    const src='/'+id+'/cell-'+String(n).padStart(2,'0')+'.png'
    const img=el('source').querySelector('img')
    el('source').querySelector('figcaption').textContent=status().captureLabel||'Capture'
    if(img.getAttribute('src')!==src)img.src=src
    img.alt=title(id)+' · '+shot+' reference'
  }
}
function pose(){
  if(!enabled())return
  const rest=motion==='Rest'
  studio.drive(rest?'Idle':motion,time,1,0,rest?0:1)
  el('seconds').textContent=(time*(duration[motion]||0)).toFixed(2)+' s'
  el('time').value=Math.round(1000*time)
}
function draw(){
  if(!ready)return
  studio.render()
  const direction=studio.controls.target.clone().sub(studio.camera.position).normalize()
  const turn=Math.atan2(-direction.x,-direction.z)/rad
  const pitch=Math.asin(-direction.y)/rad
  el('heading').textContent=(Math.round(turn*10)/10)+'° turn · '+(Math.round(pitch*10)/10)+'° tilt'
}
function light(){
  const angle=+el('light').value
  studio.light(el('style').value,angle)
  el('rotation').textContent=angle+'°'
  if(ready){
    if(actor())studio.debug(display[shade])
    else model.traverse(o=>{if(o.isMesh)o.material=mode()==='Normals'?normal:mode()==='Wire'?wire:grey})
    draw()
  }
}
function resize(){
  const area=el('view'),w=area.clientWidth,h=area.clientHeight
  if(!w||!h)return
  studio.resize(0,0,w,h)
  if(ready&&!free)position()
  else draw()
}
function position(){
  if(!ready)return
  const ratio=studio.camera.aspect
  let center=origin.clone(),rotation=new T.Matrix4(),height
  if(shot in detail){
    const [size,x,y,z,yaw=0,pitch=0]=detail[shot]
    rotation.makeRotationY(yaw*rad).multiply(new T.Matrix4().makeRotationX(-pitch*rad))
    height=size*Math.max(1,.95/ratio)
    center.add(vector(x,y,z))
  }else if(agreed()){
    // The solver rotates points around (0,0,-80 mm), then projects
    // them at one isotropic scale. Invert all three rotations for the lens.
    const {resolution:[w,h],camera:[x,y,s,turn,pitch,roll=0]}=Object.values(status().evidence)[shots.indexOf(shot)]
    rotation.makeRotationY(-turn*rad).multiply(new T.Matrix4().makeRotationX(-pitch*rad))
      .multiply(new T.Matrix4().makeRotationZ(-roll*rad))
    center.z-=.08
    center.add(vector((w-1)/2-x,y-(h-1)/2,0).multiplyScalar(.001/s).applyMatrix4(rotation))
    height=.001/s*Math.max(h,w/ratio)
  }else{
    const index=shots.indexOf(shot),yaw=index>=8?0:index*45,pitch=index>=8?(index===8?30:-30):0
    rotation.makeRotationY(yaw*rad).multiply(new T.Matrix4().makeRotationX(-pitch*rad))
    center.add(vector(0,-.015,-.076))
    height=.294*Math.max(1,.88/ratio)
  }
  const dist=height/(2*Math.tan(studio.camera.fov*rad/2))
  studio.fly(center,vector(0,0,dist).applyMatrix4(rotation),false)
  if(agreed()){
    const a=height*ratio/2,b=height/2
    const camera=studio.aligned=new T.OrthographicCamera(-a,a,b,-b,.01,45)
    camera.position.copy(studio.camera.position)
    camera.quaternion.setFromRotationMatrix(rotation)
    camera.updateMatrixWorld()
  }
  draw()
}
function aim(label){
  if(label in detail)el('source').hidden=true
  shot=label
  free=false
  ui()
  resize()
}
async function clay(name,key){
  const filename=(key==='Sculpt'?'clay':'previous')+'.glb'
  const path='/'+name+'/'
  const expected=key==='Sculpt'?state[name].clay:state[name].previous
  const bytes=await readAsset(path,filename,expected?{[filename]:expected}:null)
  const obj=(await new GLTFLoader().parseAsync(bytes,path)).scene
  obj.traverse(o=>{
    if(!o.isMesh)return
    o.castShadow=o.receiveShadow=true
    o.material.dispose()
    o.material=grey
  })
  return obj
}
async function load(){
  const request=++loading
  ready=false
  pause()
  el('error').hidden=true
  if(model)studio.stage.remove(model)
  ui()
  try{
    if(actor()){
      const rig=await studio.load(id)
      if(request!==loading)return
      if(!rig||rig.info.resources['lod0.glb']!==status().actor)throw Error('Study changed. Reload this page.')
      origin=rig.eyes.clone()
      model=rig.obj
    }else{
      const k=id+'-'+build
      const object=await (meshes[k]??=clay(id,build))
      if(request!==loading)return
      model=object
      origin=vector()
    }
    if(studio.active?.obj!==model&&studio.active)studio.stage.remove(studio.active.obj)
    studio.stage.add(model)
    studio.rig.position.copy(origin)
    ready=true
    free=false
    ui()
    pose()
    light()
    resize()
    if(!actor())el('seconds').textContent='Rest'
    const url=new URL(location.href)
    url.searchParams.set('id',id)
    history.replaceState(null,'',url)
  }catch(e){
    if(request!==loading)return
    el('error').hidden=false
    el('error').textContent=e.message
    console.error(e)
  }
}
function pause(){
  cancelAnimationFrame(frame)
  previous=0
  playing=false
  ui()
}
function tick(t){
  if(!playing||!enabled())return
  if(previous)time=(time+(t-previous)/1000/duration[motion])%1
  previous=t
  pose()
  draw()
  frame=requestAnimationFrame(tick)
}
function play(){
  if(!enabled())return
  if(playing)return pause()
  if(motion==='Rest'){motion='Reel';time=0}
  playing=true
  ui()
  frame=requestAnimationFrame(tick)
}
function chooseMotion(key,at=peak[key]??0){
  pause()
  motion=key
  time=at
  ui()
  pose()
  draw()
}
group('who',names.map(title),k=>{id=k.toLowerCase();if(actor()&&!status().actor)build='Sculpt';load()})
group('build',['Portrait','Sculpt','Previous'],k=>{build=k;load()})
group('angles',shots,aim)
group('shots',Object.keys(detail),aim)
group('surface',Object.keys(display),key=>{shade=key;ui();light()})
el('source-toggle').onclick=()=>{
  el('source').hidden=agreed()
  aim(shot in detail?'Front':shot)
}
el('reset').onclick=()=>aim(shot)
el('light').oninput=light
el('style').onchange=light
el('play').onclick=play
el('motion').onchange=e=>chooseMotion(e.target.value)
for(const name of ['Rest','Reel','Smile','Blink','Speech','Soft','Laugh','Pucker','Frown','Stretch','Compress','Surprise','Idle']){
  el('motion').add(new Option(name,name))
}
el('time').oninput=e=>chooseMotion(motion==='Rest'?'Reel':motion,+e.target.value/1000)
studio.controls.addEventListener('start',()=>{free=true;ui()})
studio.controls.addEventListener('change',()=>{if(free)draw()})
window.addEventListener('keydown',e=>{
  if(e.code==='Space'&&!e.target.closest('button,input,select,a')){
    e.preventDefault()
    play()
  }
})
new ResizeObserver(resize).observe(el('view'))
if(test)window.review={studio,aim,chooseMotion,get ready(){return ready},get key(){return [id,build,mode(),shot,motion]}}
await load()
