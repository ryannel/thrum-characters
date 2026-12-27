import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { createLibrary } from './cell-loader.mjs'
import { place,local,pathBetween,pavementPose,selectRows } from './quarter-route.mjs'

const el=k=>document.getElementById(k)
const world=JSON.parse(el('data').textContent)
const {open,remove,offline}=createLibrary(world,el)
const {lots,rows,library:assets,span_m:span,roads}=world
const pieces=[...rows,...world.assets]
const templates=new Map(),distant=new Map(),active=new Map(),markers=new Map()
const label=name=>lots[name].label.toLowerCase().replace(/\b[a-z]/g,c=>c.toUpperCase()).replace(/ +/g,' ')
const keys=Object.keys(lots).sort((a,b)=>label(a).localeCompare(label(b)))
const nearest=[...rows].sort((a,b)=>a.distance-b.distance)
const first=nearest.slice(0,4).find(r=>r.r===3)||nearest[0]
const startKey=Object.keys(lots).find(k=>lots[k].row===first.id)
const otherKey=Object.keys(lots).find(k=>lots[k].row===nearest.find(r=>r.r===2).id&&k.endsWith('M04'))||keys.find(k=>k!==startKey)
if(!world.courts)el('view').querySelectorAll('option').forEach(o=>{if(o.value==='Garden')o.remove()})
const nfmt=x=>x.toLocaleString('en-US')
for(const key of keys){
  for(const name of ['destination','from'])el(name).add(new Option(label(key)+' · '+key,key))
}
el('destination').value=startKey
el('from').value=otherKey
const canvas=el('canvas'),panel=el('panel')
const renderer=new T.WebGLRenderer({canvas,antialias:true})
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFShadowMap
renderer.shadowMap.autoUpdate=false
renderer.toneMapping=T.ACESFilmicToneMapping
renderer.setPixelRatio(Math.min(1.35,devicePixelRatio))
const scene=new T.Scene()
const light=new T.HemisphereLight(0xfffcf5,0xfde5cd,1)
const sun=new T.DirectionalLight(0xffe6c6,3.98)
sun.castShadow=true
sun.shadow.mapSize.set(2048,2048)
sun.shadow.bias=-.00015
sun.shadow.normalBias=.021
const dusk={value:0}
const env=new T.PMREMGenerator(renderer)
scene.environment=env.fromScene(new RoomEnvironment(),.04).texture
env.dispose()
const ground=new T.Mesh(new T.PlaneGeometry(6000,6000),new T.MeshStandardMaterial({color:0xb8b7ab}))
ground.position.y=-.19
ground.rotation.x=-Math.PI/2
ground.receiveShadow=true
const camera=new T.PerspectiveCamera(54,1,.08,6000)
const controls=new OrbitControls(camera,canvas)
controls.minDistance=.2
controls.maxDistance=span*3
controls.maxPolarAngle=Math.PI*.62
controls.enablePan=true
scene.add(ground,sun,sun.target,light)
let pending=false,loading=false,request=0,desired=[],current=new Set(),framed=false,inner=null
let eye=[0,0],target=[0,0],focus=null,route=null,play=false,travel=0,then=0
let loaded=false,broken=false

const map=el('map')
map.setAttribute('viewBox',[-14,-14,span-16,span-16].join(' '))
for(const [address,lot] of Object.entries(lots)){
  const s=document.createElementNS(map.namespaceURI,'path')
  s.setAttribute('class','lot')
  s.setAttribute('d','M'+lot.footprint_xz_m.map(p=>p.join(',')).join('L')+'Z')
  s.dataset.address=address
  const hint=document.createElementNS(map.namespaceURI,'title')
  hint.textContent=label(address)
  s.appendChild(hint)
  s.addEventListener('click',()=>pick(address))
  el('shops').append(s)
  markers.set(address,s)
}

function render(){
  if(pending||broken)return
  pending=true
  requestAnimationFrame(()=>{
    pending=false
    renderer.render(scene,camera)
    panel.dataset.calls=renderer.info.render.calls
    panel.dataset.triangles=renderer.info.render.triangles
  })
}
function resize(){
  const {clientWidth:w,clientHeight:h}=canvas
  renderer.setSize(w,h,false)
  camera.aspect=w/h
  camera.updateProjectionMatrix()
}
resize()
function refresh(){
  renderer.shadowMap.needsUpdate=true
  render()
}
function illuminate(){
  const key=el('sun').value
  const [x,y,z,energy,sky,groundLight,tint]={
    Morning:[-86,72,-55,4.02,0xc0dfef,1.31,0xffefd7],
    Noon:[-36,125,32,3.59,0xaed8f1,1.45,0xfffbf4],
    'Late sun':[82,47,37,4.56,0xf8d8ae,1.13,0xffbe80],
    Dusk:[-44,58,80,1.08,0x405778,.61,0x94afff]
  }[key]
  const wide=overview()
  scene.background=new T.Color(sky)
  const far=key==='Dusk'?148:203
  scene.fog=wide?null:new T.Fog(sky,64,far)
  dusk.value=key==='Dusk'?1:0
  scene.environmentIntensity=dusk.value ? .079 : .16
  sun.color.setHex(tint)
  sun.intensity=energy
  light.color.setHex(dusk.value?0x789dd4:0xfffaff)
  light.groundColor.setHex(dusk.value?0x7584b8:0xffe7c9)
  light.intensity=groundLight
  sun.target.position.set(target[0],4,target[1])
  sun.position.copy(sun.target.position).add(new T.Vector3(x,y,z).multiplyScalar(wide?span/58:1))
  const half=wide?span*.85:56
  Object.assign(sun.shadow.camera,{left:-half,right:half,top:half,bottom:-half,near:.1,far:wide?span*8:340})
  sun.shadow.camera.updateProjectionMatrix()
  for(const lamp of lamps)lamp.intensity=dusk.value*75
  refresh()
}

// A local light rig for review. No illumination is baked into the building assets.
const lamps=Array.from({length:4},()=>new T.PointLight(0xffb565,0,9,2))
scene.add(...lamps)
function aimLamps(){
  const candidates=[]
  for(const r of rows)for(const x of [7,21,35,52]){
    const q=place(r,x,2.61)
    candidates.push([Math.hypot(q[0]-eye[0],q[1]-eye[1]),q])
  }
  candidates.sort((a,b)=>a[0]-b[0])
  lamps.forEach((lamp,i)=>lamp.position.set(candidates[i][1][0],4.03,candidates[i][1][1]))
}
function glazing(geometry){
  // One choice per connected pane, including all its triangles. The lighting
  // stays fixed when orbiting and cannot split a window across a storey line.
  const xyz=geometry.attributes.position,ix=geometry.index.array
  const root=Int32Array.from({length:xyz.count},(_,i)=>i)
  const find=v=>{while(root[v]!==v){root[v]=root[root[v]];v=root[v]}return v}
  for(let i=0;i<ix.length;i+=3){
    const a=find(ix[i])
    root[find(ix[i+1])]=a
    root[find(ix[i+2])]=a
  }
  const warmth=new Float32Array(xyz.count)
  for(let i=0;i<xyz.count;i++){
    const j=find(i)
    const number=Math.sin(xyz.getX(j)*21.77+xyz.getY(j)*18.15+xyz.getZ(j)*7.52)*1230.41
    const chance=number-Math.floor(number)
    warmth[i]=xyz.getY(j)<3.86 ? .89 : (chance<.57 ? 0 : chance)
  }
  geometry.setAttribute('warmth',new T.BufferAttribute(warmth,1))
}
function night(group){
  const done=new Set()
  group.traverse(o=>{
    if(!o.isMesh)return
    const mat=o.material
    const pane=mat.name==='Glazing'&&!o.name.startsWith('Glasshouse')
    if(pane&&!o.geometry.getAttribute('warmth'))glazing(o.geometry)
    if((!pane&&!['Light','Paper'].includes(mat.name))||done.has(mat))return
    done.add(mat)
    mat.customProgramCacheKey=()=>pane?'window-dusk':'lantern-dusk'
    mat.onBeforeCompile=shader=>{
      shader.uniforms.uDusk=dusk
      if(pane)shader.vertexShader='attribute float warmth;varying float vWarm;\n'+shader.vertexShader
        .replace('#include <project_vertex>','#include <project_vertex>\nvWarm=warmth;')
      const emit=pane?
        'totalEmissiveRadiance+=uDusk*vWarm*vec3(6.7,2.4,0.42);':
        'totalEmissiveRadiance+=uDusk*vec3(4.0,1.85,0.47);'
      shader.fragmentShader='uniform float uDusk;'+(pane?'varying float vWarm;':'')+'\n'+shader.fragmentShader
        .replace('#include <emissivemap_fragment>','#include <emissivemap_fragment>\n'+emit)
    }
  })
}
function transform(p){
  return new T.Matrix4().makeRotationY(p.r*Math.PI/2).setPosition(p.x,0,p.z)
}
function instantiate(group,items){
  group.updateMatrixWorld()
  const meshes=[]
  group.traverse(child=>{
    if(!child.isMesh)return
    if(child.material.transparent)throw Error('Use an opaque proxy')
    const o=new T.InstancedMesh(child.geometry,child.material,items.length)
    o.castShadow=o.receiveShadow=true
    scene.add(o)
    meshes.push({mesh:o,matrices:items.map(item=>transform(item).multiply(child.matrixWorld))})
  })
  distant.set(items[0].far,{meshes,items})
}
function cull(){
  for(const {meshes,items} of distant.values()){
    const keep=items.map((p,i)=>active.has(p.id)?-1:i).filter(i=>i>=0)
    for(const {mesh,matrices} of meshes){
      keep.forEach((k,i)=>mesh.setMatrixAt(i,matrices[k]))
      mesh.count=keep.length
      mesh.instanceMatrix.needsUpdate=true
      mesh.visible=mesh.count>0
      if(mesh.visible)mesh.computeBoundingSphere()
    }
  }
}
function info(){
  const key=el('destination').value
  const row=lots[key]
  const count=Object.values(lots).filter(r=>current.has(r.row)).length
  const files=new Set()
  for(const item of pieces)for(const file of assets[active.has(item.id)?item.block:item.far].files)files.add(file)
  const total=[...files].reduce((s,k)=>s+world.files[k].bytes,0)
  const mb=(total/1e6).toFixed(1)
  el('title').textContent=overview()?'Market quarter':walking()?'Cross the quarter':label(key)
  el('strap').textContent=overview()?world.blocks+' blocks · '+keys.length+' addresses':walking()?'Pavement · '+route.length.toFixed(1)+' m':key+' · '+row.storeys+' storeys'
  el('status').textContent=loading?'Loading nearby rows…':nfmt(count)+' detailed · '+nfmt(keys.length-count)+' distant · '+mb+' MB active assets'
  el('pin').setAttribute('cx',eye[0])
  el('pin').setAttribute('cy',eye[1])
  el('pin').style.display=overview()?'none':''
  for(const [k,s] of markers){
    s.classList.toggle('hi',current.has(lots[k].row))
    s.classList.toggle('focus',key===k&&!overview())
  }
  panel.dataset.rows=[...current].sort().join(',')
  panel.dataset.ready=loading?'0':'1'
  panel.dataset.bytes=total
  panel.dataset.detail=count
  panel.dataset.address=key
}
function fail(e){
  broken=true
  panel.dataset.ready='error'
  el('status').textContent=e.message
  console.error(e)
}
async function loadNearby(){
  if(loading||!loaded)return
  loading=true
  try{
    while(true){
      const serial=request
      const next=new Set(desired)
      const batch=pieces.filter(p=>{
        if(p.id.endsWith('.court'))return p.id===inner
        return (p.parents||[p.parent||p.id]).some(id=>next.has(id))
      })
      const names=new Set(batch.map(p=>p.block))
      info()
      await Promise.all([...names].map(async name=>{
        if(templates.has(name))return
        const src=await open(assets[name])
        night(src)
        templates.set(name,src)
      }))
      if(serial!==request)continue
      const ids=new Set(batch.map(p=>p.id))
      for(const [key,o] of active)if(!ids.has(key)){
        scene.remove(o)
        active.delete(key)
      }
      for(const p of batch)if(!active.has(p.id)){
        const o=templates.get(p.block).clone()
        o.applyMatrix4(transform(p))
        active.set(p.id,o)
        scene.add(o)
      }
      for(const [key,t] of templates)if(!names.has(key)){
        remove(t)
        templates.delete(key)
      }
      current=next
      cull()
      aimLamps()
      refresh()
      break
    }
    loading=false
    info()
  }catch(e){fail(e)}
}
function choose(){
  if(!loaded)return
  const ids=selectRows(rows,eye,overview()?0:Number(el('budget').value),focus,current).sort()
  const garden=world.courts&&ids.length&&['Garden','Courtyard'].includes(el('view').value)?
    lots[el('destination').value].row.slice(0,-1)+'.court':null
  if(ids.join()===desired.join()&&framed&&garden===inner){info();render();return}
  inner=garden
  desired=ids
  framed=true
  request++
  loadNearby()
}
const walking=()=>el('view').value==='Walk a route'
const overview=()=>['Rooftops','Plan'].includes(el('view').value)
const level=x=>{const t=((x+22)%world.pitch+world.pitch)%world.pitch
  return t>3.32&&t<18.68?-.125:0}
function position(){
  const view=el('view').value,key=el('destination').value,lot=lots[key]
  const row=rows.find(r=>r.id===lot.row)
  const xs=lot.footprint_xz_m.map(p=>local(row,p)[0])
  const centre=(Math.min(...xs)+Math.max(...xs))/2
  const p=(u,v)=>place(row,u,v)
  focus=overview()||walking()?null:row.id
  let h=2.24,head=3.64,fov=54,shift=.074
  el('walk').hidden=!walking()
  el('track').style.display=walking()?'':'none'
  el('whole').textContent=overview()?'Street view':'See all'
  if(overview()){
    const q=(span-44)*.5
    const scale=span*1.14/Math.min(1,camera.aspect)
    eye=view==='Plan'?[q,q+.014]:[q-scale*.64,q+scale*.79]
    target=[q,q]
    h=view==='Plan'?scale*1.14:scale*.89
    head=0
    shift=.0
    fov=56
  }else if(view==='Crossing'){
    eye=p(-10.5,17.33)
    target=p(8.,0)
    h=2.06;head=3.1;shift=.131
  }else if(view==='Shopfront'){
    eye=p(centre+2.86,14.2)
    target=p(centre,-.08)
    h=2.06;head=4.5;shift=.104;fov=56
  }else if(view==='Along the street'){
    eye=p(centre-7.22,5.87)
    target=p(centre+15,2.4)
    h=1.69;head=2.15;shift=.105
  }else if(view==='Garden'){
    const a=world.assets.find(r=>r.id===row.id.slice(0,-1)+'.court')
    eye=[a.x+27,a.z+42.33]
    target=[a.x+31,a.z+31]
    h=1.77;head=2.06;shift=.062;fov=54
  }else if(view==='Courtyard'){
    eye=p(centre<20?24:19,-27.5)
    target=p(centre,-15.4)
    h=3.51;head=5.28;shift=.115
  }else if(walking()){
    // Hold back a little on the final turn so the doorway stays in frame.
    const pose=pavementPose(route,Math.min(travel,Math.max(0,route.length-1.10)))
    eye=pose.eye
    target=pose.look
    h=route.length<.05?1.7:1.695+Math.min(...eye.map(level))
    head=h+.028
    fov=67
    shift=.053
    if(route.length<.05)target=p(centre,7)
    else if(route.length-travel<2.1){
      const blend=1-(route.length-travel)/2.1
      const end=lot.approach_xz_m.shop
      target=target.map((v,i)=>v+(end[i]-v)*blend)
      head+=blend*.23
      fov+=blend*6
    }
    el('stride').value=travel*1000/(route.length||1)
    el('position').textContent=travel.toFixed(1)+' / '+route.length.toFixed(1)+' m'
  }
  camera.fov=fov
  camera.clearViewOffset()
  camera.position.set(eye[0],h,eye[1])
  controls.target.set(target[0],head,target[1])
  controls.update()
  camera.setViewOffset(camera.aspect*1000,1000,0,-shift*1000,camera.aspect*1000,1000)
  camera.updateProjectionMatrix()
  if(!play){aimLamps();illuminate()}
  choose()
}
function pause(){
  play=false
  el('play').textContent='Play'
}
function path(){
  route=pathBetween(roads,el('from').value+'.shop',el('destination').value+'.shop')
  travel=0
  el('track').setAttribute('points',route.points.map(p=>p.join(',')).join(' '))
  el('play').disabled=route.length<.05
}
function reset(){
  pause()
  el('destination').value=startKey
  el('from').value=otherKey
  el('budget').value='4'
  el('view').value='Crossing'
  el('sun').value='Morning'
  path()
  position()
}
function pick(key){
  pause()
  el('destination').value=key
  if(!walking()&&!['Garden','Courtyard'].includes(el('view').value))el('view').value='Shopfront'
  path()
  position()
}
let animId=0
function animate(now){
  if(!play)return
  const dt=Math.max(0,Math.min(.10,(now-then)/1000))
  then=now
  if(!loading){
    travel=Math.min(travel+dt*2.35,route.length)
    if(travel>=route.length)pause()
    position()
  }
  if(play)animId=requestAnimationFrame(animate)
}
let pointer
canvas.addEventListener('pointerdown',e=>{pointer=[e.clientX,e.clientY]})
canvas.addEventListener('pointerup',e=>{
  if(!pointer||!overview()||Math.hypot(e.clientX-pointer[0],e.clientY-pointer[1])>5)return
  const ray=new T.Raycaster()
  ray.setFromCamera(new T.Vector2(2*e.clientX/canvas.clientWidth-1,1-2*e.clientY/canvas.clientHeight),camera)
  const hit=ray.intersectObjects(scene.children,true).find(h=>h.point.y>1.3)
  if(!hit)return
  let best,score=3.0
  for(const [id,lot] of Object.entries(lots)){
    const [xs,zs]=[0,1].map(k=>lot.footprint_xz_m.map(pt=>pt[k]))
    const dx=Math.max(0,Math.min(...xs)-hit.point.x,hit.point.x-Math.max(...xs))
    const dz=Math.max(0,Math.min(...zs)-hit.point.z,hit.point.z-Math.max(...zs))
    if(Math.hypot(dx,dz)<score){score=Math.hypot(dx,dz);best=id}
  }
  if(best)pick(best)
})
controls.addEventListener('change',render)
controls.addEventListener('start',pause)
controls.addEventListener('end',()=>{
  if(overview())return
  eye=[camera.position.x,camera.position.z]
  target=[controls.target.x,controls.target.z]
  focus=null
  choose()
  illuminate()
})
const events={
  view:()=>{pause();path();position()},
  destination:()=>pick(el('destination').value),
  from:()=>{pause();path();position()},
  budget:choose,
  sun:illuminate
}
for(const [id,fn] of Object.entries(events))el(id).addEventListener('change',fn)
el('whole').onclick=()=>{
  pause()
  el('view').value=overview()?'Crossing':'Rooftops'
  position()
}
el('play').onclick=()=>{
  cancelAnimationFrame(animId)
  if(play){pause();return}
  if(travel>=route.length)travel=0
  play=true
  el('play').textContent='Pause'
  then=performance.now()
  animId=requestAnimationFrame(animate)
}
el('stride').oninput=()=>{pause();travel=el('stride').value*route.length/1000;position()}
el('reset').onclick=reset
window.addEventListener('resize',()=>{resize();if(loaded)position()})
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()})
async function init(){
  if(!offline&&location.protocol==='file:')throw Error('Open inspect.html for offline use')
  const groups=new Map()
  for(const p of pieces){
    if(!groups.has(p.far))groups.set(p.far,[])
    groups.get(p.far).push(p)
  }
  let count=0
  const tasks=[...groups.entries()]
  async function next(){
    while(tasks.length){
      const [key,items]=tasks.shift()
      instantiate(await open(assets[key]),items)
      el('status').textContent='Loading skyline · '+(++count)+' / '+groups.size
    }
  }
  await Promise.all(Array.from({length:3},next))
  cull()
  loaded=true
  panel.disabled=false
  el('whole').disabled=false
  reset()
}
init().catch(fail)
