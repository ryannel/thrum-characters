// The local file and HTTP viewer use the same cell policy. A replacement becomes
// visible only after both sides have loaded. At rest there is one detailed pair.
import * as T from 'three'
import { mount } from './stream-visit.mjs'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { createLibrary } from './cell-loader.mjs'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'

const el=id=>document.getElementById(id)
const world=JSON.parse(el('data').textContent)
const {cells,length}=world
const {open,remove,palette,offline}=createLibrary(world,el)

const renderer=new T.WebGLRenderer({canvas:el('canvas'),antialias:true})
renderer.setPixelRatio(Math.min(1.5,devicePixelRatio))
renderer.shadowMap.enabled=true
renderer.shadowMap.autoUpdate=false
renderer.shadowMap.type=T.PCFShadowMap
renderer.toneMapping=T.ACESFilmicToneMapping
renderer.toneMappingExposure=1.032
const scene=new T.Scene()
const sky=new T.Color(0xd0e4eb)
scene.background=sky
scene.fog=new T.Fog(sky,80,219)
const env=new T.PMREMGenerator(renderer)
scene.environment=env.fromScene(new RoomEnvironment(),.04).texture
scene.environmentIntensity=.17
env.dispose()
const ground=new T.Mesh(new T.PlaneGeometry(2000,2000),new T.MeshStandardMaterial({color:0xb8b7ab}))
ground.position.y=-.16
ground.rotation.x=-Math.PI/2
ground.receiveShadow=true
const camera=new T.PerspectiveCamera(54,1,.05,3000)
const controls=new OrbitControls(camera,renderer.domElement)
controls.minDistance=.2
controls.maxDistance=2400
controls.maxPolarAngle=Math.PI*.82
const sun=new T.DirectionalLight(0xffe6c6,3.98)
sun.castShadow=true
sun.shadow.mapSize.set(2048,2048)
sun.shadow.bias=-.0001
sun.shadow.normalBias=.018
Object.assign(sun.shadow.camera,{left:-48,right:48,top:48,bottom:-48,near:.1,far:300})
sun.shadow.camera.updateProjectionMatrix()
scene.add(sun,sun.target,ground,new T.HemisphereLight(0xfffaff,0xfde5cd,1.18))
const shown=new Map()
let pair=-1,wanted=-1,loading=false,side=1,address,current=null
let pending=false,visit=null,entering=false
function draw(){
  if(pending)return
  pending=true
  requestAnimationFrame(()=>{pending=false;renderer.render(scene,camera)})
}
function refresh(){
  renderer.shadowMap.needsUpdate=true
  draw()
}
function resize(){
  const {clientWidth:w,clientHeight:h}=renderer.domElement
  renderer.setSize(w,h,false)
  camera.aspect=w/h
  camera.updateProjectionMatrix()
}
resize()
function illuminate(){
  const a=T.MathUtils.degToRad(Number(el('sun').value))
  sun.target.position.set(Number(el('track').value),5,11)
  sun.position.copy(sun.target.position).add(new T.Vector3(85*Math.sin(a),80,85*Math.cos(a)))
  refresh()
}
// The map and the pavement camera use the same measured strip along each row.
const paths=world.paths
const streets=paths?.nodes
const walking=new T.Group()
walking.visible=false
if(paths){
  const vertices=[]
  for(const edge of paths.edges)for(const endpoint of edge.endpoints){
    const [x,z]=streets[endpoint].xz_m
    vertices.push(x,.114,z)
  }
  const geo=new T.BufferGeometry()
  geo.setAttribute('position',new T.Float32BufferAttribute(vertices,3))
  const line=new T.LineSegments(geo,new T.LineBasicMaterial({color:0x56f5da,toneMapped:false}))
  walking.add(line)
  const dots=new T.BufferGeometry(),positions=[],colors=[]
  for(const item of Object.values(streets))if(item.address){
    const [x,z]=item.xz_m
    positions.push(x,.125,z)
    colors.push(...(item.kind==='home'?[1,.5,.04]:[.12,.96,.78]))
  }
  dots.setAttribute('position',new T.Float32BufferAttribute(positions,3))
  dots.setAttribute('color',new T.Float32BufferAttribute(colors,3))
  walking.add(new T.Points(dots,new T.PointsMaterial({vertexColors:true,size:4.7,sizeAttenuation:false,toneMapped:false})))
  scene.add(walking)
}
const count=cells.reduce((n,c)=>n+c.lots.length,0)
function status(){
  for(const [id,s] of shown){
    s.indicator.dataset.mode=s.hi?'detail':'far'
    for(const button of s.indicator.children)button.dataset.focus=button.dataset.address===address?.address&&id===address.cell?'1':'0'
  }
  el('destination').disabled=loading||entering
  const metrics=pair<0?world.stats.skyline:world.paired[pair]
  const detail=pair<0?0:cells.filter(c=>c.pair===pair).reduce((n,c)=>n+c.lots.length,0)
  el('title').textContent=address?address.label:'The high street'
  el('strap').textContent=address?address.address+'    /    '+address.storeys+' storeys':count+' lots    /    '+Number(length.toFixed(1))+' metres'
  el('status').textContent=loading?'Loading the next block…':
    detail+' detailed · '+(count-detail)+' distant · '+metrics.triangles.toLocaleString('en-US')+' triangles'
  if(!loading&&walking.visible)el('status').textContent=paths.edges.length+' checked links · shops in green · homes in amber'
  el('panel').dataset.ready=loading||entering?'0':'1'
  el('panel').dataset.pair=String(pair)
  el('panel').dataset.detail=String(detail)
  el('panel').dataset.sharedMaps=String(palette.size)
}
function failure(err){
  el('status').textContent=err.message
  el('panel').dataset.ready='error'
  console.error(err)
}
async function swap(){
  if(loading)return
  loading=true
  try{
    while(wanted!==pair){
      status()
      const key=wanted
      const group=cells.filter(c=>c.pair===key)
      const incoming=await Promise.all(group.map(c=>open(c.block,c)))
      if(key!==wanted){incoming.forEach(remove);continue}
      for(const s of shown.values()){
        if(s.hi)remove(s.hi)
        s.hi=null
        s.far.visible=true
      }
      group.forEach((c,i)=>{
        const s=shown.get(c.id)
        s.far.visible=false
        s.hi=incoming[i]
        scene.add(s.hi)
      })
      pair=key
    }
    loading=false
    status()
    refresh()
  }catch(err){
    loading=false
    failure(err)
  }
}
function pose(){
  if(visit)return visit.frame()
  const x=Number(el('track').value),view=el('view').value
  const forward=side
  const pavement=streets?.[side===1?'N.cross.0':'S.cross.0'].xz_m[1]??(side===1?1.72:20.28)
  const map=view==='Map'
  walking.visible=map&&!!paths
  scene.fog.near=map?2300:88
  scene.fog.far=map?2900:230
  const aim=(eye,target,fov)=>{
    camera.position.set(...eye)
    controls.target.set(...target)
    camera.fov=fov
    camera.updateProjectionMatrix()
    controls.update()
  }
  if(map){
    const scale=Math.max(length*.41,length*1.665/camera.aspect)
    aim([length*.5-5,scale,11+scale*.30],[length*.5,0,11],40)
  }else if(view==='Pavement'){
    aim([x,1.71,pavement],[x+forward*10,3.54,11-10.65*side],65)
  }else if(view==='Shopfront'){
    aim([x+side*.47,1.615,11-side*2.15],[x,2.38,11-11*side],41)
  }else if(view==='Rooftops'){
    aim([x-side*15,23.5,11+side*22.4],[x+side*13,6.8,11],48)
  }else{
    aim([x,2.44,11],[x+forward*26,5.51,11],57)
  }
  el('station').textContent=x.toFixed(1)+' m'
  if(view==='Shopfront'){
    const cell=cells.find(c=>c.opposite===(side===-1)&&c.range_m[0]<=x&&c.range_m[1]>=x)
    const lot=cell?.lots.find(l=>Math.abs(x-cell.x)>=l.local_x&&Math.abs(x-cell.x)<l.local_x+l.width)
    address=lot?{...lot,cell:cell.id}:null
  }else address=null
  const gap=c=>Math.max(0,c.range_m[0]-x,x-c.range_m[1])
  current=cells.reduce((best,c)=>gap(c)<gap(best)?c:best,cells[0])
  wanted=map||el('detail').value==='far'?-1:current.pair
  status()
  illuminate()
  return swap()
}
function indicator(c){
  const root=el(c.opposite?'mapS':'mapN')
  const row=document.createElement('div')
  row.className='row'
  row.style.width=(c.range_m[1]-c.range_m[0])/length*100+'%'
  const direction=c.opposite?-1:1
  const lots=c.opposite?[...c.lots].reverse():c.lots
  for(const lot of lots){
    const b=document.createElement('button')
    b.type='button'
    b.title=lot.label
    b.dataset.address=lot.address
    if(c.visits?.some(v=>lot.address===c.id+'/'+v.lot))b.dataset.visit='true'
    b.setAttribute('aria-label',lot.address+' '+lot.label)
    b.style.flex=String(lot.width)
    b.onclick=()=>{
      el('view').value='Shopfront'
      el('track').value=c.x+direction*(lot.local_x+lot.width/2)
      side=direction
      pose()
    }
    row.append(b)
  }
  root.append(row)
  return row
}
function reset(){
  el('detail').value='auto'
  el('sun').value=-53
  el('track').value=cells.find(c=>c.pair===world.focus).range_m[0]
  el('view').value='Avenue'
  side=1
  return pose()
}
async function enter(){
  const [id,lot]=el('destination').value.split('/')
  const cell=cells.find(c=>c.id===id)
  const v=cell?.visits?.find(o=>o.lot===lot)
  if(visit||entering||loading||!v)return
  entering=true
  el('panel').disabled=true
  side=cell.opposite?-1:1
  el('track').value=cell.x+side*(v.offset+v.w/2)
  el('detail').value='auto'
  el('view').value='Shopfront'
  let building
  try{
    await pose()
    if(pair!==cell.pair)throw Error('The selected block is unavailable')
    el('status').textContent='Opening the house…'
    building=await open(v.asset)
    visit=mount({house:building,cell,choice:v,outer:shown.get(cell.id).hi,scene,camera,renderer,controls,sun,refresh,dispose:remove})
    el('panel').dataset.ready='1'
  }catch(err){
    if(building)remove(building)
    failure(err)
  }finally{
    entering=false
    el('destination').disabled=false
    el('panel').disabled=false
    el('destination').value=''
  }
}
async function start(){
  if(!offline&&location.protocol==='file:')throw Error('Open inspect.html for offline use')
  scene.add(await open(world.junctions))
  for(const c of cells)shown.set(c.id,{indicator:indicator(c),far:null,hi:null})
  await Promise.all(cells.map(async c=>{
    const s=shown.get(c.id)
    s.far=await open(c.far,c)
    scene.add(s.far)
  }))
  for(const c of cells)for(const v of c.visits||[]){
    el('destination').hidden=false
    const address=c.id+'/'+v.lot
    el('destination').add(new Option(address+' · '+v.label,address))
  }
  el('destination').onchange=enter
  el('leave').onclick=()=>{visit.leave();visit=null;pose()}
  el('track').max=length
  el('view').onchange=pose
  el('detail').onchange=pose
  el('flip').onclick=()=>{side=-side;pose()}
  el('track').oninput=pose
  el('reset').onclick=reset
  el('sun').oninput=()=>visit?visit.frame():illuminate
  controls.addEventListener('change',draw)
  window.addEventListener('resize',()=>{resize();pose()})
  el('panel').disabled=false
  await reset()
  // Only accept a known address. The hash can never name an asset or URL.
  const key=location.hash.slice(1)
  if(key&&Array.from(el('destination').options).some(o=>o.value===key)){
    el('destination').value=key
    await enter()
    if(visit){
      el('inside').value='Bookshop'
      el('inside').onchange()
    }
  }
}
start().catch(failure)
