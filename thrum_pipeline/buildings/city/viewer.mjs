// Orbit, cut away, walk the stair and compare two exported levels entirely offline.
import * as T from 'three'
import { portraitPlan,shavingMirror } from './interior-view.mjs'
import { cameras as quayCameras,harbour } from './harbour/harbour-view.mjs'
import { walkLine,guidedPose,shopPose } from './route.mjs'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'

const el = id => document.getElementById(id)
const data = JSON.parse(el('data').textContent)
const {heroes, length, focus} = data
let hero=heroes[0]
const district = focus != null
if(data.credit) {
  const block=el('credit')
  block.hidden=false
  block.textContent=data.credit
  for(const [text,href] of [['Source',data.link],['Licence',data.license]]) {
    if(!href || !URL.canParse(href) || new URL(href).protocol!=='https:') continue
    const a=document.createElement('a')
    a.textContent=text
    a.href=href
    a.target='_blank'
    a.rel='noopener noreferrer'
    block.append(' · ',a)
  }
}
const vec = (x,y,z)=>new T.Vector3(x,z,-y)
const scene = new T.Scene()
const renderer = new T.WebGLRenderer({canvas:el('canvas'),antialias:true})
renderer.setPixelRatio(Math.min(window.devicePixelRatio,1.65))
renderer.shadowMap.enabled=true
renderer.shadowMap.autoUpdate=false
renderer.shadowMap.type=T.PCFShadowMap
renderer.toneMapping=T.ACESFilmicToneMapping
scene.background = new T.Color(0xdce6e9)
const env = new T.PMREMGenerator(renderer)
scene.environment = env.fromScene(new RoomEnvironment(),.04).texture
scene.environmentIntensity = .16
env.dispose()
const ground = new T.Mesh(new T.PlaneGeometry(2000,2000),
  new T.MeshStandardMaterial({color:0xc9c6bc,roughness:1}))
ground.rotation.x=-Math.PI/2
ground.position.y=data.quay?-2.8:-.16
ground.receiveShadow=true
const camera = new T.PerspectiveCamera(42,1,.04,1300)
const controls = new OrbitControls(camera,renderer.domElement)
controls.minDistance=.2
controls.maxDistance=district?1040:Math.max(164,length*6)
// Preset cameras can aim up at rooflines or stair landings. Clamping their
// polar angle just below the horizon lifts the eye above its specified height.
controls.maxPolarAngle=Math.PI*.82
const sun=new T.DirectionalLight(0xffe6c6,3.54)
const ambient = new T.HemisphereLight(0xfffaff,0xfde5cd,1)
sun.castShadow=true
sun.shadow.mapSize.set(2048,2048)
sun.shadow.bias=-.00009
sun.shadow.normalBias=.011
scene.add(ground,sun,sun.target,ambient)
const lamps = Array.from({length:hero?5:0},()=>{
  const lamp=new T.PointLight(0xffd69a,0,6.6,2)
  scene.add(lamp)
  return lamp
})

const middle=length*.5
const d=Math.max(19,length)
const addresses={}
const declare=(name,eye,aim,fov=43,mode='out')=>{addresses[name]={eye:vec(...eye),aim:vec(...aim),fov,mode}}
if (district) {
  const x=focus*55
  declare('Avenue',[x-.4,-11,2.95],[x+26,-11,6.25],57,'road')
  declare('Pavement',[x+1,-3.95,1.78],[x+13,-1.92,4.55],61,'road')
  declare('Corner',[x+47,-14.5,2.8],[x+30,-.69,6.34],51)
  declare('Roofline',[x-9,-27,24.8],[x+34,-5.7,6.62],40)
  declare('District',[middle-35,-155,168],[middle,-11,5],46,'map')
} else if(data.quay){
  quayCameras(declare,d)
} else {
  declare('Street',[middle+d*.83,-d*.93,9.3],[middle+.126*d,1.1,6.53],36)
  declare('Elevation',[middle,-d*1.41,7.9],[middle,0,7.9],30)
  declare('Pavement',[length*.87,-6,1.73],[length*.48,0,5.25],53,'road')
  declare('Shops',[length*.35,-9.6,1.64],[length*.455,0,2.415],38)
  declare('Corner',[length+8,-7,2.13],[length-2.55,1.1,4.27],54)
  declare('Rooftops',[middle-d*.29,-d*.841,30.5],[middle,5,7.65],39)
}
let route,mirror
const exteriorViews=Object.keys(addresses)
function homeCameras(){
  if(!hero) return
  mirror?.dispose()
  mirror=hero.side_lobby_m?shavingMirror(near,hero.id):undefined
  route=walkLine(hero)
  el('floor').replaceChildren()
  for(const key of Object.keys(addresses))if(!exteriorViews.includes(key))delete addresses[key]

  const {w,x,d,h,levels}=hero
  const room=(name,a,b,fov,state='inside')=>declare(name,[x+a[0],a[1],a[2]],[x+b[0],b[1],b[2]],fov,state)
  room(hero.rooms[0].name,...shopPose(hero))
  room('Staircase',[w-1.6,2.654,1.68],[w-1.45,6.1,2.41],68)
  room('Living room',[4.88,.75,levels[1]+1.43],[1.786,2.13,levels[1]+1.142],62)
  room('Bedroom',[4.701,.755,levels[2]+1.482],[1.412,1.946,levels[2]+.91],62)
  room('Kitchen',[w*.46,d+.41,levels[1]+1.54],[.71,d+2.18,levels[1]+1.06],69)
  room('Music room',[w-4.72,3.44,levels[1]+1.52],[1.21,5.63,levels[1]+1.01],72)
  room(hero.rooms[4].name,[w*.362,d+.477,1.61],[.665,d+(hero.y*.618),1.261],67)
  room('Walk upstairs',[w-1.03,-2,1.76],[w-1,4,1.8],74,'walk')
  room('Section',[w+17.33,-11.69,15.92],[w*.5,7.28,h*.406],45,'section')
  room('Floor',[w+8,-5.8,20.7],[w*.51,7.55,.31],43,'floor')
  room('Rear',[w+12,d+18,15],[w*.5,9.341,h*.5],41,'rear')
  for(let i=0;i<levels.length;i++) el('floor').add(new Option(i?'Storey '+(i+1):'Ground floor',i))
}
function cameras(){
  homeCameras()
  el('view').replaceChildren()
  Object.keys(addresses).forEach(name=>el('view').add(new Option(name,name)))
}
let pending=false
function draw(){
  if(pending) return
  pending=true
  requestAnimationFrame(()=>{
    pending=false
    renderer.render(scene,camera)
  })
}
function invalidate(){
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
const leaves=[], nodes=[]
let near,far,waterfront
const settings=()=>addresses[el('view').value]
const inside=()=>['walk','inside'].includes(settings().mode)
function sunlight(){
  const t=T.MathUtils.degToRad(Number(el('sun').value))
  const depth=data.quay?Math.max(31,length*.62):hero&&settings().mode!=='out'&&!district?16:district?48:32
  const target=data.quay?vec(middle,-2.83,6):district?vec(focus*55+21,-11,6):vec(hero?hero.x+hero.w*.5:middle,5.6,6)
  sun.target.position.copy(target)
  sun.position.copy(target).add(new T.Vector3(2*depth*Math.sin(t),1.68*depth,2*depth*Math.cos(t)))
  Object.assign(sun.shadow.camera,{left:-depth,right:depth,top:depth,bottom:-depth,near:.05,far:depth*5})
  sun.shadow.camera.updateProjectionMatrix()
  sun.intensity=inside()?1.85:3.58
  ambient.intensity=inside()?.862:1.04
  renderer.toneMappingExposure=inside()?1.285:1.025
  waterfront?.update()
  const selected=hero?.lamps.map(info=>{
    const [x,y,z]=info.position
    const point=vec(hero.x+x,y,z)
    return {point,distance:camera.position.distanceTo(point),energy:info.energy,soft:info.soft}
  }).sort((a,b)=>a.distance-b.distance)
  lamps.forEach((lamp,i)=>{
    const l=selected[i]
    lamp.visible=inside() && !!l
    if(l){
      lamp.position.copy(l.point)
      lamp.intensity=l.energy*(l.soft===.21?.07:.16)
    }
  })
}
let currentSwing
function swing(){
  const angle=Number(el('door').value)/90
  if(currentSwing===angle) return
  currentSwing=angle
  for(const leaf of leaves) {
    const name=leaf.userData.name||leaf.name
    leaf.rotation.y=name.startsWith(hero.id+'.')?angle*T.MathUtils.degToRad(leaf.userData.swing_degrees):0
  }
  invalidate()
}
function switchDetail(){
  const distant=el('detail').value==='far'
  near.visible=!distant
  if(far) far.visible=distant
  waterfront?.update()
  const pack=distant?data.far:data.near
  let text=data.buildings+' lots · '+pack.triangles.toLocaleString('en-US')+' triangles · '+(pack.bytes/1e6).toFixed(2)+' MB'
  if(hero && ['floor','section','inside','walk'].includes(settings().mode)){
    text=settings().mode==='floor'?hero.rooms.filter(r=>r.level==='F'+el('floor').value).map(r=>r.name).join(' · ')
      :hero.levels.length+' storeys · '+hero.leaves+' doors · '+hero.rooms.length+' spaces'
  }
  el('status').textContent=text
  invalidate()
}
function pose(){
  const {eye,aim,fov,mode}=settings()
  const floor=Number(el('floor').value)
  const cut=['section','floor','rear'].includes(mode)
  const walk=mode==='walk'
  const road=mode==='road'
  el('detail').hidden=!far || cut || inside()
  if(el('detail').hidden) el('detail').value='near'
  el('floor').hidden=mode!=='floor'
  el('walkLabel').hidden=!walk&&!road
  el('doorLabel').hidden=!hero||walk||el('detail').value==='far'
  el('title').textContent=el('view').value==='Street'?(data.quay?'Harbour Reach':data.kit==='georgian'?'Georgian terrace':data.family==='harbour'?'Canal houses':data.family==='timber'?'Timber shop row':'Market Street'):el('view').value
  document.body.classList.toggle('compact',inside()||road)
  for (const [obj,name] of nodes) {
    const local=hero && name.startsWith(hero.id+'.')
    const part=name.split('.')[2]
    obj.visible=(!cut || local)
      && (mode!=='section'||(!name.includes('.Roof.') && !['Parties','LiningSides'].includes(part) && !name.endsWith('.F'+(hero.levels.length-1)+'.Lamps')))
      && (mode!=='floor'||(name.includes('.F'+floor+'.') && !(camera.aspect<.87?['Lamps','Sconce']:['Parties','LiningSides','Lamps','Sconce']).includes(part)))
  }
  camera.position.copy(eye)
  controls.target.copy(aim)
  if (mode==='floor'){
    camera.position.y+=hero.levels[floor]
    controls.target.y+=hero.levels[floor]
  }
  const progress=Number(el('walk').value)/1000
  if(walk){
    const {position,target}=guidedPose(route,progress)
    camera.position.copy(position)
    controls.target.copy(target)
    el('door').value=90
  }else if(road){
    const delta=progress*(district?38:-length*.55)
    camera.position.x+=delta
    controls.target.x+=delta
  }
  const overview=(data.family==='harbour'&&!data.quay&&el('view').value==='Street')||mode==='map'||cut||['Elevation','Rooftops','Roofline'].includes(el('view').value)
  const portrait=mode==='floor'&&camera.aspect<.87
  if(portrait){
    const [eye,aim]=portraitPlan(hero,camera.aspect,floor)
    camera.position.copy(vec(...eye))
    controls.target.copy(vec(...aim))
    camera.position.x+=hero.x
    controls.target.x+=hero.x
  }else if(overview && camera.aspect<1.53){
    const zoom=1.53/camera.aspect
    // Pushing a street-level camera backwards on a phone puts it outside the set.
    // Only the overviews need to keep the whole scene in the frame.
    camera.position.sub(controls.target).multiplyScalar(zoom).add(controls.target)
  }
  mirror?.active(mode==='inside'&&el('view').value===hero.rooms[0].name || walk&&camera.position.y<3)
  camera.fov=portrait?48:fov+(!overview && camera.aspect<1 ? (1-camera.aspect)*Math.min(24,fov*.5) : 0)
  camera.updateProjectionMatrix()
  controls.update()
  sunlight()
  switchDetail()
  swing()
}
const parse=id=>new Promise((resolve,reject)=>{
  const raw=atob(el(id).textContent.trim())
  const bytes=new Uint8Array(raw.length)
  for(let i=0;i<bytes.length;i++) bytes[i]=raw.charCodeAt(i)
  el(id).textContent=''
  new GLTFLoader().parse(bytes.buffer,'',({scene})=>resolve(scene),reject)
})
async function start(){
  near=await parse('model')
  if(data.far) far=await parse('far')
  for (const root of [near,far].filter(Boolean)){
    scene.add(root)
    root.traverse(obj=>{
      if(obj.userData.swing_degrees) leaves.push(obj)
      if(obj.isMesh){
        obj.castShadow=obj.material.name!=='Glazing'
        obj.receiveShadow=true
      }
    })
  }
  for(const home of heroes){
    const count=leaves.filter(o=>(o.userData.name||o.name).startsWith(home.id+'.')).length
    if(count!==home.leaves) throw Error('Door pivots did not survive import for '+home.id)
  }
  if(data.family==='harbour' && !data.quay && !district){
    // Photograph-derived fronts may be taller than a short row is wide.
    const top=new T.Box3().setFromObject(near).max.y
    const radius=Math.max(d,2.1*top)
    declare('Street',[middle+radius*.625,-radius*1.04,top*.639],[middle+.086*d,2.71,top*.451],35)
    declare('Elevation',[middle,-Math.max(d*1.41,top*2.52),top*.48],[middle,0,top*.48],30)
    declare('Rooftops',[middle-d*.29,-d*.945,top+18.5],[middle,5,top*.46],40)
  }
  if(data.quay)waterfront=harbour({data,near,renderer,scene,sun,ambient,camera,draw,refresh:invalidate})
  near.children.forEach(o=>nodes.push([o,o.userData.name||o.name]))
  for(const home of heroes){
    if(!nodes.some(([,n])=>n.startsWith(home.id+'.'))) throw Error('Missing lot identifiers')
    el('lot').add(new Option(home.id+' · '+home.rooms[0].name,home.id))
  }
  el('lot').hidden=heroes.length<2
  cameras()
  el('lot').onchange=()=>{
    const old=el('view').value
    const floor=Number(el('floor').value)
    const work=old===hero.rooms[4].name
    hero=heroes.find(h=>h.id===el('lot').value)
    currentSwing=undefined
    cameras()
    el('view').value=work?hero.rooms[4].name:!exteriorViews.includes(old)&&addresses[old]?old:hero.rooms[0].name
    el('floor').value=Math.min(floor,hero.levels.length-1)
    el('view').onchange()
  }
  el('panel').disabled=false
  el('view').onchange=()=>{
    el('walk').value=0
    el('door').value=['floor','section'].includes(settings().mode)?90:0
    pose()
  }
  el('floor').onchange=pose
  el('detail').onchange=()=>{el('doorLabel').hidden=!hero||el('detail').value==='far';switchDetail()}
  el('door').oninput=swing
  el('sun').oninput=()=>{sunlight();invalidate()}
  el('walk').oninput=pose
  el('reset').onclick=()=>{waterfront?.reset();el('detail').value='near';el('sun').value=43;el('view').onchange()}
  window.addEventListener('resize',()=>{resize();pose()})
  if(heroes.some(h=>h.id===location.hash.slice(1))){
    el('lot').value=location.hash.slice(1)
    el('lot').onchange()
  }else pose()
  controls.addEventListener('change',draw)
}
start().catch(e=>{el('status').textContent=e.message;console.error(e)})
