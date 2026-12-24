import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'

const el = key => document.getElementById(key)
const radians = THREE.MathUtils.degToRad
const pressed = (key, value) => el(key).setAttribute('aria-pressed',String(value))
const scene = new THREE.Scene()
const camera = new THREE.PerspectiveCamera(23,1,.005,35)
const fitted = new THREE.PerspectiveCamera()
let calibrated=false
const renderer = new THREE.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true})
renderer.setPixelRatio(Math.min(2,window.devicePixelRatio))
renderer.toneMapping=THREE.ACESFilmicToneMapping
renderer.toneMappingExposure=1.03
el('view').append(renderer.domElement)
const controls = new OrbitControls(camera,renderer.domElement)
controls.minDistance=.095
controls.maxDistance=8
controls.autoRotateSpeed=1.85
const sky=new THREE.HemisphereLight(0xf3f7ff,0xdac6ba,1.08)
const lamp=new THREE.DirectionalLight(0xfff0de,2.7)
const rim=new THREE.DirectionalLight(0xcfdffc,2.5)
const fill=new THREE.DirectionalLight(0xdce9ff,.61)
rim.position.set(1.7,1.8,-2.9)
fill.position.set(2,.2,2)
scene.add(sky,lamp,rim,fill)
const view = el('view')
let mixer, duration=6, time=0, angle=-38, rotate=false, sweep=false, play=false, reference=false
let focus='whole'
let yaw=-22, pitch=4
let config
let dirty=true
const mats=new Set()
const preset={
  whole:[0,.853,.03,1.94],
  bust:[0,1.58,.075,.321],
  palm:[.401,.812,.062,.293],
  legs:[0,.44,.038,1.035]
}
const angles={free:[-22,4],front:[0,0],left45:[45,0],left:[90,0],left135:[135,0],rear:[180,0],right135:[-135,0],right:[-90,0],right45:[-45,0],high:[45,35],low:[-135,-35]}
function resize(){
  const w=Math.max(view.clientWidth,1),h=Math.max(view.clientHeight,1)
  renderer.setSize(w,h,false)
  camera.aspect=w/h
  camera.updateProjectionMatrix()
  dirty=true
}
function matchCamera(){
  const key=el('angle').value
  const sensor=config?.sensors?.[key]
  const coeff=config?.views[key]
  const ok=reference && !!sensor && !!coeff && focus==='whole' && !rotate && !play && time===0
  calibrated=ok
  if(!ok)return
  const [x,y,scale,az,elv,roll,inv]=coeff
  const [w,h]=sensor.shape
  const [cx,cy]=sensor.origin
  const [W,H]=[view.clientWidth,view.clientHeight]
  const fit=Math.min(W/w,H/h)
  const ox=2*fit/W*(cx+.5+x/sensor.pitch-w/2)
  const oy=-2*fit/H*(cy+.5-y/sensor.pitch-h/2)
  const f=scale*fit/sensor.pitch
  const z=Math.max(.0001,inv)
  fitted.quaternion.setFromEuler(new THREE.Euler(-radians(elv),radians(az),-radians(roll),'YXZ'))
  fitted.position.set(0,0,1/z).applyQuaternion(fitted.quaternion)
  fitted.position.y+=sensor.height/2
  fitted.aspect=W/H
  fitted.near=Math.max(.01,1/z-2.0)
  fitted.far=1/z+2.0
  fitted.fov=2*Math.atan(H*z/(2*f))*180/Math.PI
  fitted.updateProjectionMatrix()
  fitted.projectionMatrix.elements[8]=-ox
  fitted.projectionMatrix.elements[9]=-oy
  fitted.projectionMatrixInverse.copy(fitted.projectionMatrix).invert()
  dirty=true
}
function frame(){
  resize()
  const [x,y,z,span]=preset[focus]
  const distance=span/(2*Math.tan(radians(camera.fov*.5)))*Math.max(1,(focus==='whole'?.63:.9)/camera.aspect)
  controls.target.set(x,y,z)
  camera.position.setFromSphericalCoords(distance,radians(90-pitch),radians(yaw)).add(controls.target)
  controls.update()
  matchCamera()
  dirty=true
}
function pose(t){
  time=t
  if(t>0)calibrated=false
  else if(reference)matchCamera()
  if(mixer)mixer.setTime(time)
  el('frame').value=time
  el('time').textContent=time.toFixed(2)+' s'
  dirty=true
}
function playing(on){
  play=on
  pressed('play',play)
  el('play').textContent=play?'Ⅱ Pause':'▶ Play'
}
function selectView(key){
  el('angle').value=key
  const p=config?.views[key]
  ;[yaw,pitch]=p?[p[3],p[4]]:angles[key]
  el('ref').querySelector('img').src='/target/'+(key==='free'?'front':key)+'.png'
  frame()
}
function part(name){
  focus=name
  for(const item of document.querySelectorAll('[data-part]'))pressed(item.id,item.id===name)
  frame()
}
function side(on){
  reference=on
  el('ref').hidden=!reference
  pressed('side',reference)
  if(reference){
    playing(false)
    pose(0)
    part('whole')
    selectView(el('angle').value==='free'?'front':el('angle').value)
  }
  frame()
}
function draw(){
  const meridian=angle*Math.PI/180
  lamp.position.set(Math.sin(meridian)*2.5,1.58,Math.cos(meridian)*2.5)
  renderer.render(scene,calibrated?fitted:camera)
  dirty=false
}
el('angle').onchange=e=>selectView(e.target.value)
for(const name of Object.keys(preset))el(name).onclick=()=>part(name)
el('play').onclick=()=>playing(!play)
el('frame').oninput=e=>{playing(false);pose(Number(e.target.value))}
for(const [id,t] of [['bind',0],['lift',1.8],['bend',4.05]]){
  el(id).onclick=()=>{playing(false);pose(t)}
}
el('side').onclick=()=>side(!reference)
el('light').oninput=e=>{angle=Number(e.target.value);sweep=false;pressed('sweep',false);dirty=true}
el('orbit').onclick=()=>{calibrated=false;rotate=!rotate;controls.autoRotate=rotate;pressed('orbit',rotate)}
el('sweep').onclick=()=>{sweep=!sweep;pressed('sweep',sweep)}
el('wire').onclick=()=>{
  const value=el('wire').getAttribute('aria-pressed')!=='true'
  pressed('wire',value)
  for(const m of mats)m.wireframe=value
  dirty=true
}
controls.addEventListener('change',()=>dirty=true)
controls.addEventListener('start',()=>{calibrated=false;rotate=false;controls.autoRotate=false;pressed('orbit',false)})
new ResizeObserver(()=>{resize();if(reference)matchCamera()}).observe(view)
const params=new URLSearchParams(location.search)
let last=0
function animate(now){
  const dt=Math.max(0,Math.min(.10,(now-last)/1000))
  last=now
  if(play)pose((time+dt)%duration)
  if(rotate)controls.update(dt)
  if(sweep){
    angle=Math.sin(now*.00105)*82
    el('light').value=angle
    dirty=true
  }
  if(dirty)draw()
  requestAnimationFrame(animate)
}
async function start(){
  config=await (await fetch('/active.json')).json()
  const stem=config.stem || 'Orla-E'
  if(!/^[A-Za-z][A-Za-z0-9_-]{0,60}$/.test(stem)) throw Error('Invalid asset')
  const download='/'+stem+'.glb'
  if(stem!=='Orla-E'){
    document.querySelector('h1').textContent=stem
    document.title=stem+' · Thrum sculpt study'
  }
  document.querySelector('nav a[download]').href=download
  const gltf=await new GLTFLoader().loadAsync(download+'?v='+config.glb,p=>{
    if(p.total)el('status').textContent='Loading '+stem+'   '+Math.round(p.loaded/p.total*100)+'%'
  })
  let tris=0
  gltf.scene.traverse(o=>{
    if(!o.isMesh)return
    o.frustumCulled=false
    tris+=(o.geometry.index?.count||o.geometry.attributes.position.count)/3
    for(const m of [].concat(o.material)){
      if(m.name==='Clay')m.color.setRGB(.524,.50,.46)
      m.metalness=0
      m.roughness=.69
      mats.add(m)
    }
  })
  scene.add(gltf.scene)
  if(gltf.animations.length!==1)throw Error('Missing unified animation')
  const clip=gltf.animations[0]
  duration=clip.duration
  mixer=new THREE.AnimationMixer(gltf.scene)
  mixer.clipAction(clip).play()
  el('frame').max=duration
  el('facts').textContent=tris.toLocaleString('en-US')+' triangles · '+config.bones+' bones · '+config.keys+' morphs · Local study'
  el('status').hidden=true
  selectView(Object.hasOwn(angles,params.get('view'))?params.get('view'):'free')
  if(params.has('compare'))side(true)
  if(Object.hasOwn(preset,params.get('part')))part(params.get('part'))
  pose(Math.max(0,Math.min(duration,Number(params.get('t'))||0)))
  if(params.has('play'))playing(true)
  if(params.has('orbit'))el('orbit').click()
  if(params.has('light'))el('sweep').click()
  draw()
  window.sculptReview={
    tag:config.glb,
    inspect(t,y,p,l,zone='whole'){
      playing(false)
      rotate=sweep=controls.autoRotate=false
      yaw=y
      pitch=p
      angle=l
      part(zone)
      pose(t)
      draw()
    },
    readback(samples=0){
      const vertices={}
      const bones={}
      const weights={}
      gltf.scene.traverse(o=>{
        if(o.isBone)bones[o.name]=o.getWorldPosition(new THREE.Vector3()).toArray()
        if(o.isMesh&&samples) {
          const points=[]
          const v=new THREE.Vector3()
          for(let i=0;i<o.geometry.attributes.position.count;i+=Math.max(1,Math.ceil(o.geometry.attributes.position.count/samples))){
            points.push(o.getVertexPosition(i,v).applyMatrix4(o.matrixWorld).toArray())
          }
          vertices[o.name]=points
        }
        if(o.morphTargetInfluences?.length>=52){
          for(const [k,i] of Object.entries(o.morphTargetDictionary))weights[k]=o.morphTargetInfluences[i]
        }
      })
      return {time,weights,bones,tris,vertices}
    }
  }
  requestAnimationFrame(animate)
}
start().catch(e=>{el('status').hidden=false;el('status').textContent='Could not load the local study. '+e.message;console.error(e)})
