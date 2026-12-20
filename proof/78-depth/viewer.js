import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'

const el = id => document.getElementById(id)
const query = new URLSearchParams(location.search)
const state = await fetch('/state.json').then(r => r.json())
const vector = xyz => new T.Vector3(...xyz)
const clamp = (v,lo,hi) => Math.min(hi,Math.max(lo,v))
const pct = n => (100*n).toFixed(1)+'%'
const mm = n => n == null ? 'Missing' : n.toFixed(2)+' mm'
const pretty = n => n.toLocaleString('en-US')
const titles = {depth:'Absolute depth',local:'Local relief',fine:'Fine relief'}
const regions = {
  bridge:'Bridge',tip:'Tip',wings:'Nasal wings',nostrils:'Nostrils',
  lidA:'Lid A',lidB:'Lid B',lips:'Lips',earA:'Ear A',earB:'Ear B',jaw:'Jaw',
  underside:'Under jaw',crown:'Crown',nape:'Nape',forehead:'Forehead',
  cheeks:'Cheeks',upperNeck:'Upper neck'
}
const poses = {Rest:[0,0,0],Left:[-46,0,0],Right:[46,0,0],Nod:[0,24,0],Up:[0,-25,0],Tilt:[0,0,18]}
const options = Object.keys(poses).flatMap(k=>k==='Rest'?[k]:[k+' 50%',k])
const sequence = ['Rest','Left','Rest','Right','Rest','Up','Rest','Nod','Rest','Tilt','Rest']
const canvas = document.querySelector('canvas')
const scene = new T.Scene()
const renderer = new T.WebGLRenderer({canvas,antialias:true,alpha:true,powerPreference:'low-power'})
const camera = new T.OrthographicCamera(-1,1,1,-1,.005,4)
const root = new T.Group()
const ambient = new T.HemisphereLight(0xfffcf8,0xc0c9d8,1.0)
const keyLight = new T.DirectionalLight(0xfff4e3,1.95)
const fill = new T.DirectionalLight(0xe4efff,.64)
const rim = new T.DirectionalLight(0xf6fff6,1.12)
const clay = new T.MeshStandardMaterial({color:0xc2b7a9,roughness:.83,metalness:0,side:T.DoubleSide})
const wire = new T.MeshBasicMaterial({color:0x9fe5cd,wireframe:true})
camera.add(ambient,keyLight,fill,rim)
for (const light of [keyLight,fill,rim]) camera.add(light.target)
scene.add(camera,root)
const loader = new GLTFLoader()
const pose = el('pose'), light = el('light'), build = el('build'), evidence = el('target')
const matrix = el('stage')
let person = Object.hasOwn(state,query.get('person')) ? query.get('person') : Object.keys(state)[0]
let target = query.get('target')==='direct' ? 'direct':'saved'
let method = query.get('build') || (target==='saved'?'legacy':'direct-checked')
let key = query.get('view') || 'front'
let mode = ['depth','local','fine'].includes(query.get('mode')) ? query.get('mode') : 'clay'
let region = query.get('region') || 'bridge'
let zoom = false, playing = false, userMoved = false, request = 0, ready = false
let model, currentPath, skin, eyes, neck, head, controls, timer, start
const data = () => state[person]
const pack = () => data().targets[target]
const shot = () => pack().views.find(v=>v.key===key)
const band = () => mode==='clay'?'depth':mode
const faceView = () => key==='front' || key==='atlasFront'
const active = () => shot().methods[method]
const status = () => data().builds[method]
const pressed = (node,on) => node.setAttribute('aria-pressed',String(on))
const button = (text,click) => {
  const b = document.createElement('button')
  b.type = 'button'
  b.textContent = text
  b.addEventListener('click',click)
  return b
}
const option = (parent,value,label) => {
  const opt = new Option(label,value)
  parent.append(opt)
}
const message = err => {
  el('waiting').hidden = true
  el('error').hidden = false
  el('error').textContent = String(err)
  ready = false
}
function replaceUrl() {
  const link = new URL(location.href)
  for(const [k,value] of Object.entries({person,target,build:method,view:key,mode,region})) {
    link.searchParams.set(k,value)
  }
  history.replaceState(null,'',link)
}

function selector() {
  const available = pack().methods
  if(!available.includes(method)) method = target==='saved' ? 'legacy' :
    available.includes('direct-checked') ? 'direct-checked' : 'direct'
  build.replaceChildren()
  evidence.replaceChildren()
  for (const [k,v] of Object.entries(data().targets)) option(evidence,k,v.label)
  evidence.value = target
  for (const [title,show] of [
    ['Validated baseline',r=>r.validated],
    ['Experimental · eye clearance checked',r=>r.clearance],
    ['Experimental · original fits',r=>!r.validated && !r.clearance]
  ]) {
    const group = document.createElement('optgroup')
    group.label = title
    for(const k of available) {
      const row = data().builds[k]
      if(show(row)) option(group,k,row.label+(row.clearance?' · Checked':''))
    }
    if(group.children.length) build.append(group)
  }
  build.value = method
  const views = el('views')
  views.replaceChildren()
  if(!shot()) key = pack().views[0].key
  for(const view of pack().views) {
    const b = button(view.short,()=>selectView(view.key))
    b.dataset.key = view.key
    b.title = view.title+(view.restricted?' · Geometry only':'')
    const img = document.createElement('img')
    img.src = view.reference
    img.alt = ''
    img.draggable = false
    b.prepend(img)
    views.append(b)
  }
  for(const b of el('people').children) pressed(b,b.dataset.person===person)
}

function updateRegion() {
  const r = active().sections[region]?.[band()]
  el('regionReadout').textContent = r
    ? pct(r.within)+' within · '+mm(r.median)+' median · '+pretty(r.valid)+' pixels'
    : 'No visible reference support'
}

function statistics() {
  const view = shot(), k = band(), s = active()[k]
  const [,,,yaw,pitch] = view.pose
  el('camera').textContent = view.title
  el('angles').textContent = 'Az '+(-yaw).toFixed(1)+'°   ·   El '+pitch.toFixed(1)+'°   ·   '+view.camera.scale.toFixed(1)+' px/mm'
  el('band').textContent = titles[k]
  el('frameNumber').textContent = String(pack().views.indexOf(view)+1).padStart(2,'0')+' / '+pack().views.length
  el('within').textContent = pct(s.within)
  el('limit').textContent = '±'+s.tolerance.toFixed(3)+' mm'
  el('meter').style.width = pct(s.within)
  const rows = [
    ['Median error',mm(s.median)],['95th percentile',mm(s.p95)],
    ['Coverage',pct(s.coverage)],['Valid pixels',pretty(s.valid)],
    ['Largest signed patch',pretty(Math.max(s.nearPatch,s.farPatch))+' px']
  ]
  if(view.unavailable) rows.push(['Source missing',pretty(view.unavailable)])
  const dl = el('numbers')
  dl.replaceChildren()
  for(const [name,value] of rows){
    const row = document.createElement('div')
    const term = document.createElement('dt'), val = document.createElement('dd')
    term.textContent = name
    val.textContent = value
    row.append(term,val)
    dl.append(row)
  }
  el('missing').hidden = s.p95!=null
  el('missing').textContent = 'Missing rays reach the tail. Covered p95 is '+mm(s.coveredP95)+'.'
  const list = el('mainviews')
  list.replaceChildren()
  let passed = 0
  for(const id of pack().primary){
    const v = pack().views.find(c=>c.key===id)
    const b = button(v.short,()=>selectView(id))
    const row = v.methods[method]
    const score = row[k].within
    if(!v.unavailable && ['depth','local','fine'].every(b=>row[b].within===1)) passed++
    pressed(b,id===key)
    const track = document.createElement('span'), fill = document.createElement('span')
    track.className = 'track'
    fill.style.width = pct(score)
    track.append(fill)
    const value = document.createElement('b')
    value.textContent = pct(score)
    b.append(track,value)
    list.append(b)
  }
  el('gate').textContent = passed+' of 4 pass every pixel in all bands'
  const select = el('region')
  select.replaceChildren()
  const areas = active().sections
  if(!Object.hasOwn(areas,region)) region = Object.keys(areas)[0]
  for(const [k,name] of Object.entries(regions)) if(areas[k]) option(select,k,name)
  select.value = region
  updateRegion()
  el('stamp').textContent = 'GLB   '+status().sha256.slice(0,14)+'   /   '+view.size.join(' × ')+' px'
}

function lighting(){
  const preset = light.value
  const rake = preset==='Raking', even = preset==='Even'
  keyLight.position.set(rake ? -.97 : -.63,rake ? .28 : .70,rake ? .16 : .64)
  fill.position.set(.9,.35,.55)
  rim.position.set(.65,.5,-.82)
  ambient.intensity = even ? 2.0 : rake ? .67 : .9
  keyLight.intensity = even ? 1.04 : rake ? 2.9 : 2.16
  rim.intensity = even ? .45 : 1.13
  fill.intensity = even ? .36 : rake ? .24 : .56
  if(skin) skin.material = eyes.material = preset==='Wireframe'?wire:clay
  draw()
}

function draw() {
  if(model && mode==='clay' && canvas.width>0 && canvas.height>0) renderer.render(scene,camera)
}

function project() {
  const view = shot(), [w,h] = view.size
  const {R,scale,offset} = view.camera
  const right = vector(R[0]), up = vector(R[1]), forward = vector(R[2])
  const shift = zoom && faceView() ? 1.95 : 1
  const pivot = vector([0,-.29*pack().span,0])
  const pixel = shift===1 ? [(w-1)/2,(h-1)/2] :
    [scale*pivot.dot(right)+offset[0],-scale*pivot.dot(up)+offset[1]]
  const targetPoint = right.clone().multiplyScalar((pixel[0]-offset[0])/scale)
    .addScaledVector(up,(offset[1]-pixel[1])/scale).addScaledVector(forward,-offset[2]).multiplyScalar(.001)
  for(const node of [el('photo'),el('render'),el('errorMap')]){
    const f = shift*Math.min(node.clientWidth/w,node.clientHeight/h)
    const dx = f*((w-1)/2-pixel[0]), dy = f*((h-1)/2-pixel[1])
    node.style.transform = 'translate('+dx+'px,'+dy+'px) scale('+shift+')'
  }
  if(mode!=='clay') return
  const W = canvas.clientWidth, H = canvas.clientHeight
  if(!W || !H) return
  renderer.setPixelRatio(clamp(window.devicePixelRatio || 1,1,2))
  renderer.setSize(W,H,false)
  const height = Math.max(h,w*H/W)/(scale*1000*shift), width = height*W/H
  camera.left = -width/2
  camera.right = width/2
  camera.top = height/2
  camera.bottom = -height/2
  camera.zoom = 1
  camera.up.copy(up)
  camera.position.copy(targetPoint).addScaledVector(forward,.7)
  camera.lookAt(targetPoint)
  camera.updateProjectionMatrix()
  camera.updateMatrixWorld()
  controls?.dispose()
  controls = new OrbitControls(camera,canvas)
  controls.enablePan = false
  controls.minZoom = .65
  controls.maxZoom = 6
  controls.rotateSpeed = .52
  controls.zoomSpeed = .72
  controls.target.copy(targetPoint)
  controls.update()
  controls.addEventListener('change',()=>{
    userMoved = true
    orientation()
    draw()
  })
  userMoved = false
  orientation()
  draw()
}

function orientation(){
  el('orientation').textContent = userMoved ? 'Free orbit · Reset to match' :
    (playing || pose.value!=='Rest') ? 'Posed rig · Metrics use rest':'Drag to orbit · Scroll to zoom'
}

function setPose(degrees){
  if(!head) return
  for(const [bone,amount] of [[head,.62],[neck,.38]]){
    const [y,x,z] = degrees.map(v=>v*amount*Math.PI/180)
    bone.rotation.set(x,y,z,'YXZ')
  }
  model.updateMatrixWorld(true)
  orientation()
  draw()
}

function poseValue() {
  const [p,half] = pose.value.split(' ')
  setPose(poses[p].map(a=>a*(half ? .5 : 1)))
}
function anglesAt(elapsed){
  // The frame timestamp can precede a click handler in the same frame.
  const p = (Math.max(0,elapsed)/1250)%(sequence.length-1)
  const i = Math.floor(p), alpha = .5-.5*Math.cos((p-i)*Math.PI)
  const from = poses[sequence[i]], to = poses[sequence[i+1]]
  return from.map((q,j)=>q+alpha*(to[j]-q))
}
function playback(t){
  if(!playing) return
  start ??= t
  setPose(anglesAt(t-start))
  timer = requestAnimationFrame(playback)
}
function play(on){
  playing = on
  pressed(el('play'),on)
  el('play').innerHTML = on ? '<span aria-hidden="true">Ⅱ</span> Pause':'<span aria-hidden="true">▶</span> Play'
  cancelAnimationFrame(timer)
  if(on){
    pose.value = 'Rest'
    start = null
    timer = requestAnimationFrame(playback)
  } else poseValue()
}

function release(obj){
  obj?.traverse(item=>{
    if(item.isMesh){
      item.geometry.dispose()
      if(item.material!==clay && item.material!==wire) item.material.dispose()
      item.skeleton?.dispose()
    }
  })
}
async function load(id){
  const path = status().url+'#'+pack().cut
  if(path===currentPath && model) return
  const get = async url=>{
    const response = await fetch(url)
    if(!response.ok) throw Error('Unavailable study asset '+url)
    return response.arrayBuffer()
  }
  const [buffer,cut] = await Promise.all([get(status().url),get(pack().cut)])
  if(id!==request) return
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256',buffer))
  if(Array.from(digest,x=>x.toString(16).padStart(2,'0')).join('')!==status().sha256) throw Error('Unexpected mesh digest')
  const bundle = await loader.parseAsync(buffer,'/')
  if(id!==request){release(bundle.scene);return}
  if(model) {
    root.remove(model)
    release(model)
  }
  skin = eyes = head = neck = null
  model = bundle.scene
  model.traverse(o=>{
    if(o.isMesh){
      if(o.name==='Skin') skin = o
      else if(o.name==='Eyes') eyes = o
      else o.visible = false
      o.frustumCulled = false
    }
    if(o.isBone && o.name==='Head') head = o
    if(o.isBone && o.name==='Neck') neck = o
  })
  if(!skin || !eyes || !head || !neck) throw Error('Incomplete portable rig')
  const index = new Uint32Array(cut)
  if(index.length!==pack().triangles*3 || index.some(i=>i>=skin.geometry.attributes.position.count))
    throw Error('Different head cut')
  skin.geometry.setIndex(new T.BufferAttribute(index,1))
  root.add(model)
  currentPath = path
  lighting()
  poseValue()
}
function selectView(next) {
  key = next
  if(!faceView()) zoom = false
  pose.value = 'Rest'
  play(false)
  refresh()
}
function sources(){
  const view = shot(), live = mode==='clay'
  canvas.hidden = !live
  el('model').classList.toggle('live',live)
  matrix.classList.toggle('maps',!live)
  for(const node of ['reset','orbit']) el(node).hidden = !live
  for(const node of ['render','errorMap','difference','legend']) el(node).hidden = live
  el('zoom').hidden = !faceView()
  pressed(el('zoom'),zoom)
  el('zoom').textContent = zoom ? 'Full view':'Inspect face'
  el('status').textContent = status().validated ? 'Validated':'Experimental'
  el('status').classList.toggle('valid',status().validated)
  el('sourceLabel').textContent = live ? (view.restricted ? 'Geometry only':view.title==='Portrait'?'Portrait':'Reference'):'Measured depth'
  el('modelLabel').textContent = live ? 'Clay · GLB':'Rendered depth'
  el('errorLabel').textContent = mode==='depth' ? 'Signed error':titles[mode]+' error'
  el('note').textContent = live ? 'Scores use the neutral GLB on fixed rays. Missing hits fail.' :
    'Warm is closer. Colours saturate at three limits. Missing samples fail.'
  const previews = [[el('photo'),live?view.reference:view.measured]]
  if(!live){
    previews.push([el('render'),active().base+'rendered.jpg'],[el('errorMap'),active().base+mode+'.jpg'])
  }
  return Promise.all(previews.map(([img,src])=>{
    if(img.getAttribute('src')!==src) img.src = src
    return img.decode()
  }))
}
async function refresh(){
  const id = ++request
  try {
    ready = false
    el('error').hidden = true
    if(mode!=='clay' && playing) play(false)
    el('waiting').hidden = false
    for(const b of el('modes').children) pressed(b,b.dataset.mode===mode)
    for(const b of el('views').children) {
      pressed(b,b.dataset.key===key)
      if(b.dataset.key===key){
        const nav = el('views')
        if(b.offsetLeft<nav.scrollLeft || b.offsetLeft+b.offsetWidth>nav.scrollLeft+nav.clientWidth)
          nav.scrollLeft = b.offsetLeft-nav.offsetLeft-(nav.clientWidth-b.offsetWidth)*.5
      }
    }
    statistics()
    replaceUrl()
    await Promise.all([sources(),mode==='clay'?load(id):null])
    if(id!==request) return
    project()
    el('waiting').hidden = true
    ready = true
  } catch(e) { if(id===request) message(e) }
}
function reset(){
  pose.value = 'Rest'
  play(false)
  zoom = false
  refresh()
}
for(const [id,p] of Object.entries(state)) {
  const b = button(p.title,()=>{
    person = id
    selector()
    reset()
  })
  b.dataset.person = id
  el('people').append(b)
}
for(const b of el('modes').children) b.onclick = ()=>{mode=b.dataset.mode;refresh()}
for(const name of options) option(pose,name,name)
evidence.onchange = ()=>{
  if(key==='atlasFront') key = 'front'
  target = evidence.value
  selector()
  reset()
}
build.onchange = ()=>{method=build.value;refresh()}
light.onchange = lighting
pose.onchange = ()=>{play(false)}
el('region').onchange = e=>{region=e.target.value;updateRegion();replaceUrl()}
el('play').onclick = ()=>play(!playing)
el('reset').onclick = reset
el('zoom').onclick = ()=>{zoom=!zoom;refresh()}
document.addEventListener('keydown',e=>{
  if(e.target.matches('select,input') || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
  if(e.key==='Escape') reset()
  if(e.key==='ArrowLeft' || e.key==='ArrowRight'){
    const list = pack().views, d = e.key==='ArrowLeft' ? -1 : 1
    selectView(list[(list.indexOf(shot())+d+list.length)%list.length].key)
    e.preventDefault()
  }
})
new ResizeObserver(()=>{if(ready) project()}).observe(matrix)
if(query.has('test')){
  window.review = {
    anglesAt,
    get ready(){return ready},
    get state(){return {person,target,method,key,mode,region,playing,zoom,userMoved,pose:pose.value,triangles:skin?.geometry.index.count/3}},
    get check(){
      const [x,y,z] = [0,-19,20]
      const point = vector([x,y,z]).multiplyScalar(.001).project(camera)
      return [point.x,point.y]
    }
  }
}
selector()
await refresh()
