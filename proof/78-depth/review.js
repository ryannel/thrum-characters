import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'

const el = id => document.getElementById(id)
const query = new URLSearchParams(location.search)
const archive = query.has('experiments')
el('archive').hidden = !archive
document.body.classList.toggle('archive',archive)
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
const latest = () => state[person].targets[target].current
let method = query.get('build') || latest()
if(!archive && method==='ten-mutual' && target==='saved') method=latest()
let key = query.get('view') || 'front'
let mode = ['depth','normal','local','fine','error'].includes(query.get('mode')) ? query.get('mode') : 'clay'
let ref = ['depth','normal','raw'].includes(query.get('ref')) ? query.get('ref') : 'photo'
let wiping = query.get('wipe')==='1'
let savedTarget = target
let poseTools = archive
let metrics = archive || ['local','fine','error'].includes(mode)
const isLive = () => mode==='clay'||mode==='normal'
const isError = () => ['error','local','fine'].includes(mode)
const reference = () => ref==='photo'&&shot().restricted?'depth':ref
const directions = {value:new T.Vector3(-1,1,1)}
const normalMaterial = new T.MeshNormalMaterial({side:T.DoubleSide})
normalMaterial.onBeforeCompile = shader=>{
  shader.uniforms.signs = directions
  shader.fragmentShader = 'uniform vec3 signs;\n'+shader.fragmentShader.replace('normalize( normal ) * 0.5','normalize( normal ) * signs * 0.5')
}
let region = query.get('region') || 'bridge'
let zoom = query.get('zoom')==='1', playing = false, userMoved = false, request = 0, ready = false
let model, currentPath, skin, eyes, neck, head, controls, timer, start
const data = () => state[person]
const pack = () => data().targets[target]
const shot = () => pack().views.find(v=>v.key===key)
const band = () => ['local','fine'].includes(mode)?mode:'depth'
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
  for(const [k,value] of Object.entries({person,target,build:method,view:key,mode,ref,region,zoom:Number(zoom),wipe:Number(wiping)})) {
    link.searchParams.set(k,value)
  }
  history.replaceState(null,'',link)
}

function selector() {
  const available = pack().methods
  if(!available.includes(method)) method = latest()
  build.replaceChildren()
  evidence.replaceChildren()
  for(const [k,v] of Object.entries(data().targets)) option(evidence,k,k==='saved'?'Original captures':'New captures')
  evidence.value = target
  option(build,latest(),'Current · '+pack().description)
  for(const [title,show] of [
    ['Baseline',r=>r.validated],
    ['Experiments · rig checked',r=>r.clearance],
    ['Earlier trials',r=>!r.validated && !r.clearance]
  ]) {
    const group = document.createElement('optgroup')
    group.label = title
    for(const k of available) {
      const row = data().builds[k]
      if(k!==latest() && show(row)) option(group,k,row.label.replace(/ · (Saved|New sheet)$/,'')+(row.clearance?' · Checked':''))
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
  const current = method===latest()
  const old = method==='legacy'
  pressed(el('now'),current)
  pressed(el('baseline'),old)
  const info = pack().status[method]
  el('viewTitle').textContent = view.title==='Portrait'?'Portrait':view.title
  el('update').textContent = old?'The sculpt before this round of changes.':
      !current?'Viewing a saved version.':pack().summary || 'In progress · The nose still projects too far.'
  el('measurementNote').textContent=info||''
  el('caption').textContent = view.restricted?'The colour image failed review. Depth and normals are available.':
    (view.title==='Portrait'?'Your source portrait':'Generated view')+' and sculpt share the same camera.'
  document.querySelector('aside').hidden=!metrics
  el('showError').hidden=!metrics
  el('details').setAttribute('aria-expanded',String(metrics))
  el('details').textContent=metrics?'Hide measurements':'Measurements'
  el('stamp').hidden=!metrics
  if(active().normal!=null) el('angles').textContent += '  ·  Normal error '+active().normal.toFixed(1)+'° median'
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
  directions.value.fromArray(shot().signs)
  if(skin) skin.material = eyes.material = mode==='normal'?normalMaterial:preset==='Wireframe'?wire:clay
  draw()
}

function draw() {
  if(model && isLive() && canvas.width>0 && canvas.height>0) renderer.render(scene,camera)
}

function project() {
  const view = shot(), [w,h] = view.size
  const {R,scale,offset} = view.camera
  const right = vector(R[0]), up = vector(R[1]), forward = vector(R[2])
  const shift = zoom ? (faceView()?1.95:1.75) : 1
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
  if(!isLive()) return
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
      if(item.material!==clay && item.material!==wire && item.material!==normalMaterial) item.material.dispose()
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

  pose.value = 'Rest'
  play(false)
  refresh()
}
function sources(){
  const view = shot(), live = isLive(), kind = reference(), error=isError()
  const labels = {photo:view.title==='Portrait'?'Portrait':'Reference',depth:'Depth · near is light',normal:'Normals',raw:'Original depth'}
  for(const b of el('refModes').children){
    b.disabled=b.dataset.ref==='photo'&&view.restricted
    b.title=b.disabled?'This capture failed colour review. Depth and normals only.':''
    pressed(b,b.dataset.ref===(kind==='raw'?'depth':kind))
  }
  for(const b of el('errorModes').children) pressed(b,b.dataset.band===band())
  canvas.hidden = !live
  el('model').classList.toggle('live',mode==='clay')
  el('model').classList.toggle('normals',mode==='normal')
  matrix.classList.toggle('wipe',wiping)
  el('reset').hidden = !live||wiping
  el('motion').hidden = mode!=='clay'||wiping
  el('motion').setAttribute('aria-expanded',String(poseTools))
  el('orbit').hidden = mode!=='clay'||wiping||!poseTools
  el('render').hidden = live||error
  el('difference').hidden = true
  el('errorMap').hidden = !error
  el('legend').hidden = el('errorModes').hidden = !error
  el('raw').hidden = !['depth','raw'].includes(kind)||wiping
  el('raw').textContent = kind==='raw'?'Grayscale':'Raw depth'
  el('scrub').hidden = !wiping
  el('pair').hidden = !archive
  el('pair').textContent = kind===mode?'Back to clay':'Match maps'
  el('mapInfo').hidden = !el('orbit').hidden||error||(!wiping&&mode==='clay')
  el('mapInfo').textContent = wiping?'Drag to compare the same camera':mode==='normal'?'Camera normals · same RGB axes':mode==='depth'?'Lighter is closer':view.title
  pressed(el('overlay'),wiping)
  pressed(el('zoom'),zoom)
  el('zoom').textContent = zoom ? 'Full view':'Zoom in'
  el('status').textContent = status().validated ? 'Validated':'Experimental'
  el('status').classList.toggle('valid',status().validated)
  el('sourceLabel').hidden=!view.restricted&&!wiping
  el('modelLabel').hidden=!wiping
  el('sourceLabel').textContent = view.restricted ? (kind==='normal'?'Normals':'Depth')+' · Geometry only':labels[kind]
  el('modelLabel').textContent = error?titles[band()]+' error':mode==='clay'?'Clay':mode==='normal'?'Sculpt normals':'Sculpt depth'
  el('note').textContent = view.restricted?'Colour review failed for this sheet. Only its geometry is available.':
    error ? 'Warm is closer. Colours saturate at three limits. Missing samples fail.' :
    'Scores use the neutral GLB on fixed rays. Every missing hit fails.'
  const previews = [[el('photo'),({photo:view.reference,depth:view.measured,normal:view.normal,raw:view.encoded})[kind]]]
  if(mode==='depth') previews.push([el('render'),active().base+'rendered.jpg'])
  if(error) previews.push([el('errorMap'),active().base+band()+'.jpg'])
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
    if((!isLive()||wiping) && playing) play(false)
    el('waiting').hidden = false
    for(const b of el('modes').children) pressed(b,b.dataset.mode===(isError()?'error':mode))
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
    await Promise.all([sources(),isLive()?load(id):null])
    if(id!==request) return
    lighting()
    project()
    el('waiting').hidden = true
    ready = true
  } catch(e) { if(id===request) message(e) }
}
function reset(){
  pose.value = 'Rest'
  play(false)
  zoom = false
  wiping = false
  refresh()
}
for(const [id,p] of Object.entries(state)) {
  const b = button(p.title,()=>{
    const current=method===latest()
    person = id
    if(current) method=latest()
    selector()
    reset()
  })
  b.dataset.person = id
  el('people').append(b)
}
el('model').prepend(el('errorMap'))
el('motion').onclick = ()=>{
  poseTools=!poseTools
  if(!poseTools){pose.value='Rest';play(false)}
  refresh()
}
el('details').onclick=()=>{
  metrics=!metrics
  if(!metrics&&isError()) mode='clay'
  refresh()
}
const chooseMode = value=>{
  mode=value
  if(mode!=='clay') {pose.value='Rest';play(false)}
  refresh()
}
for(const b of el('modes').children) b.onclick = ()=>chooseMode(b.dataset.mode)
for(const b of el('errorModes').children) b.onclick=()=>chooseMode(b.dataset.band==='depth'?'error':b.dataset.band)
for(const b of el('refModes').children) b.onclick=()=>{ref=b.dataset.ref;refresh()}
for(const name of options) option(pose,name,name)
evidence.onchange = ()=>{
  if(key==='atlasFront') key = 'front'
  target = savedTarget = evidence.value
  method=latest()
  selector()
  reset()
}
el('now').onclick=()=>{
  if(method==='legacy') target=savedTarget
  method=latest()
  selector()
  refresh()
}
el('baseline').onclick=()=>{
  if(method!=='legacy') savedTarget=target
  target='saved'
  method='legacy'
  selector()
  refresh()
}
build.onchange = ()=>{method=build.value;refresh()}
el('raw').onclick=()=>{ref=ref==='raw'?'depth':'raw';refresh()}
el('pair').onclick=()=>{
  const kind=reference()
  if(mode===kind) return chooseMode('clay')
  if(['depth','normal','raw'].includes(kind)) {
    ref=kind==='raw'?'depth':kind
    chooseMode(ref)
  } else {ref=mode;refresh()}
}
el('overlay').onclick=()=>{
  wiping=!wiping
  pose.value='Rest'
  play(false)
  refresh()
}
el('divider').oninput=e=>matrix.style.setProperty('--divide',e.target.value+'%')
for(const panel of [el('model'),el('reference')]){
  const cursors=Array.from(matrix.querySelectorAll('.pointer'))
  const clear=()=>cursors.forEach(p=>p.hidden=true)
  panel.addEventListener('pointerleave',clear)
  panel.addEventListener('pointermove',e=>{
    if(e.pointerType!=='mouse'||e.buttons||userMoved||wiping||playing||pose.value!=='Rest')return clear()
    const box=panel.getBoundingClientRect()
    for(const p of cursors){
      p.hidden=false
      p.style.left=(e.clientX-box.x)/box.width*100+'%'
      p.style.top=(e.clientY-box.y)/box.height*100+'%'
    }
  })
}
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
    get state(){return {person,target,method,key,mode,ref:reference(),region,playing,zoom,wiping,userMoved,pose:pose.value,triangles:skin?.geometry.index.count/3}},
    get check(){
      const [x,y,z] = [0,-19,20]
      const point = vector([x,y,z]).multiplyScalar(.001).project(camera)
      return [point.x,point.y]
    }
  }
}
selector()
await refresh()

