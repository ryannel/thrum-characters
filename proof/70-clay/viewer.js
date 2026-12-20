import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'

const el=id=>document.getElementById(id)
const canvas=document.querySelector('canvas'), stage=el('stage')
const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true})
renderer.autoClear=false
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFShadowMap
const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.01,8)
const orbit=new OrbitControls(camera,canvas)
orbit.minZoom=.42
orbit.maxZoom=8
const loader=new GLTFLoader()
const fill=new T.HemisphereLight(0xfffaf4,0xd3dded,1.42)
const key=new T.DirectionalLight(0xfff6e8,2.13)
const rim=new T.DirectionalLight(0xe4efff,2.1)
rim.position.set(.56,.55,-.96)
scene.add(fill,key,key.target,rim)
key.castShadow=true
key.shadow.mapSize.set(1024,1024)
key.shadow.bias=-.0002
key.shadow.normalBias=.00045
key.shadow.radius=7
function direction(){
  const a=Number(el('light').value)*Math.PI/180
  key.position.set(Math.sin(a),.58,Math.cos(a)).multiplyScalar(2).add(key.target.position)
}
const white=new T.MeshStandardMaterial({color:0xcac1b2,roughness:.72})
const contact=white.clone()
contact.vertexColors=true
const fabric=new T.MeshStandardMaterial({color:0x465964,roughness:.91,side:T.DoubleSide})
const sole=new T.MeshStandardMaterial({color:0x263135,roughness:.83,side:T.DoubleSide})
const normals=new T.MeshNormalMaterial()
const wire=new T.MeshBasicMaterial({wireframe:true,color:0xbbd8d1})
let mode='Clay',layout='Latest',name='orla',frame='Front',extent=.165,pose='Rest'
let state={},token=0,objects={},version='',isReady=false
const controls={}
function group(id,items,select){
  const nav=el(id)
  controls[id]={}
  for(const label of items){
    const b=document.createElement('button')
    b.textContent=label
    nav.append(b)
    controls[id][label]=b
    b.onclick=()=>{pressed(id,label);select(label)}
  }
}
function pressed(id,key){
  for(const [label,b] of Object.entries(controls[id]))b.setAttribute('aria-pressed',String(label===key))
}
const split=()=>layout==='Compare'
function draw(){
  const dir=camera.position.clone().sub(orbit.target).normalize()
  const az=(Math.round(Math.atan2(dir.x,dir.z)*180/Math.PI)+360)%360
  const elevation=Math.round(Math.asin(T.MathUtils.clamp(dir.y,-1,1))*180/Math.PI)
  el('azimuth').textContent='Camera · '+az+'° azimuth  /  '+(elevation>0?'+':'')+elevation+'° elevation'
  renderer.setScissorTest(false)
  renderer.clear()
  const w=stage.clientWidth,h=stage.clientHeight
  const list=split()?['Previous','Latest']:[layout]
  renderer.setScissorTest(true)
  list.forEach((side,i)=>{
    const obj=objects[side]
    if(!obj)return
    scene.add(obj)
    const size=w/list.length
    renderer.setViewport(i*size,0,size,h)
    renderer.setScissor(i*size,0,size,h)
    renderer.render(scene,camera)
    scene.remove(obj)
  })
  renderer.setScissorTest(false)
}
function resize(){
  const {clientWidth:w,clientHeight:h}=stage
  if(!w||!h)return
  const ratio=w/h/(split()?2:1)
  const half=Math.max(extent,.83*extent/ratio)
  camera.left=-half*ratio;camera.right=-camera.left;camera.top=half;camera.bottom=-half
  camera.updateProjectionMatrix()
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio))
  renderer.setSize(w,h,false)
  draw()
}
new ResizeObserver(resize).observe(stage)
function display(){
  stage.classList.toggle('split',split())
  const info=state[name]
  const label=info?.label||'Waiting for fit'
  el('version').textContent=info?'Build '+info.sha.slice(0,7):'Baseline'
  el('status').textContent=layout==='Latest'?label:'Previous · Head only'
  el('other').textContent=split()?label:''
  el('download').href=name+'/'+(layout==='Previous'?'previous':'clay')+'.glb'
  el('download').download=name+'-'+(layout==='Previous'?'previous':'clay')+'.glb'
  for(const key of ['Body','Bust'])controls.views[key].disabled=layout!=='Latest'
  for(const b of Object.values(controls.pose))b.disabled=layout!=='Latest'
  for(const obj of Object.values(objects)){
    obj.traverse(m=>{
      if(!m.isMesh)return
      m.material=mode==='Clay'?m.clay:mode==='Plain'?(m.clay===contact?white:m.clay):(mode==='Wire'?wire:normals)
      m.castShadow=m.receiveShadow=mode==='Clay'
    })
  }
  pressed('build',layout)
  resize()
}
function style(obj){
  obj.traverse(m=>{
    if(!m.isMesh)return
    if(m.name==='Hair')m.visible=false
    m.material.map?.dispose()
    m.material.dispose()
    m.clay=m.name==='Suit'?fabric:m.name==='Boots'?sole:white
    m.frustumCulled=false
  })
  return obj
}
async function shade(obj,record,url){
  if(!record)return
  const r=await fetch(url+'?v='+record.digest)
  if(!r.ok)return
  const data=new Uint8Array(await r.arrayBuffer())
  const digest=await crypto.subtle.digest('SHA-256',data)
  const hex=[...new Uint8Array(digest)].map(n=>n.toString(16).padStart(2,'0')).join('')
  if(hex!==record.digest)return
  let at=0
  for(const [name,count] of Object.entries(record.parts)){
    const m=obj.getObjectByName(name)
    if(m?.geometry?.attributes?.position.count!==count||at+count>data.length)return
    const colors=new Float32Array(count*3)
    for(let i=0;i<count;i++)colors.fill(.24+.76*data[at+i]/255,i*3,i*3+3)
    m.geometry.setAttribute('color',new T.BufferAttribute(colors,3))
    m.clay=contact
    at+=count
  }
}
function release(pool){
  for(const obj of Object.values(pool))obj.traverse(m=>{
    if(m.isMesh)m.geometry.dispose()
    if(m.isSkinnedMesh)m.skeleton.dispose()
  })
}
const angles={Rest:[0,0,0],Left:[-46,0,0],Right:[46,0,0],Nod:[0,24,0],Up:[0,-25,0],Tilt:[0,0,18]}
const keys=Object.keys(angles)
let ticking=0
function bend([yaw,pitch,roll],amount=1){
  for(const [bone,ratio] of Object.entries({Neck:.38,Head:.62})){
    const b=objects.Latest?.getObjectByName(bone)
    if(b)b.rotation.set(...[pitch,yaw,roll].map(deg=>amount*deg*ratio*Math.PI/180),'YXZ')
  }
  draw()
}
function articulate(selected){
  cancelAnimationFrame(ticking)
  pose=selected
  pressed('pose',pose)
  if(selected!=='Motion')return bend(angles[pose])
  const start=performance.now()
  function next(now){
    const time=(now-start)/2250
    const key=keys[1+Math.floor(time)%(keys.length-1)]
    bend(angles[key],.5-.5*Math.cos(time*2*Math.PI))
    ticking=requestAnimationFrame(next)
  }
  ticking=requestAnimationFrame(next)
}
async function refresh(){
  try{
    const response=await fetch('/state.json',{cache:'no-store'})
    if(!response.ok)return
    state=await response.json()
    controls.cast.Arun.disabled=!state.arun
    const subject=name,info=state[subject]
    const revision=subject+(info?.sha||'')+(info?.light?.clay.digest||'')+(info?.pivotMm||'')
    if(version===revision)return
    const current=++token
    version=revision
    el('status').textContent='Loading '+name+'…'
    const next={}
    await Promise.all(['Previous',...(info?['Latest']:[])].map(async k=>{
      const file=k==='Latest'?'clay':'previous'
      const path=subject+'/'+file+'.glb?v='+(info?.sha||'')
      next[k]=style((await loader.loadAsync(path)).scene)
      await shade(next[k],info?.light?.[file],subject+'/'+file+'.bin')
    }))
    if(current!==token){release(next);return}
    const wasReady=isReady
    isReady=Boolean(info)
    release(objects)
    objects=next
    controls.build.Latest.disabled=controls.build.Compare.disabled=!isReady
    if(!isReady)layout='Previous'
    else if(!wasReady)layout='Latest'
    if(!wasReady)view('Front')
    else if(controls.views[frame]?.getAttribute('aria-pressed')==='true')view(frame)
    articulate(pose)
    display()
  }catch(e){version='';el('status').textContent='Viewer offline · reconnecting';console.error(e)}
}
const plan=await (await fetch('/cameras.json')).json()
const cameras={}
const labels={front:'Front',rear:'Back',above:'Above',below:'Below'}
for(const v of plan.cameras)cameras[labels[v.view]||v.azimuth+'°']=[v.azimuth,v.elevation]
Object.assign(cameras,{Face:[0,0,.088,-.03,0],Bust:[23,0,.255,-.102],Body:[15,0,1.01,-.79]})
function view(label){
  frame=label
  const [yaw,pitch=0,r=.17,y=0,z=(state[name]?.pivotMm?.[2]??-90)*.001]=cameras[label]
  extent=r
  orbit.target.set(0,y,z)
  key.target.position.copy(orbit.target)
  const range=Math.max(.21,r*1.35)
  Object.assign(key.shadow.camera,{left:-range,right:range,top:range,bottom:-range,near:.25,far:4.5})
  key.shadow.camera.updateProjectionMatrix()
  direction()
  camera.position.setFromSphericalCoords(3,(90-pitch)*Math.PI/180,yaw*Math.PI/180).add(orbit.target)
  camera.zoom=1;camera.updateProjectionMatrix();orbit.update()
  pressed('views',label)
  resize()
}
group('cast',['Orla','Arun'],label=>{name=label.toLowerCase();refresh()})
group('build',['Latest','Previous','Compare'],label=>{
  layout=label
  if(layout!=='Latest'){
    articulate('Rest')
    if(['Bust','Body'].includes(frame))view('Front')
  }
  display()
})
group('modes',['Clay','Plain','Normals','Wire'],label=>{mode=label;display()})
group('views',Object.keys(cameras),view)
group('pose',[...keys,'Motion'],label=>articulate(label==='Motion'&&pose==='Motion'?'Rest':label))
const mapButtons=[]
for(const [plane,markers] of Object.entries(plan.diagram)){
  for(const {camera:index,x,y} of markers){
    const position=plan.cameras[index-1]
    const label=labels[position.view]||position.azimuth+'°'
    const button=document.createElement('button')
    button.style.left=x*100+'%'
    button.style.top=y*100+'%'
    button.title='Camera '+index+' · '+label+' · '+plane+' view'
    button.setAttribute('aria-label',button.title)
    button.onclick=()=>{
      el('diagram').close()
      articulate('Rest')
      view(label)
    }
    el('mapBody').append(button)
    mapButtons.push({button,label})
  }
}
el('guide').onclick=()=>{
  for(const {button,label} of mapButtons){
    const selected=controls.views[label].getAttribute('aria-pressed')==='true'
    button.setAttribute('aria-current',String(selected))
  }
  el('diagram').showModal()
}
el('light').oninput=()=>{direction();draw()}
orbit.addEventListener('change',draw)
orbit.addEventListener('start',()=>pressed('views',''))
pressed('modes',mode)
pressed('cast','Orla')
controls.cast.Arun.disabled=true
view('Front')
await refresh()
setInterval(()=>{if(!document.hidden)refresh()},4000)
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh()})
