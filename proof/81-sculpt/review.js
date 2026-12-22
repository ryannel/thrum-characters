import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {modes,matched,clamp,restore,serialize,viewport,defaultPair,historyLabel,choices,sequenceSteps,pairedGain,fixedLimit,cameraRole,cameraUse} from './state.js'
import {outline} from './overlay.js'
import {fillGuide} from './guide.js'
const $=id=>document.getElementById(id)
const figures=[...document.querySelectorAll('figure')]
const main=document.querySelector('main')
const pct=v=>(100*v).toFixed(1)+'%'
const mm=v=>(1000*v).toFixed(1)+' mm'
const link=name=>'data/'+name
let s, records, current, catalog, marking=false
function fail(e){
  $('error').textContent=e.message+' · Inspection open.'
  $('error').hidden=false
  main.hidden=true
  $('copy').disabled=true
}
async function json(url){
  const res=await fetch(url)
  if(!res.ok) throw Error('Missing or changed record '+url+' ('+res.status+')')
  return res.json()
}
function button(parent,text,action){
  const b=document.createElement('button')
  b.textContent=text
  b.onclick=action
  $(parent).append(b)
  return b
}
function go(changes){
  location.search=serialize({...s,...changes})
}
function fact(id,title,text){
  const strong=document.createElement('strong')
  strong.textContent=title
  $(id).replaceChildren(strong,document.createTextNode(text))
}
function selected(el,yes){el.setAttribute('aria-pressed',String(yes))}
function url(){history.replaceState(null,'',serialize(s))}
function mark(on){
  marking=on
  selected($('mark'),marking)
  document.body.classList.toggle('marking',on)
}
function clear(){
  for(const k of ['mx','my','note','cause']) delete s[k]
  $('note').value=$('cause').value=''
  mark(false)
}
function snap(v){
  clear()
  Object.assign(s,{v,x:0,y:0,yaw:0,pitch:0,z:1})
  display()
}
const legends={
  clay:'Smooth shading · local GLB',facets:'Face normals · local GLB',mask:'White = silhouette',
  normal:'Camera normals · left is red, up is green',depth:'Calibrated depth · brighter is nearer',
  support:'Teal ≥ 2 cameras · blue 1 · amber 0 · pink supplied',
  errors:'Blue missing · orange outside · grey matched'
}
const vertexShader=`
attribute float _support;
attribute float _prior;
varying vec3 pos;
varying vec3 axis;
varying vec2 proof;
void main(){
  pos=(modelViewMatrix*vec4(position,1.)).xyz;
  axis=normalMatrix*normal;
  proof=vec2(_support,_prior);
  gl_Position=projectionMatrix*vec4(pos,1.);
}`
const fragmentShader=`
varying vec3 pos;
varying vec3 axis;
varying vec2 proof;
uniform float span;
uniform float distanceToOrigin;
uniform float light;
uniform int mode;
void main(){
  vec3 tri=normalize(cross(dFdx(pos),dFdy(pos)))*(gl_FrontFacing?1.:-1.);
  vec3 n=mode==1?tri:normalize(axis);
  vec3 dir=normalize(vec3(-sin(light),.68,cos(light)));
  float lambert=max(0.,dot(n,dir));
  float rim=pow(1.-clamp(n.z,0.,1.),3.);
  vec3 color=vec3(.76,.81,.82)*(.32+.68*lambert)+vec3(.09,.11,.14)*rim
    +vec3(.09)*pow(max(0.,dot(n,normalize(dir+vec3(0.,0.,1.)))),20.);
  if(mode==2)color=vec3(1.);
  if(mode==3)color=vec3(clamp((128.+224.*(pos.z+distanceToOrigin)/span)/255.,0.,1.));
  if(mode==4)color=.5+.5*tri*vec3(-1.,1.,1.);
  if(mode==5)color=(proof.y>.1?vec3(1.,.34,.66):proof.x<.5?vec3(1.,.64,.20):
    proof.x<1.5?vec3(.37,.63,1.):vec3(.21,.89,.73))*(.61+.39*lambert);
  gl_FragColor=vec4(color,1.);
}`
async function panel(canvas,entry){
  const asset=await new GLTFLoader().loadAsync(link(entry.glb))
  const mesh=asset.scene.children[0]
  if(!mesh.geometry?.attributes._support||!mesh.geometry.attributes._prior)throw Error('Missing evidence fields')
  const overlay=outline(canvas,mesh.geometry,entry,fail)
  const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true,preserveDrawingBuffer:true})
  const parallel=new T.OrthographicCamera(),finite=new T.PerspectiveCamera()
  const uniforms={mode:{value:0},light:{value:0},span:{value:entry.span},distanceToOrigin:{value:entry.span*5}}
  mesh.material=new T.ShaderMaterial({vertexShader,fragmentShader,uniforms,side:T.DoubleSide})
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio))
  return (frame,w,h,rect,style)=>{
    if(s.mode==='errors')return overlay(link(frame.images.mask),frame,style)
    renderer.setSize(w,h,false)
    const camera=rect.lens?finite:parallel
    const distance=rect.lens?rect.lens[2]:entry.span*5
    const rotation=new T.Matrix4().makeBasis(...frame.camera.R.map(row=>new T.Vector3(...row)))
    camera.quaternion.setFromRotationMatrix(rotation)
    camera.rotateY(s.yaw*Math.PI/180)
    camera.rotateX(s.pitch*Math.PI/180)
    camera.position.set(...(rect.lens||[0,0,distance])).applyQuaternion(camera.quaternion)
    camera.near=.001
    camera.far=distance+Math.max(entry.span*2,distance)
    if(rect.lens){
      camera.projectionMatrix.makePerspective(...rect.frustum.map(v=>v*camera.near/distance),camera.near,camera.far)
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert()
    }else{
      ;[camera.left,camera.right,camera.top,camera.bottom]=rect.frustum
      camera.updateProjectionMatrix()
    }
    uniforms.distanceToOrigin.value=distance+frame.camera.offset[2]
    uniforms.light.value=s.light*Math.PI/180
    uniforms.mode.value=Object.keys(modes).indexOf(s.mode)
    renderer.render(asset.scene,camera)
  }
}
let renders
function draw(){
  if(!renders)return
  url()
  const frame=current.frames[s.v]
  for(const [i,fig] of figures.entries()){
    const w=fig.clientWidth,h=fig.clientHeight
    const rect=viewport(s,frame,w,h)
    const {top,left,width,height}=rect
    const style={top:top+'px',left:left+'px',width:width+'px',height:height+'px'}
    if(i===0)Object.assign($('image').style,style)
    else renders[i-1](frame,w,h,rect,style)
    const pin=fig.querySelector('i')
    Object.assign(pin.style,{display:s.mx==null?'none':'block',left:(rect.left+rect.width*s.mx)+'px',
      top:(rect.top+rect.height*s.my)+'px'})
  }
  $('annotation').hidden=s.mx==null
  if(s.mx!=null){
    const [h,w]=frame.shape
    $('pixel').textContent=s.mx>=0&&s.my>=0&&s.mx<1&&s.my<1?
      'Pixel ('+Math.floor(s.mx*w)+', '+Math.floor(s.my*h)+')':'Outside image'
  }
  $('status').textContent=s.z.toFixed(2)+'× · '+(s.yaw||s.pitch?
    'Orbit '+s.yaw.toFixed(1)+'° / '+s.pitch.toFixed(1)+'° · reference and scores stay fixed':
    s.mode==='errors'?'Registered image · drag to pan · scroll to zoom':
    'Matched camera · drag clay to orbit · scroll to zoom · Shift-drag to pan')
}
function progress(f){
  const record=current.sequence||current.closure
  const limit=fixedLimit(current),explanation=$('limit')
  explanation.hidden=!limit
  if(limit){
    explanation.querySelector('summary').textContent=limit.label
    explanation.querySelector('span').textContent=limit.reason
  }
  if(record){
    const native=$('native')
    native.hidden=!record.reference||record.control.includes(f.name)
    if(!native.hidden)native.href='/references/?'+new URLSearchParams({
      person:current.subject.split('-')[0],a:record.reference,b:record.reference,u:f.name,v:f.name,l:'colour',r:'normal'})
  }
  if(current.closure){
    $('lockState').textContent=(current.diagnostic.export?'Front lock only · ':'Separate closure · ')+current.closure.index+' inputs'
    $('lockState').classList.add('warn')
    const row=current.diagnostic.changed[f.name]
    $('gain').textContent=row?f.name+' · '+row.lost.toLocaleString('en')+' rays lost · '+
      row.medianMm.toFixed(1)+' mm median change on shared hits':'Independent view · excluded from this closure'
    return
  }
  if(!current.sequence)return
  const {index,total}=current.sequence
  const {stage}=current.diagnostic
  const checks=Object.values(stage.verified||{})
  const ok=checks.length===2*index&&checks.every(row=>!row.changed&&!row.filled)
  $('lockState').textContent=ok?index+' of '+total+' locked · 1× and 2×':'Check locks'
  $('lockState').classList.toggle('warn',!ok)
  const here=stage.after
  const first=stage.before
  $('gain').textContent=pairedGain(records[0],current,s.a)??stage.view+' · '+(first?
    pct(first.iou)+' → '+pct(here.iou)+' overlap · '+here.gained.toLocaleString('en')+' new hits':
    'Hollow · '+stage.support.toLocaleString('en')+' pixels lack depth')+
    ' · '+current.stats.topology.components+' component'+(current.stats.topology.components===1?'':'s')
}
function display(){
  const f=current.frames[s.v]
  if(!f)throw Error('Camera absent on this build')
  progress(f)
  document.body.dataset.mode=s.mode
  document.body.dataset.source=s.source
  if(!f.images[s.source])throw Error('Missing requested field '+s.source)
  $('image').src=link(f.images[s.source])
  $('sourceTitle').textContent=f.name+(cameraRole(current,s.v)==='Withheld'?' *':'')
  $('source').value=s.source
  const membership=cameraUse(records,s.v)
  $('camera').textContent=membership+' · '+f.shape[1]+' × '+f.shape[0]+' px · '+current.scale
  $('legend').textContent=legends[s.mode]
  $('light').disabled=!['clay','facets','support'].includes(s.mode)
  ;[...$('angles').children].forEach((el,i)=>selected(el,i===s.v))
  ;[...$('modes').children].forEach((el,i)=>selected(el,Object.keys(modes)[i]===s.mode))
  for(const [i,id] of ['A','B'].entries()){
    const r=records[i],v=r.stats.views[f.name],t=r.stats.topology
    const nominalDepth=r.subject.startsWith('orla-h3-')&&!r.frames[s.v].used
    $('stats'+id).textContent='Overlap '+pct(v.iou)+(r.outlineOnly||nominalDepth||s.mode==='errors'?
      ' · '+v.missed+' missed · '+v.outside+' outside':' · depth '+pct(v.depth.within)+' · normals '+pct(v.angle.within))
    const detail=r.absolute?(mm(r.step)+' · '+r.frames.filter(f=>f.used).length+' fit views'):
      t.components+' component'+(t.components===1?'':'s')
    fact('facts'+id,r.label+' · '+detail,r.note)
  }
  const derived=/-(?:contour|half|zone|recut|core)(?:slope|plane)(?:-common)?$/.test(current.subject)
  fact('factsSource',(derived?'Predicted depth · derived normals':current.source)+' · '+membership,
    current.decision+(derived?' The normal field inherits the depth errors.':''))
  const angle=f.search?.angle||f.angle
  const pose=angle?' · yaw '+angle[0]+'°, pitch '+angle[1]+'°':''
  const bias=current.subject.endsWith('-common')?' Raw nominal camera. No fitted depth offset.':current.absolute?' Known metric range.':f.used?
    ' Depth offset '+mm(f.bias)+' from the fixed seed.':' Nominal view. No fitted depth offset.'
  $('detail').textContent=current.closure?
    current.decision+' '+f.name+pose+'. The selected view shows the original field. Scores use the same camera as the ordered fit.':
    current.sequence?
    (current.settings?.trial?.preflight?current.settings.trial.preflight+' ':'')+
    'Frame '+f.name+pose+'. Asterisks mark withheld views. Scores use all valid samples, including misses, within '+mm(current.stats.views[f.name].depth.tolerance)+' and 25°. The depth origin is estimated. A lock preserves the first triangle, range and empty rays at 1× and 2×. It does not certify agreement with the photograph.':
    current.trial?
    f.name+pose+'. These two fits use identical check cameras. The silhouettes come from the original photos. Predicted depth and normals depend on model assumptions.':
    current.subject.startsWith('orla-h3-')&&!f.used?
    'Only outline overlap is comparable on this unused view. Its monocular depth origin is arbitrary. '+f.name+pose+'. '+current.rights+'.':
    current.outlineOnly&&f.newOutlineIoU==null?
    'Only masks are scored.'+pose+'. The estimated camera is shared by all rough fits. Compare the requested angles with the search in the record.':
    current.outlineOnly?
    'Only masks can be scored against this design. The two source silhouettes overlap by '+pct(f.newOutlineIoU)+'. Support refers to the ten fit cameras.':
    'Overlap is silhouette intersection over union. Depth and triangle normal agreement count all valid map pixels, including misses, within '+mm(records[0].stats.views[f.name].depth.tolerance)+' and 25°.'+bias+' '+f.name+pose+'. Support counts cameras with at least one nearby agreeing depth hit on an incident triangle. '+current.rights+'.'
  $('exports').replaceChildren()
  records.forEach((r,i)=>{
    const a=document.createElement('a'),v=r.stats.views[f.name]
    a.href=link(r.glb)
    a.download=r.glb
    a.textContent='AB'[i]+' · GLB '+r.glb.slice(0,12)+' ↗'
    $('exports').append(a,document.createTextNode(v.missed+' missed · '+v.outside+' outside · '+r.stats.topology.triangles+' triangles'))
  })
  draw()
}
function gestures(fig,i){
  let drag
  fig.onpointerdown=e=>{
    const b=fig.getBoundingClientRect()
    const r=viewport(s,current.frames[s.v],b.width,b.height)
    if(marking){
      s.mx=clamp((e.clientX-b.left-r.left)/r.width,-20,20)
      s.my=clamp((e.clientY-b.top-r.top)/r.height,-20,20)
      mark(false)
      draw()
      $('note').focus()
      return
    }
    fig.setPointerCapture(e.pointerId)
    drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||!i||s.mode==='errors',r,start:{...s}}
  }
  fig.onpointermove=e=>{
    if(!drag)return
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y,{start,r}=drag
    if(drag.pan){
      s.x=clamp(start.x-dx/r.width,-1,1)
      s.y=clamp(start.y-dy/r.height,-1,1)
    }else{
      s.yaw=(start.yaw-dx*.45)%360
      s.pitch=clamp(start.pitch-dy*.45,-180,180)
    }
    draw()
  }
  fig.onlostpointercapture=()=>{drag=null}
  fig.onwheel=e=>{
    e.preventDefault()
    const b=fig.getBoundingClientRect()
    const r=viewport(s,current.frames[s.v],b.width,b.height)
    const z=clamp(s.z*Math.exp(-e.deltaY*.002),.25,40)
    s.x=clamp(s.x+(1-s.z/z)*(e.clientX-b.left-b.width/2)/r.width,-1,1)
    s.y=clamp(s.y+(1-s.z/z)*(e.clientY-b.top-b.height/2)/r.height,-1,1)
    s.z=z
    draw()
  }
}
async function start(){
  catalog=await json('catalog.json')
  const primary=catalog.find(row=>row.stage==='nominal'&&row.task==='1.1')
  const query=new URLSearchParams(location.search)
  const showGuide=query.has('guide')
  query.delete('guide')
  s=restore(query.toString()|| (primary?'?subject='+primary.subject:''),catalog)
  records=await Promise.all([s.a,s.b].map(k=>json(link(k+'.json'))))
  current=records[1]
  if(!matched(...records))throw Error('Different cameras or scale')
  if(current.closure){
    document.body.classList.add('ordered')
    $('sequence').hidden=false
    button('commits','Compare with locked parent',()=>go({a:current.parent}))
    const parent=await json(link(current.parent+'.json'))
    for(const step of sequenceSteps(parent,current.parent,catalog)){
      const b=button('commits',(step.v+1)+' '+step.name,()=>{
        location.search=serialize({...initial,a:step.a,b:step.b,v:step.v,light:s.light})
      })
      b.disabled=!step.a||!step.b
    }
  }else if(current.sequence){
    document.body.classList.add('ordered')
    $('sequence').hidden=false
    for(const step of sequenceSteps(current,s.b,catalog)){
      const b=button('commits',(step.v+1)+' '+step.name,()=>{
        location.search=serialize({...initial,a:step.a,b:step.b,v:step.v,light:s.light})
      })
      b.title='Compare before and after adding '+step.name
      b.disabled=!step.a||!step.b
      selected(b,step.b===s.b)
    }
  }
  if(current.outlineOnly){
    if(['depth','normal'].includes(s.mode))throw Error('This review has outlines only')
    for(const option of $('source').options)option.disabled=['depth','normal'].includes(option.value)
  }
  const task=name=>catalog.find(r=>r.subject===name).task
  function openGuide(){
    $('guide').showModal()
    s.guide=1
    url()
    if(!$('cases').childElementCount){
      $('cases').textContent='Loading measured builds…'
      fillGuide($('cases'),catalog,json).catch(e=>{$('cases').textContent=e.message})
    }
  }
  $('guide').onclose=()=>{delete s.guide;url()}
  const findings=button('subjects','1.4 Findings',openGuide)
  for(const subject of [...new Set(catalog.map(r=>r.subject))].sort((a,b)=>
    task(a).localeCompare(task(b),undefined,{numeric:true})||a.localeCompare(b))){
    const row=catalog.find(r=>r.subject===subject)
    if(row.task.startsWith('2.') && subject!==current.subject)continue
    const study=subject.replace(/^orla-h3-/,'')
    if(study==='direct'&&subject!==current.subject&&catalog.some(r=>r.subject==='orla-h3-blend'))continue
    const label=study===subject?row.title:({'direct':'First fit','blend':'Colour test','sequence':'Orla · View locks',
      'checks':'Orla · Unused photos','sweep':'Orla · level views','final':'Orla · full turn','volume':'Orla · depth test'})[study]||'Orla · '+study
    const tab=button('subjects',row.task+' '+label,()=>{location.search='?subject='+encodeURIComponent(subject)})
    if(row.task.localeCompare('1.4',undefined,{numeric:true})<0)findings.before(tab)
    selected(tab,subject===current.subject)
  }
  const groups=new Map()
  for(const row of catalog.filter(r=>r.subject===current.subject)){
    if(!groups.has(row.calibration))groups.set(row.calibration,[])
    groups.get(row.calibration).push(row)
  }
  for(const [key,rows] of groups){
    const label=historyLabel(rows,key===current.calibration?current:null)
    $('history').add(new Option(label+' · '+key.slice(0,6),key))
  }
  $('history').value=current.calibration
  $('history').onchange=()=>{
    const rows=groups.get($('history').value)
    location.search=serialize({...defaultPair(rows),v:Math.min(s.v,rows[0].views-1)})
  }
  $('angles').style.setProperty('--count',current.frames.length)
  for(const id of ['a','b']){
    const entries=catalog.filter(r=>r.subject===current.subject&&(r.calibration===current.calibration||
      current.absolute&&r.registration===current.registration))
    for(const row of choices(entries,s[id]).reverse()){
      const prefix=current.absolute?historyLabel([row])+' · ':''
      $(id).add(new Option(prefix+row.label+' · '+row.key.slice(0,6),row.key))
    }
    $(id).value=s[id]
    $(id).onchange=()=>go({[id]:$(id).value})
    const a=$('key'+id.toUpperCase())
    a.href=link(s[id]+'.json')
    a.textContent=s[id].slice(0,8)+' ↗'
    a.title='View record '+s[id]
  }
  for(const [mode,label] of Object.entries(modes)){
    const b=button('modes',label,()=>{
      s.mode=mode
      s.source=['mask','normal','depth'].includes(mode)?mode:'source'
      if(mode==='errors')Object.assign(s,{source:'mask',yaw:0,pitch:0})
      display()
    })
    b.hidden=current.outlineOnly&&['depth','normal'].includes(mode)
  }
  current.frames.forEach((f,i)=>{
    const b=button('angles',f.name+(records.some(r=>cameraRole(r,i)==='Withheld')?' *':''),()=>snap(i))
    b.title=f.name+' · '+cameraUse(records,i)
    const img=new Image()
    img.onerror=()=>fail(Error('Missing or changed source '+f.name))
    img.src=link(f.images.source)
    b.prepend(img)
  })
  $('image').onerror=()=>fail(Error('Missing or changed evidence '+s.source))
  $('source').onchange=e=>{s.source=e.target.value;display()}
  $('light').value=s.light
  $('light').oninput=e=>{s.light=+e.target.value;draw()}
  $('reset').onclick=()=>snap(s.v)
  $('mark').onclick=()=>mark(!marking)
  $('clear').onclick=()=>{clear();draw()}
  for(const k of ['note','cause']){
    $(k).value=s[k]||''
    $(k).oninput=e=>{s[k]=e.target.value;url()}
  }
  $('copy').onclick=async()=>{
    try{
      await navigator.clipboard.writeText(location.href)
      $('copy').textContent='Copied'
      setTimeout(()=>$('copy').textContent='Copy link',1400)
    }catch{window.prompt('Copy this link',location.href)}
  }
  renders=await Promise.all([...document.querySelectorAll('canvas')].map((c,i)=>panel(c,records[i])))
  if(!$('error').hidden)return
  main.hidden=false
  figures.forEach(gestures)
  window.addEventListener('resize',draw)
  display()
  if(showGuide)openGuide()
}
start().catch(fail)
