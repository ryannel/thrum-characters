import * as T from 'three'
import {OrbitControls} from './controls.js'
const $=id=>document.getElementById(id)
const json=async path=>(await fetch(path,{cache:'no-store'})).json()
import {currentSculpt,roster,stepLabel,stepStatus,nav,updateLinks,areaLabel,readFocus,writeFocus,awaitingStage,priorLock,nextSurface,fitLink,trialLink} from '/people.js'
const inComparison=/^\/(trial|candidate)\//.test(location.pathname)
const paired=window.parent!==window&&new URLSearchParams(location.search).has('pair')
document.documentElement.classList.toggle('pair',paired)
if(location.pathname==='/'&&!location.search&&!paired){
  const first=currentSculpt(await roster())
  if(first)location.replace('/work/'+encodeURIComponent(first.id)+'/?view=front&display=clay')
}
let catalog=await json('views.json')
if(!paired){
  let rosterVersion
  const refresh=async()=>{
    try{
      const people=await roster()
      const version=JSON.stringify(people)
      if(version!==rosterVersion){
        const who=people.find(p=>p.sheet===catalog.front.sheet)
        const joined=nextSurface(who,location.search)
        if(joined&&location.pathname.startsWith('/people/')){
          location.replace(joined)
          return
        }
        nav(people,who?.id)
        const link=$('workLink')
        if(who?.variant==='clean'){
          const work=location.pathname.startsWith('/work/')
          link.textContent=work?'Raw steps':inComparison?'Back to steps':'Joined sculpt'
          link.hidden=location.pathname.startsWith('/first/')||!work&&!who.surface
          link.onclick=()=>{
            const params=new URLSearchParams(location.search)
            for(const k of ['take','stage','previous','baseline','inspect','additions','area'])params.delete(k)
            location.href=(work?'/people/':'/work/')+who.id+'/?'+params
          }
        }
        const trial=$('trialFit')
        const previous=!!who?.earlierTrial&&!who?.trial
        trial.hidden=!(previous||who?.trial)||!location.pathname.startsWith('/work/')
        trial.textContent=previous?'Before update':'Try update'
        trial.title=previous?'See the same view before this change and switch back at the same zoom':
          'Compare the latest experiment against this sculpt at the same camera and zoom'
        trial.onclick=()=>location.assign(trialLink(who.id,location.search,previous))
        const candidate=$('candidateFit')
        candidate.hidden=!who?.candidate||!!who?.trial||!location.pathname.startsWith('/work/')
        candidate.onclick=()=>location.assign(trialLink(who.id,location.search,false,true))
        const first=location.pathname.startsWith('/first/')
        const back=$('firstFit')
        back.hidden=!(first||(who?.first&&location.pathname.startsWith('/work/')))
        back.textContent=first?'Latest fit':'First fit'
        back.title=first?'Return to the current sculpt':'Archive of the first ten-view result and its camera fit'
        back.onclick=()=>location.assign(fitLink(who.id,first,location.search))
        const pinned=location.pathname.startsWith('/control/')
        const button=$('baseline')
        button.hidden=first||!who?.control||location.pathname.startsWith('/work/')||inComparison
        button.textContent=pinned?'Return to latest':'Earlier fit'
        button.title='Compare the same capture before the depth break correction'
        button.onclick=()=>{
          const p=new URLSearchParams(location.search)
          if(pinned)p.delete('baseline')
          else p.set('baseline','')
          for(const k of ['previous','area','inspect','marks'])p.delete(k)
          location.assign((pinned?'/people/':'/control/')+encodeURIComponent(who.id)+'/?'+p)
        }
        rosterVersion=version
      }
    }finally{setTimeout(refresh,10000)}
  }
  refresh()
}
let views={...catalog}
const query=new URLSearchParams(location.search)
let key=Object.hasOwn(views,query.get('view'))?query.get('view'):'front'
let mode=query.has('normals')?'normal':'clay'
let layer=query.has('normals')?'normal':'photo', outline=query.has('outline')
let {scale,cx,cy}=readFocus(query)
let anchors=query.has('anchors'), useSky=!query.has('unshadowed')
let conversion=['source','before'].includes(query.get('depth'))?query.get('depth'):'corrected'
if(query.has('depth'))layer='depth'
let given=query.get('surface')!=='mesh',supplied,derived
if(['normal','clay','depth'].includes(query.get('display')))mode=query.get('display')
if(['normal','photo','depth'].includes(query.get('reference')))layer=query.get('reference')
let inspecting=query.has('inspect'),region=Math.max(0,parseInt(query.get('area')||'1',10)-1||0)
let marked=query.has('marks'),currentArea
function remember(){
  if(!selected)return
  const url=new URL(location.href),p=url.searchParams
  for(const opt of ['normals','anchors','outline','inspect','area','marks','display','reference','surface','additions'])p.delete(opt)
  p.set('view',key)
  if(layer==='normal'&&mode==='normal')p.set('normals','')
  else{
    if(mode!=='clay')p.set('display',mode)
    if(layer!=='photo')p.set('reference',layer)
  }
  if(views.front.sheet)p.delete('depth')
  if(!given)p.set('surface','mesh')
  if(anchors)p.set('anchors','')
  if(outline)p.set('outline','')
  if(!useSky)p.set('unshadowed','');else p.delete('unshadowed')
  if(highlight&&(currentStep()?.baseTriangles||changeData()))p.set('additions','')
  writeFocus(p,cx,cy,inspecting||free?1:scale)
  if(inspecting){
    p.set('inspect',$('inspectType').value)
    p.set('area',String(region+1))
    if(marked)p.set('marks','')
  }
  if(url.href!==location.href)history.replaceState(null,'',url)
  updateLinks()
}
const audit=()=>{
  const stage=steps.find(s=>s.key===selected)
  return stage?.inspections?.[key]??(stage?.review?.view===key?stage.review:null)
}
function measureView(){
  const output=$('numbers'), data=audit()
  output.hidden=!data||free
  output.replaceChildren()
  if(output.hidden)return
  const previous=steps.find(s=>!s.previous&&s.stage===currentStep()?.stage-1)
  const before=previous?.inspections?.[key]
  const hasPrior=!!before&&JSON.stringify(currentStep()?.cameras)===JSON.stringify(previous?.cameras)
  const row=(label, get, title)=>{
    const cell=document.createElement('span'),value=document.createElement('strong')
    const after=get(data),prior=hasPrior?get(before):null
    value.textContent=prior&&prior!==after?prior+' → '+after:after
    cell.title=title+(hasPrior?' Compared with the preceding stage using the same camera.':'')
    cell.append(label+' ',value);output.append(cell)
  }
  const pct=f=>(100*f).toFixed(1)+'%'
  row('Covered',a=>pct(a.covered/a.domain),
    data.missed.toLocaleString()+' of '+data.domain.toLocaleString()+' reference pixels have no surface.'+
    (data.baseDisk?' Excluding the inferred base, the head covers '+pct(data.baseDisk.fittedCoverage)+'.':''))
  if(data.agreement?.depth){
    const limit=data.agreement.depth.tolerance.toFixed(2)
    row('Within '+limit+' mm',a=>a.agreement?.depth?pct(a.agreement.depth.within):'–',
      'Share of all valid source depths within the fixed tolerance. Missing surface counts as a failure.'+
      (data.baseDisk?' Counting the inferred base as missing gives '+pct(data.baseDisk.depth.within)+'.':''))
  }
  row('Outside',a=>a.spill.toLocaleString(),'Surface pixels outside the reference')
  if(data.depth)row('Depth P95',a=>a.depth?a.depth.p95.toFixed(1)+' mm':'–','95th percentile of absolute depth error on shared measurements only. See Covered for missing surface.')
  const meshCheck=!given||currentStep()?.trianglesOnly
  const field=meshCheck?'surface':'normal'
  if(data[field])row(meshCheck?'Mesh P95':'Normals P95',a=>a[field]?a[field].p95.toFixed(1)+'°':'–','95th percentile of angular error against the reference normals on shared measurements.')
}
function inspectMode(on){
  const valid=audit()?.view===key
  inspecting=on&&valid
  $('inspectRow').hidden=!valid
  $('inspector').hidden=!inspecting
  if(!inspecting)currentArea=null
  const select=$('inspectType')
  const seams=audit()?.seams
  for(const opt of select.options){
    opt.disabled=!audit()?.focus[opt.value]?.length
    if(opt.value==='ridges'||opt.value==='flattened')opt.hidden=audit()?.turnStepMm==null
    if(opt.value==='joins')opt.textContent='Join lines'+(audit()?.joins?' · '+audit().joins.abrupt.pixels.toLocaleString()+' px':'')
    if(opt.value==='creases')opt.textContent='Mesh creases'+(audit()?.creases?' · '+audit().creases.regions.pixels.toLocaleString()+' px':'')
    if(opt.value==='stretch')opt.textContent='Stretched triangles'+(audit()?.stretch?' · '+audit().stretch.regions.pixels.toLocaleString()+' px':'')
    const crossings=audit()?.joins?.crossing
    if(opt.value==='overlap')opt.textContent='Competing surfaces'+(crossings?' · '+crossings.conflicts.pixels.toLocaleString()+' px':'')
    if(opt.value==='gaps')opt.textContent=(currentStep()?.joined?'Coverage gaps':'Open seams')+(seams?' · '+(seams.openArea!=null?areaLabel(seams.openArea):seams.regions.pixels.toLocaleString()+' px'):'')
  }
  if(valid&&select.selectedOptions[0]?.disabled){
    select.value=key==='front'&&audit().focus.creases?.length?'creases':
      key==='front'&&audit().focus.surfaceEdge?.length?'surfaceEdge':
      [...select.options].find(o=>!o.disabled)?.value??''
  }
  $('inspect').title=seams?seams.missed.toLocaleString()+' missed interior rays out of '+seams.samples.toLocaleString()+
    '. Each pixel is checked at '+seams.perPixel+' positions. The outer pixel is checked separately.':''
  $('note').hidden=inspecting
  mark($('inspect'),inspecting)
}
function inspectAt(i){
  highlight=false
  const field=$('inspectType').value
  const items=audit()?.focus[field]??[]
  if(!items.length){inspectMode(false);return}
  inspectMode(true)
  region=(i+items.length)%items.length
  const current=items[region],{w,h}=views[key]
  const depthView=field==='depth'||field==='rangeEdge'
  const geometric=['surface','surfaceEdge','creases','stretch','layers','soft','extra','quiet','ridges','flattened'].includes(field)
  const code=depthView?'depth':geometric?'surface':'normal'
  anchors=false;outline=field==='outline'
  layer=mode=depthView?'depth':'normal'
  switchNormals(!geometric)
  const [x,y,a,b]=current.box
  cx=(x+.5*a)/w;cy=(y+.5*b)/h
  scale=Math.min(6,Math.min(w/a,h/b)*.78)
  const stats=current[code],unit=depthView?' mm':'°'
  $('inspectCount').textContent=(region+1)+' / '+items.length
  const values=stats?('Median '+stats.median.toFixed(1)+unit+' · 95th percentile '+stats.p95.toFixed(1)+unit):'No shared samples'
  $('error').textContent=values+' · '+current.missed.toLocaleString()+' missing · '+current.spill.toLocaleString()+' outside'
  if(field==='quiet'){
    const report=audit().quiet
    $('error').textContent='Largest extra bend here '+current.bend.toFixed(1)+'° · Across smooth areas, 95th percentile '+report.p95.toFixed(1)+'° · '+(100*report.coverage).toFixed(2)+'% sampled'
  }
  if(field==='layers'){
    const limit=audit().layers.withinMm.toFixed(1)
    $('error').textContent=current.events.toLocaleString()+' edge pixels here displaced by more than '+limit+' mm or unmatched · '+values
  }
  if(field==='soft'||field==='extra'){
    const describe=x=>x==null?'–':Math.round(100*x)+'%'
    $('error').textContent='Detail strength '+describe(current.detail.amplitude)+' of reference · Aligned detail '+describe(current.detail.gain)+' · '+current.missed.toLocaleString()+' missing'
  }
  if(field==='gaps')$('error').textContent=current.interiorGaps.toLocaleString()+' / '+current.interiorSamples.toLocaleString()+' missed rays here · '+audit().seams.missed.toLocaleString()+' across the view'
  if(field==='gaps'&&current.openArea!=null)$('error').textContent=areaLabel(current.openArea)+' open here · '+areaLabel(audit().seams.openArea)+' across the interior · '+current.interiorGaps.toLocaleString()+' missed samples here'
  if(field==='joins')$('error').textContent='At the join · '+values+' · Depth P95 '+(current.depth?.p95.toFixed(1)??'–')+' mm'
  if(field==='joins'&&current.joinSamples!=null){
    $('error').textContent=current.events.toLocaleString()+' of '+current.joinSamples.toLocaleString()+
      ' join pixels have extra edges here · '+audit().joins.abrupt.pixels.toLocaleString()+' across the view'
  }
  if(field==='creases')$('error').textContent=current.events.toLocaleString()+' pixels with local shape differences here · '+audit().creases.regions.pixels.toLocaleString()+' across the view'
  if(field==='stretch')$('error').textContent=current.events.toLocaleString()+' pixels on stretched faces here · Longest span '+current.longestPx.toFixed(1)+' px'
  if(field==='overlap'){
    const report=audit().joins.crossing
    $('error').textContent=current.events.toLocaleString()+' pixels here with a sharp join and two switches of source within '+report.window+' px'
  }
  currentArea=current
  $('locate').hidden=!current.markers?.length
  mark($('locate'),marked)
  $('error').title=field==='quiet'?'Compare changes in slope at two scales in smooth areas selected on the reference alone. Missing areas count against coverage.':field==='stretch'?'A triangle spans more than six native pixels and its surface or mapped normal differs by more than ten degrees from this reference.':field==='creases'?'Shows rapid changes in triangle directions relative to the reference, including folds within a single source. The markers use a 10° chord and a '+audit().creases.sigmaPx.toFixed(1)+' px comparison radius.':field==='overlap'?'The visible triangles switch sources twice in a short distance. Show additions identifies which ones came from the new view.':field==='joins'?'New edges in depth, supplied normals or mesh normals relative to the reference. Each spot is measured on the visible join.':
    'Absolute differences in the selected area at original resolution. Depth in model units.'
  if(field==='ridges'||field==='flattened'){
    const kind=field==='ridges'?'Extra turn':'Lost turn'
    $('error').textContent=kind+' over '+audit().turnStepMm.toFixed(1)+' mm · '+current.events.toLocaleString()+
      ' of '+current.measured.toLocaleString()+' pixels exceed '+current.tolerance.toFixed(0)+'° · '+
      (current.supplied-current.measured).toLocaleString()+' missing neighbours'
    $('error').title='Compare the largest change of direction across four neighbours on the actual mesh and the reference. Each spot is ranked over a fixed area. '+values+' normal error.'
  }
  fit()
}
$('inspect').onclick=()=>inspecting?reset():inspectAt(0)
$('locate').onclick=()=>{
  marked=!marked;mark($('locate'),marked);hint()
}
$('prev').onclick=()=>inspectAt(region-1)
$('next').onclick=()=>inspectAt(region+1)
$('whole').onclick=()=>reset()
$('inspectType').onchange=()=>inspectAt(0)
if([...$('inspectType').options].some(o=>o.value===query.get('inspect')))$('inspectType').value=query.get('inspect')
let steps=[],follow=!paired&&!query.has('stamp')&&!query.has('previous')&&!query.has('stage'),selected,request=0,controls,mesh,free=false,stamp
const canvas=document.querySelector('canvas')
const renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true})
renderer.setPixelRatio(Math.min(devicePixelRatio,2))
const scene=new T.Scene()
const parallel=new T.OrthographicCamera(-1,1,1,-1,.1,2000)
const pinhole=new T.PerspectiveCamera()
let camera=parallel
scene.add(camera)
const vec=a=>new T.Vector3(...a)
const material=new T.MeshStandardMaterial({color:0xc3b7aa,roughness:.88,side:T.DoubleSide})
const normals=new T.MeshNormalMaterial({side:T.DoubleSide})
normals.onBeforeCompile=shader=>{
  shader.fragmentShader=shader.fragmentShader.replace('normalize( normal ) * 0.5','normalize( normal ) * vec3(-0.5, 0.5, 0.5)')
}
const depth=new T.ShaderMaterial({
  uniforms:{bounds:{value:new T.Vector2()},bias:{value:0}},side:T.DoubleSide,
  vertexShader:'varying float eye;void main(){vec4 p=modelViewMatrix*vec4(position,1.);eye=p.z;gl_Position=projectionMatrix*p;}',
  fragmentShader:'uniform vec2 bounds;uniform float bias;varying float eye;void main(){float v=clamp((eye+bias-bounds.x)/(bounds.y-bounds.x),0.,1.);gl_FragColor=vec4(vec3((24.+218.*v)/255.),1.);}'
})
const encoded=new T.ShaderMaterial({
  side:T.DoubleSide,
  vertexShader:'centroid varying vec3 rgb;void main(){rgb=vec3(-.5,.5,.5)*(normalMatrix*normal)+.5;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader:'centroid varying vec3 rgb;void main(){gl_FragColor=vec4(rgb,1.);}'
})
const materials={clay:material,normal:normals,depth}
scene.add(new T.HemisphereLight(0xfffaf2,0xd1d8dd,1.02))
// Directional lights follow the camera, but their maps must be centred
// on the model, including with a long off-axis lens. This changes only
// lighting in Clay. Depth and normal inspection use the unlit triangles.
const softboxes=[]
renderer.shadowMap.type=T.PCFShadowMap
for(const [xyz,power] of [[[.58,.85,.85],1.9],[[-.8,.18,.55],.88],[[.7,.58,-.8],1.2]]){
  const light=new T.DirectionalLight(0xfffcf6,power)
  light.shadow.mapSize.setScalar(2048)
  light.shadow.radius=8
  light.shadow.intensity=.68
  light.shadow.bias=-.00004
  scene.add(light,light.target)
  softboxes.push([light,vec(xyz).normalize()])
}
const draw=()=>{
  if(!mesh)return
  const shade=mode==='clay'&&material.vertexColors&&currentStep()?.trianglesOnly===true
  renderer.shadowMap.enabled=shade
  if(!mesh.geometry.boundingSphere)mesh.geometry.computeBoundingSphere()
  const {center,radius}=mesh.geometry.boundingSphere
  const r=radius*1.03
  mesh.castShadow=mesh.receiveShadow=shade
  for(const [light,dir] of softboxes){
    light.castShadow=shade
    light.position.copy(dir).applyQuaternion(camera.quaternion).multiplyScalar(2.2*r).add(center)
    light.target.position.copy(center)
    if(shade){
      const shadow=light.shadow
      shadow.normalBias=r*.0011
      Object.assign(shadow.camera,{left:-r,right:r,top:r,bottom:-r,near:r,far:r*3.4})
      shadow.camera.updateProjectionMatrix()
    }
  }
  renderer.render(scene,camera)
}
const mark=(b,on)=>b.setAttribute('aria-pressed',String(on))
function add(id,name,action,img){
  const b=document.createElement('button')
  b.textContent=name;b.onclick=action
  if(img){const i=new Image();i.src=img;i.alt='';b.prepend(i)}
  $(id).append(b);return b
}
function drawAnchors(){
  const {w,h,marks}=views[key],row=marks?.[selected]
  $('anchors').hidden=!row
  mark($('anchors'),anchors&&!free)
  for(const id of ['targets','projected']){
    const svg=$(id)
    svg.replaceChildren()
    const samples=inspecting&&marked&&currentArea?.markers
    if(free||(!(anchors&&row)&&!samples))continue
    const W=svg.clientWidth,H=svg.clientHeight
    const factor=Math.min(W/w,H/h)*scale
    svg.setAttribute('viewBox','0 0 '+W+' '+H)
    function dot([x,y],size,color,fill){
      const shape=document.createElementNS('http://www.w3.org/2000/svg','circle')
      const attrs={cx:(x+.5-w*cx)*factor+W/2,cy:(y+.5-h*cy)*factor+H/2,r:size,stroke:color,fill,'stroke-width':1.4}
      for(const [k,v] of Object.entries(attrs))shape.setAttribute(k,v)
      svg.append(shape)
    }
    if(samples){
      for(const xy of samples){
        dot(xy,3.8,'#202327','none')
        dot(xy,2.7,'#ffd56e','none')
      }
    }
    if(!anchors||!row)continue
    for(const i of [0,1,2,3,4,5,6,7]){
      dot(row.expected[i],4.7,'#162330','none')
      dot(row.expected[i],3.6,'#5dffda','none')
      if(id==='projected')dot(row.projected[i],2.2,'#382200','#ffc152')
    }
  }
}
function changeData(){
  const s=currentStep(),delta=s?.changes?.[key]
  const before=steps.find(x=>!x.previous&&x.stage===s?.stage-1)
  if(delta?.image&&delta.previous===before?.key&&delta.current===s.key)return delta
}
function showMovement(){
  const delta=changeData(),choice=$('additions'),img=$('movement'),legend=$('changeLegend')
  const on=!!(highlight&&delta&&!inspecting&&!free)
  choice.hidden=!delta&&!currentStep()?.baseTriangles
  const label=delta?'What changed':'Show additions'
  choice.textContent=label
  choice.setAttribute('aria-label',label)
  mark(choice,!!(on||highlight&&currentStep()?.baseTriangles))
  legend.hidden=!on
  if(!on){img.hidden=true;return}
  if(img.getAttribute('src')!==delta.image){
    img.hidden=true
    img.onload=()=>{if(changeData()?.image===delta.image&&highlight&&!free&&!inspecting)img.hidden=false}
    img.onerror=()=>{if(changeData()?.image===delta.image)legend.textContent='Change overlay unavailable'}
    img.src=delta.image
  }else if(img.complete&&img.naturalWidth)img.hidden=false
  if(legend.dataset.image===delta.image)return
  legend.dataset.image=delta.image
  legend.replaceChildren()
  function labelChange(title,value,tone){
    const swatch=document.createElement('span')
    swatch.style.setProperty('--tone',tone)
    swatch.textContent=title+' '+value.toLocaleString()
    legend.append(swatch)
  }
  labelChange('Filled',delta.newlyCovered,'#1ef1b9')
  labelChange('Lost',delta.lost,'#fc3e84')
  labelChange('Nearer',delta.nearer,'#ffc336')
  labelChange('Farther',delta.farther,'#5395ff')
  legend.append('Reference pixels · Depth changes over '+delta.thresholdMm.toFixed(2)+' mm')
}
function hint(){
  showMovement()
  drawAnchors()
  measureView()
  $('svg').style.display=outline&&!free?'block':'none'
  remember()
  $('hint').textContent=inspecting&&marked&&currentArea?.markers?.length?'Gold rings mark matching coordinates on both sides.':free?'Free rotation · Reset to match the reference':anchors&&views[key].marks?.[selected]?'Ring = photo · Gold dot = projected front point':outline?'Green shows the reference edge on the sculpt.':'Drag the sculpt to rotate · Click the reference to zoom both sides'
}
function fit(preserve=false){
  const keep=preserve===true&&free&&orbitDelta?orbitDelta.clone():null
  const {w,h,R,offset,scale:pitch,edge}=views[key]
  const W=canvas.clientWidth,H=canvas.clientHeight
  const factor=Math.min(W/w,H/h)*scale
  const x=(cx-.5)*w*factor,y=(cy-.5)*h*factor
  const transform='translate('+-x+'px,'+-y+'px) scale('+scale+')'
  $('photo').style.transform=transform
  $('movement').style.transform=transform
  $('svg').setAttribute('viewBox','0 0 '+W+' '+H)
  $('curve').setAttribute('d','M'+edge.map(([a,b])=>[(a+.5-w*cx)*factor+W/2,(b+.5-h*cy)*factor+H/2].join(' ')).join('L')+'Z')
  const right=vec(R[0]),up=vec(R[1]),forward=vec(R[2])
  const {inverse_distance:k=0,center:principal=offset,aspect=1}=views[key]
  const next=k?pinhole:parallel
  if(next!==camera){
    scene.remove(camera);scene.add(next);camera=next
  }
  const half=.5/(factor*pitch),zx=cx*w-.5,zy=cy*h-.5
  const at=forward.dot(vec([0,0,-66]))
  const ray=(x,y,z)=>right.clone().multiplyScalar((x-offset[0])/pitch)
      .addScaledVector(up,(offset[1]-y)/(pitch*aspect)).addScaledVector(forward,z)
  const center=ray(zx,zy,at).addScaledVector(right,(principal[0]-zx)*k*at/pitch)
                            .addScaledVector(up,(zy-principal[1])*k*at/(pitch*aspect))
  renderer.setSize(W,H,false)
  if(k){
    // Off-axis pinhole. Zoom changes the sensor window, never the pose.
    const distance=1/k,near=distance*.5,far=distance*1.6
    const px=(zx-principal[0])/pitch,py=(principal[1]-zy)/pitch
    camera.position.copy(ray(...principal,distance))
    camera.near=near;camera.far=far
    camera.projectionMatrix.makePerspective(
      (px-W*half)*k*near,(px+W*half)*k*near,
      (py+H*half)*k*near/aspect,(py-H*half)*k*near/aspect,near,far)
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert()
  }else{
    Object.assign(camera,{left:-W*half,right:W*half,top:H*half/aspect,bottom:-H*half/aspect,zoom:1})
    camera.position.copy(center).addScaledVector(forward,650)
    camera.updateProjectionMatrix()
  }
  camera.up.copy(up)
  camera.lookAt(camera.position.clone().addScaledVector(forward,-1))
  const range=currentStep()?.range?.[key]
  const endpoints=range?views[key].depth.map(z=>(z-range.center)*range.gain+range.center+(range.offset??0)):views[key].depth
  depth.uniforms.bounds.value.fromArray(endpoints)
  depth.uniforms.bias.value=offset[2]+forward.dot(camera.position)
  controls?.dispose()
  // Rotate around the subject even when the principal point is off-centre.
  const orbit=new T.OrthographicCamera(-1,1,1,-1,.1,2000)
  orbit.position.copy(forward).multiplyScalar(650)
  orbit.up.copy(up);orbit.lookAt(0,0,0)
  controls=new OrbitControls(orbit,canvas)
  controls.enabled=!paired;controls.enablePan=false;controls.enableZoom=false;controls.rotateSpeed=.55
  controls.update()
  const inverse=orbit.quaternion.clone().invert()
  const original=camera.quaternion.clone(),arm=camera.position.clone().sub(center)
  controls.addEventListener('change',()=>{
    const spin=orbit.quaternion.clone().multiply(inverse)
    orbitDelta=spin.clone()
    camera.position.copy(arm).applyQuaternion(spin).add(center)
    camera.quaternion.copy(spin).multiply(original)
    free=true;inspectMode(false);hint();draw()
  })
  free=false;mark($('outline'),outline);mark($('zoom'),scale>1.001)
  if(keep){
    orbit.position.applyQuaternion(keep)
    orbit.up.applyQuaternion(keep)
    orbit.lookAt(0,0,0)
    controls.dispatchEvent({type:'change'})
  }
  hint();draw()
}
function reset(){inspectMode(false);scale=1;cx=cy=.5;fit()}
function clayLight(){
  const s=currentStep()
  $('sky').hidden=!(s?.sky&&s.trianglesOnly&&mode==='clay')
  const active=!!s?.sky && (useSky || !s.trianglesOnly)
  mark($('sky'),active)
  if(material.vertexColors!==active){
    material.vertexColors=active
    material.needsUpdate=true
  }
}
$('sky').onclick=()=>{useSky=!useSky;clayLight();remember();draw()}
function show(){
  clayLight()
  for(const b of document.querySelectorAll('[data-show]'))mark(b,mode===b.dataset.show)
  $('model').className=mode
  const additions=highlight&&currentStep()?.baseTriangles
  if(mesh){
    const display=(supplied&&given&&mode==='normal')?encoded:materials[mode]
    mesh.material=additions?[display,added]:display
  }
  showMovement()
  if(!inspecting&&currentStep()){
    const stage=currentStep(),delta=stage.changes?.[key]
    let note=stage.description
    const base=stage.inspections?.[key]?.baseDisk
    if(base?.inside){
      const inferred=100*base.inside/stage.inspections[key].domain
      note+=' The removable base is inferred and covers '+inferred.toFixed(2)+'% of this reference.'
    }
    if(additions){
      note=stage.stage>=3?'Gold shows new surface from the '+views[stage.used.at(-1)].title+' camera. Earlier views stay fixed.':'Gold shows new surface. Shared points can also move in depth.'
      if(delta)note='Gold shows '+(100*delta.added/Math.max(1,delta.covered)).toFixed(1)+'% of this view · '+
        delta.newlyCovered.toLocaleString()+' pixels filled · '+delta.lost.toLocaleString()+' lost since the previous step'
      if(key==='front'&&stage.frontFixed)note='All '+stage.frontFixed.toLocaleString()+' front samples keep their image positions and map normals.'
      note=priorLock(stage,key)||note
    }
    if(highlight&&changeData()&&!free){
      const name=views[stage.used.at(-1)].title
      note=stage.refined?'Shape correction · Same ten cameras and framing':'Adding '+name+' · Step '+(stage.stage-1)+' → '+stage.stage+' · Same camera and framing'
    }
    $('note').textContent=note
    measureView()
  }
  draw()
  $('reference').className=layer
  const frontDepth=key==='front'&&layer==='depth'&&!views.front.sheet
  $('conversion').hidden=!frontDepth
  for(const b of document.querySelectorAll('[data-depth]'))mark(b,conversion===b.dataset.depth)
  const src=frontDepth?'front-'+conversion+'.png':key==='front'&&layer==='normal'&&!views.front.sheet?'front-normals.png':key+'-'+layer+((views[key].native&&layer!=='photo')||views[key].lossless?'.png':'.jpg')
  const photo=$('photo')
  if(photo.getAttribute('src')!==src){
    photo.style.visibility='hidden'
    photo.onload=()=>{if(photo.getAttribute('src')===src)photo.style.visibility=''}
    photo.src=src
  }
  $('sculptTitle').textContent=paired?'Sculpt':currentStep()?.trianglesOnly?(mode==='normal'?'Sculpt · Mesh normals':'Sculpt'):supplied&&mode!=='depth'?(given?'Sculpt · Map normals':'Sculpt · Mesh normals'):'Sculpt'
  for(const b of document.querySelectorAll('[data-ref]'))mark(b,layer===b.dataset.ref)
  for(const b of $('views').children)mark(b,b.dataset.key===key)
}
for(const b of document.querySelectorAll('[data-depth]'))b.onclick=()=>{conversion=b.dataset.depth;show()}
for(const [k,v] of Object.entries(views)){
  const b=add('views',v.title,()=>{key=k;inspectMode(false);show();reset()},k+'-photo.jpg');b.dataset.key=k;b.setAttribute('aria-label',v.title)
}
for(const b of document.querySelectorAll('[data-ref]'))b.onclick=()=>{layer=b.dataset.ref;show();hint()}
for(const b of document.querySelectorAll('[data-show]'))b.onclick=()=>{mode=b.dataset.show;show();if(free&&mode!=='clay')fit();else hint()}
$('anchors').onclick=()=>{anchors=free||!anchors;if(free)fit();else hint()}
$('outline').onclick=()=>{outline=free||!outline;fit()}
$('reset').onclick=reset
$('zoom').onclick=()=>{if(scale>1.001)return reset();scale=2;fit()}
function focus(e,next){
  inspectMode(false)
  const {w,h}=views[key],box=e.currentTarget.getBoundingClientRect()
  const f=Math.min(box.width/w,box.height/h)
  const clamp=x=>Math.max(0,Math.min(1,x))
  const shift=e.type==='click'?1/scale:1/scale-1/next
  cx=clamp(cx+(e.clientX-box.x-box.width/2)*shift/(f*w))
  cy=clamp(cy+(e.clientY-box.y-box.height/2)*shift/(f*h))
  scale=next
  if(scale<=1)reset();else fit()
}
$('reference').onclick=e=>{
  if(!paired)return focus(e,scale>1?1:2.4)
  const {w,h}=views[key],box=e.currentTarget.getBoundingClientRect()
  const f=Math.min(box.width/w,box.height/h)
  const x=.5+(e.clientX-box.x-box.width/2)/(f*w)
  const y=.5+(e.clientY-box.y-box.height/2)/(f*h)
  if(scale>1||(x>=0&&y>=0&&x<=1&&y<=1))
    parent.postMessage({type:'focus',sheet:sources?.sheet,x,y},location.origin)
}
for(const panel of [$('model'),$('reference')])panel.addEventListener('wheel',e=>{
  if(paired)return
  e.preventDefault();focus(e,Math.max(1,Math.min(6,scale*Math.exp(-.002*e.deltaY))))
},{passive:false})
let sources,highlight=query.has('additions'),orbitDelta
const added=new T.MeshStandardMaterial({color:0xffae36,roughness:.93,emissive:0x502400,side:T.DoubleSide})
const currentStep=()=>steps.find(s=>s.key===selected)
function sheet(role){
  const source=sources.plates[role]
  const prepared=!!sources.plates.raw
  document.querySelector('[data-plate="raw"]').hidden=!prepared
  document.querySelector('[data-plate="sheet"]').textContent=prepared?'Skin input':'Photo'
  const image=$('sheetImage')
  const container=$('sheetSurface')
  container.style.aspectRatio=source.width+'/'+source.height
  container.style.width='min(100%,'+(62*source.width/source.height)+'svh)'
  image.style.visibility='hidden'
  image.onload=()=>{image.style.visibility='visible'}
  image.src=source.src
  image.alt=({raw:'Unprocessed turnaround',sheet:prepared?'Skin input for both maps':'Original colour turnaround',depth:'Original encoded depth sheet',normal:'Original normals sheet'})[role]
  $('fullSheet').href=source.src
  $('sheetMeta').textContent=sources.sourceLabel+' · '+source.width+' × '+source.height+(role==='raw'?' · Before cleanup. Select a view to see the skin input.':' · Select a view to compare')
  $('sourceHash').textContent='SHA-256 · '+source.hash.slice(0,12)
  $('sourceHash').title=source.hash
  for(const b of document.querySelectorAll('[data-plate]'))mark(b,b.dataset.plate===role)
  $('cells').replaceChildren()
  for(const [name,[x,y,u,v]] of Object.entries(sources.rects)){
    const b=add('cells','',()=>{
      key=name;layer=['raw','sheet'].includes(role)?'photo':role
      mode=layer==='photo'?'clay':layer
      $('album').close();show();reset()
    })
    b.title=views[name].title
    b.setAttribute('aria-label','Compare '+b.title)
    Object.assign(b.style,{left:100*x/source.width+'%',top:100*y/source.height+'%',
      width:100*(u-x)/source.width+'%',height:100*(v-y)/source.height+'%'})
  }
}
$('openSheet').onclick=()=>{sheet(sources.plates.raw?'raw':'sheet');$('album').showModal()}
$('closeSheet').onclick=()=>$('album').close()
$('album').onclose=()=>{$('sheetImage').removeAttribute('src')}
for(const b of document.querySelectorAll('[data-plate]'))b.onclick=()=>sheet(b.dataset.plate)
$('additions').onclick=()=>{
  highlight=!highlight
  inspectMode(false)
  if(free&&changeData())fit()
  show();hint()
}
function choose(stage){
  if(stage.key===selected){request++;return}
  inspectMode(false)
  follow=!paired&&stage===steps.at(-1)
  const url=new URL(location.href)
  for(const k of ['stamp','previous','stage'])url.searchParams.delete(k)
  if(stage.previous)url.searchParams.set('previous','')
  else if(!follow)url.searchParams.set('stage',stage.stage)
  history.replaceState(null,'',url)
  load(stage).catch(()=>{$('state').textContent='Stage unavailable · retry'})
}
function stages(){
  $('steps').replaceChildren()
  const before=steps.find(s=>s.previous)
  const series=steps.filter(s=>!s.previous)
  $('steps').classList.toggle('dense',series.length>4)
  for(const stage of series){
    const b=add('steps',stepLabel(stage,views,series.length),()=>choose(stage))
    b.title=stage.title
    mark(b,stage.key===selected)
  }
  $('earlier').hidden=!before
  if(before){
    $('earlier').onclick=()=>choose(before.key===selected?series.at(-1):before)
    $('earlier').textContent=before.key===selected?'Return to latest':'Previous attempt'
    mark($('earlier'),before.key===selected)
  }
  const st=currentStep()
  if(st&&sources?.variant==='clean'&&(!sources.active||series.length===1&&st.stage===1)){
    const watching=new URLSearchParams(location.search).has('followSculpt')
    $('state').textContent=watching?'Front sample · Waiting for sculpt':stepStatus(st)
    $('state').classList.remove('on')
    $('state').title='Export '+st.key+' · '+st.used.length+(st.used.length===1?' view':' views')
  }
  showMovement()
  if(paired&&st)notifyParent()
  $('progressText').textContent=st?.used?st.used.length+' of '+Object.keys(views).length+' views used':''
  for(const b of $('views').children){
    const order=(st?.used??[]).indexOf(b.dataset.key)+1
    const used=order>0
    b.title=st?.used?(used?'Added at step '+order:'Reference only · Not merged yet'):''
    if(used)b.dataset.order=order
    else delete b.dataset.order
    b.classList.toggle('used',used)
  }
}
function switchNormals(flag){
  given=flag;mark($('given'),given);mark($('derived'),!given)
  if(mesh&&supplied){
    if(!given&&!derived){
      // Three.js overwrites an attached normal array. Keep the source
      // codes separate when first deriving the geometric normals.
      mesh.geometry.deleteAttribute('normal')
      mesh.geometry.computeVertexNormals()
      derived=mesh.geometry.getAttribute('normal')
    }
    mesh.geometry.setAttribute('normal',given?supplied:derived)
  }
  show()
}
$('given').onclick=()=>{switchNormals(true);hint()}
$('derived').onclick=()=>{switchNormals(false);hint()}
async function load(step){
  const id=++request
  const response=await fetch(step.key+'.bin')
  if(!response.ok)throw Error('Missing snapshot')
  const data=await response.arrayBuffer()
  if(id!==request)return
  const end=12*(step.count+step.triangles)
  if(data.byteLength!==end+(step.stamp?3*step.count:0))throw Error('Incomplete snapshot')
  const positions=new Float32Array(data,0,3*step.count)
  views={...catalog}
  for(const [name,lens] of Object.entries(step.cameras??{})){
    views[name]={...catalog[name],center:undefined,inverse_distance:0,aspect:1,...lens}
  }
  let authored
  if(step.stamp){
    const rgb=new Uint8Array(data,end),n=new Float32Array(rgb.length)
    const {offset,scale,R,center=offset,inverse_distance:k=0}=views.front
    for(let i=0;i<positions.length;i+=3){
      const z=positions[i+2]-offset[2]
      const x=(positions[i]-offset[0]-k*z*(positions[i]-center[0]))/scale
      const y=(offset[1]-positions[i+1]+k*z*(positions[i+1]-center[1]))/scale
      const nx=1-rgb[i]/127.5,ny=rgb[i+1]/127.5-1,nz=rgb[i+2]/127.5-1
      for(let j=0;j<3;j++){
        positions[i+j]=x*R[0][j]+y*R[1][j]+z*R[2][j]
        n[i+j]=nx*R[0][j]+ny*R[1][j]+nz*R[2][j]
      }
    }
    authored=new T.BufferAttribute(n,3)
  }
  const geo=new T.BufferGeometry()
  geo.setAttribute('position',new T.BufferAttribute(positions,3))
  geo.setIndex(new T.BufferAttribute(new Uint32Array(data,12*step.count,step.triangles*3),1))
  if(step.baseTriangles){
    geo.addGroup(0,3*step.baseTriangles,0)
    geo.addGroup(3*step.baseTriangles,3*(step.triangles-step.baseTriangles),1)
  }
  if(!authored)geo.computeVertexNormals()
  if(step.sky){
    const sky=new Uint8Array(await (await fetch(step.key+'.ao')).arrayBuffer())
    if(id!==request){geo.dispose();return}
    if(sky.length!==step.count)throw Error('Missing sky visibility')
    const values=new Float32Array(3*sky.length)
    for(let i=0;i<sky.length;i++){
      const light=sky[i]/255
      // Neutral clay uses first-hit solid angle in linear light.
      values.fill(step.visibility?.method==='first-hit' ? .035+.965*light : light**2.4,i*3,i*3+3)
    }
    geo.setAttribute('color',new T.BufferAttribute(values,3))
  }
  for(const mat of [material,normals,depth,encoded,added]){
    const side=step.exteriorOnly?T.FrontSide:T.DoubleSide
    if(mat.side!==side){mat.side=side;mat.needsUpdate=true}
  }
  material.vertexColors=!!step.sky&&(useSky||!step.trianglesOnly)
  material.needsUpdate=true
  if(mesh){scene.remove(mesh);mesh.geometry.dispose()}
  mesh=new T.Mesh(geo,materials[mode]);scene.add(mesh)
  selected=step.key;$('note').textContent=step.description
  supplied=authored;derived=geo.getAttribute('normal')
  clayLight()
  $('authored').hidden=!step.stamp
  for(const node of [$('given'),$('derived'),$('authored').querySelector('strong')])node.hidden=!!step.trianglesOnly
  switchNormals(step.trianglesOnly?false:given)
  stages()
  inspectMode(inspecting)
  if(inspecting)inspectAt(region)
  else fit(true)
}
let summarySupported=true
async function poll(){
  try{
    if(stamp!==undefined&&summarySupported){
      const response=await fetch('version.json',{cache:'no-store'})
      if(response.status===404)summarySupported=false
      else if(response.ok&&(await response.json()).updated===stamp){
        setTimeout(poll,4000);return
      }
    }
    const info=await json('steps.json')
    if((info.sheet??null)!==(catalog.front.sheet??null)){
      const next=new URL(location.href)
      next.searchParams.set('view',key)
      next.searchParams.set('take',info.sheet?.slice(0,8)??'old')
      location.replace(next);return
    }
    if(info.sheet&&info.steps.some(s=>s.sheet!==info.sheet))throw Error('Mixed sources')
    if((paired||follow||query.has('stage'))&&awaitingStage(currentStep(),info.steps)){
      $('state').textContent='Updating the next step…'
      setTimeout(poll,4000)
      return
    }
    sources=info
    $('openSheet').hidden=!info.plates
    $('origin').textContent=info.variant==='clean'?'':info.sourceLabel??''
    $('origin').title=info.sheet?'All ten references use the same sheet · '+info.sheet:'The front came from a separate portrait'
    $('subject').textContent=info.person??''
    document.title=info.person+' · Thrum'
    $('state').textContent=(info.variant==='clean'?'Skin only · ':info.variant==='shaved'?'Clean-shaven · ':'')+info.current
    $('state').classList.toggle('on',info.active)
    $('time').textContent='Updated '+new Date(info.updated).toLocaleTimeString()
    if(stamp!==info.updated){
      if(stamp!==undefined)catalog=await json('views.json')
      const prior=steps.find(s=>s.key===selected)
      steps=info.steps
      const next=follow?steps.at(-1):(paired&&prior?steps.find(s=>s.stage===prior.stage&&!s.previous):steps.find(s=>s.key===selected))
        ??(!prior&&query.has('stage')&&steps.find(s=>s.stage===Number(query.get('stage'))&&!s.previous)||undefined)
        ??(!prior&&query.has('previous')&&steps.find(s=>s.previous)||undefined)
        ??steps.find(s=>s.title===prior?.title)??(query.has('stamp')?steps.find(s=>s.stamp):steps.at(-1))
      if(next&&(next.key!==selected||JSON.stringify(prior?.cameras)!==JSON.stringify(next.cameras)))await load(next)
      else{stages();inspectMode(inspecting);show();measureView()}
      stamp=info.updated
    }
  }catch(e){$('state').textContent='Reconnecting…';console.error(e)}
  setTimeout(poll,4000)
}
function notifyParent(){
  const step=currentStep(),data=audit()
  if(!step||!paired)return
  parent.postMessage({type:'review',sheet:sources.sheet,step:step.stage,key,
      active:sources.active,status:sources.current,model:step.key,solver:step.solver,solverKey:step.solverKey,
      delta:step.changes?.[key],fixed:step.frontFixed,
      metrics:data?{agreement:data.agreement?.depth&&{within:data.agreement.depth.within,tolerance:data.agreement.depth.tolerance},missed:data.missed,spill:data.spill,domain:data.domain,base:data.baseDisk?.inside,depth:data.depth?.p95,normal:data.normal?.p95,
        surface:data.surface?.p95,gaps:data.seams?.regions.pixels,fullMiss:data.seams?.fullMiss,partial:data.seams?.partial,openArea:data.seams?.openArea,joins:data.joins?.abrupt.pixels}:null},location.origin)
}
if(paired)window.addEventListener('message',e=>{
  if(e.origin!==location.origin||e.source!==parent||e.data?.type!=='pair'||!sources||!selected)return
  const p=e.data
  if(p.sheet!==sources.sheet)return
  const stage=steps.find(s=>!s.previous&&s.stage===p.step)
  if(!stage||!Object.hasOwn(views,p.key))return
  key=p.key
  if(['photo','normal','depth'].includes(p.layer))layer=p.layer
  if(['clay','normal','depth'].includes(p.mode))mode=p.mode
  highlight=!!p.highlight
  anchors=!!p.anchors
  outline=!!p.outline
  scale=p.zoom?2.4:1;cx=p.zoom?p.cx??.5:.5;cy=p.zoom?p.cy??.5:.5
  given=!p.mesh
  if(stage.key!==selected){choose(stage);return}
  request++ // A newer choice can revert to the loaded stage while a fetch is pending.
  switchNormals(given)
  fit();notifyParent()
})
show();fit();new ResizeObserver(fit).observe($('model'));poll()
