import {regions,clamp,parse,url,viewport,coverageBoxes,countCoverage} from './state.js'
const $=id=>document.getElementById(id)
const names=['a','b'],angles=['u','v'],channels=['l','r']
const pct=n=>(100*n).toFixed(1)+'%'
const title=s=>s[0].toUpperCase()+s.slice(1)
let s,catalog,rows,panels,mark=false,revision=0
function fail(e){
  $('error').textContent=e.message+' · Inspection open. Restore the exact bank or return to /references/.'
  $('error').hidden=false
  document.querySelector('main').hidden=true
}
async function json(path){
  const r=await fetch(path)
  if(!r.ok)throw Error('Missing or changed '+path+' ('+r.status+')')
  return r.json()
}
function button(parent,text,fn,selected=false){
  const b=document.createElement('button')
  b.textContent=text
  b.onclick=fn
  b.setAttribute('aria-pressed',String(selected))
  parent.append(b)
  return b
}
function options(el,items,selected,fn){
  el.replaceChildren()
  for(const [key,text] of items)el.add(new Option(text,key,false,key===selected))
  el.onchange=()=>fn(el.value)
}
function navigate(changes){location.search=url(changes)}
function save(){history.replaceState(null,'',url(s))}
function clear(){
  for(const k of ['mx','my','on','note','cause'])delete s[k]
  $('annotation').hidden=true
  $('note').value=$('cause').value=''
}
function reset(region='Fit'){
  Object.assign(s,{region,x:0,y:0,X:0,Y:0,z:1,Z:1})
  delete s.native
}
function choose(i,key){
  const view=angles[i]
  let angle=s[view]
  if(!catalog[s.person][key].views.includes(angle))angle=catalog[s.person][key].views[0]
  clear()
  navigate({...s,[names[i]]:catalog[s.person][key].key,[view]:angle,[channels[i]]:'colour',study:null})
}
function frame(i){return rows[i].frames[s[angles[i]]]}
function useView(i,v){
  clear()
  s[angles[i]]=v
  if(!s.free&&rows[1-i].views.includes(v))s[angles[1-i]]=v
  reset(s.region)
  update().catch(fail)
}
function markMode(value){
  mark=value
  document.body.classList.toggle('marking',value)
  $('mark').setAttribute('aria-pressed',String(value))
}
async function measureWindows(f,angle){
  if(!f.images.skin||!['Front','Rear'].includes(angle))return null
  const im=new Image()
  im.src='data/'+f.images.skin
  await im.decode()
  const canvas=document.createElement('canvas')
  const result=[]
  for(const [name,boxes] of Object.entries(coverageBoxes(f.box))){
    let visible=0,total=0
    for(const [x,y,w,h] of boxes){
      canvas.width=w
      canvas.height=h
      const ctx=canvas.getContext('2d',{willReadFrequently:true})
      ctx.drawImage(im,-x,-y)
      const n=countCoverage(ctx.getImageData(0,0,w,h).data)
      visible+=n.visible
      total+=n.total
    }
    if(total)result.push({name,boxes,share:visible/total})
  }
  return result
}
function showWindows(ctx,p,scale){
  const el=p.get('.windows')
  el.hidden=!s.areas
  if(el.hidden)return
  if(!p.windows){el.textContent='Choose a front or rear body view to display the coverage windows.';return}
  const angle=s[angles[panels.indexOf(p)]]
  const shown=p.windows.filter(m=>!['Hips','Neckline','Waist'].includes(s.region)||m.name===s.region)
  el.textContent=shown.map(m=>(angle==='Rear'&&m.name==='Neckline'?'Upper back':m.name)+' '+pct(m.share)).join('  ·  ')+'  ·  Warm pixels inside the boxes'
  ctx.save()
  for(const {boxes} of shown){
    for(const box of boxes){
      ctx.strokeStyle='#142328'
      ctx.lineWidth=3/scale
      ctx.strokeRect(...box)
      ctx.strokeStyle='#ffce79'
      ctx.lineWidth=1.6/scale
      ctx.strokeRect(...box)
    }
  }
  ctx.restore()
}
function draw(){
  if(!panels)return
  $('areas').setAttribute('aria-pressed',String(!!s.areas))
  $('pixels').setAttribute('aria-pressed',String(!!s.native))
  for(const b of $('regions').children)b.setAttribute('aria-pressed',String(b.textContent===s.region))
  for(const [i,p] of panels.entries()){
    if(!p.image)continue
    const f=frame(i),c=p.canvas,ratio=devicePixelRatio
    const {width:w,height:h}=c.getBoundingClientRect()
    if(!w||!h)continue
    c.width=Math.round(w*ratio)
    c.height=Math.round(h*ratio)
    const v=p.v=viewport(s,i,f,rows[i].kind,w,h,ratio)
    const ctx=c.getContext('2d')
    ctx.fillStyle=['colour','skin'].includes(s[channels[i]])?'white':'black'
    ctx.fillRect(0,0,c.width,c.height)
    ctx.imageSmoothingEnabled=v.scale*ratio<1
    ctx.imageSmoothingQuality='high'
    if(s.native){v.left=Math.round(v.left*ratio)/ratio;v.top=Math.round(v.top*ratio)/ratio}
    ctx.setTransform(ratio*v.scale,0,0,ratio*v.scale,v.left*ratio,v.top*ratio)
    ctx.drawImage(p.image,0,0)
    showWindows(ctx,p,ratio*v.scale)
    p.dot.hidden=s.on!==names[i]
    if(!p.dot.hidden){
      p.dot.style.left=v.left+(s.mx+.5)*v.scale+'px'
      p.dot.style.top=v.top+(s.my+.5)*v.scale+'px'
    }
    const label=[p.image.width+' × '+p.image.height+' px',(ratio*v.scale).toFixed(2)+'×']
    if(f.face)label.push('Mouth '+Math.round(f.face.mouth)+' px','Eyes '+Math.round(f.face.pupil)+' px')
    if(f.skin)label.push(pct(f.skin)+' warm pixels')
    if(f.profile)label.push('Peak '+f.profile.peak+'% down','Projection '+(f.profile.prominence*rows[i].inputs.height).toFixed(1)+' mm*')
    if(f.depthIoU)label.push('Map overlap '+pct(f.depthIoU)+' / '+pct(f.normalIoU))
    p.get('.readout').textContent=label.join(' · ')
  }
  $('status').textContent=s.on?s.on.toUpperCase()+' · pixel '+s.mx+', '+s.my:s.native?'Source pixels · display zoom':'Linked framing · '+s.region
  save()
}
function setup(i){
  const el=$('panel').content.firstElementChild.cloneNode(true)
  $('cards').append(el)
  const get=sel=>el.querySelector(sel),canvas=get('canvas')
  const p={get,canvas,dot:get('i')}
  get('strong').textContent=names[i].toUpperCase()
  get('a').textContent=s[names[i]].slice(0,8)+' ↗'
  get('a').href='data/'+s[names[i]]+'.json'
  const entries=Object.entries(catalog[s.person]).map(([role,entry])=>[role,entry.title])
  if(catalog[s.person][rows[i].role]?.key!==s[names[i]])entries.unshift(['history',title(rows[i].role)+' · saved'])
  options(get('.pick'),entries,entries[0][0]==='history'?'history':rows[i].role,k=>choose(i,k))
  let drag
  canvas.onpointerdown=e=>{
    if(mark){
      const x=Math.floor((e.offsetX-p.v.left)/p.v.scale), y=Math.floor((e.offsetY-p.v.top)/p.v.scale)
      if(x<0||y<0||x>=p.image.width||y>=p.image.height)return
      clear()
      Object.assign(s,{mx:x,my:y,on:names[i]})
      markMode(false)
      $('annotation').hidden=false
      $('note').focus({preventScroll:true})
      draw()
      return
    }
    canvas.setPointerCapture(e.pointerId)
    drag=[e.clientX,e.clientY]
  }
  canvas.onpointermove=e=>{
    if(!drag)return
    const dx=(e.clientX-drag[0])/(p.v.scale*p.v.span),dy=(e.clientY-drag[1])/(p.v.scale*p.v.span)
    for(const j of e.shiftKey?[i]:[0,1]){
      s[j?'X':'x']-=dx
      s[j?'Y':'y']-=dy
    }
    drag=[e.clientX,e.clientY]
    draw()
  }
  canvas.onlostpointercapture=canvas.onpointerup=canvas.onpointercancel=()=>{drag=null}
  canvas.onwheel=e=>{
    e.preventDefault()
    const delta=Math.exp(-clamp(e.deltaY,-150,150)*.002)
    for(const j of e.shiftKey?[i]:[0,1]){
      const k=j?'Z':'z',prev=s[k]
      s[k]=clamp(prev*delta,.05,250)
      const scale=(1-prev/s[k])/(p.v.span*p.v.scale)
      s[j?'X':'x']+=(e.offsetX-canvas.clientWidth/2)*scale
      s[j?'Y':'y']+=(e.offsetY-canvas.clientHeight/2)*scale
    }
    draw()
  }
  return p
}
async function update(){
  const rev=++revision
  $('copy').disabled=true
  const images=await Promise.all(rows.map(async(row,i)=>{
    const p=panels[i],f=frame(i)
    if(!f||!Object.hasOwn(f.images,s[channels[i]]))throw Error('Unavailable view or channel')
    options(p.get('.view'),row.views.map(k=>[k,k]),s[angles[i]],v=>useView(i,v))
    options(p.get('.channel'),Object.keys(f.images).map(k=>[k,k==='skin'?'Skin proxy':k==='canonical'?'Decoded normals':title(k)]),s[channels[i]],v=>{
      s[channels[i]]=v
      update().catch(fail)
    })
    const film=p.get('.film')
    film.replaceChildren()
    film.style.setProperty('--count',row.views.length)
    for(const k of row.views){
      const b=button(film,k,()=>useView(i,k),k===s[angles[i]])
      const image=new Image()
      image.src='data/'+row.frames[k].thumb
      image.alt=''
      b.prepend(image)
    }
    const image=new Image()
    image.src='data/'+f.images[s[channels[i]]]
    await image.decode().catch(()=>{throw Error('Missing pixels '+image.src)})
    return {image,windows:await measureWindows(f,s[angles[i]])}
  }))
  if(rev!==revision)return
  images.forEach((im,i)=>Object.assign(panels[i],im))
  draw()
  $('copy').disabled=false
}
const studies={
  contour:['2.1   /   V-shaped masks','zones','contour','Front','Fit','Can we expose the neckline and hips while keeping the back clear?',
    'Same eight face guides. A uses broad masks. B specifies a V neckline and higher leg openings as colour attributes. Use Coverage, Neckline and Hips to check the local change. Turn to Left and Right for apparent shape.'],
  back:['2.1   /   Back coverage','recut','contour','Rear','Fit','What did the swimwear hide?',
    'The edit on A restores a narrow back band. B leaves the shoulder blades and back clear. Compare the hip windows. A close match between left and right silhouettes cannot certify natural shape.'],
  contours:['2.1   /   Shape at rest','zones','contour','Left','Torso','Check the lower contour in both profiles',
    'Look at the downward turn and transition into the ribs, then switch to Right. All proportions are generated. Forward extent also depends on the abdomen reference point, framing and pose.'],
  revisedface:['2.3   /   Edited face','zones','recut','Front','Face','Which marks carry through an edit?',
    'The edited sheet overlaps the original outlines by 99.5% on average. The eyes and lips are close, but look at the cheek and forehead at native resolution. Fine cheek correlation is only 0.28.'],
  rawslopes:['2.5   /   From depth','zonemaps','zoneslope','Front','Torso','What is lost in a slope computed from depth?',
    'A is predicted from colour. B fits a local slope across the same depth field with a 6 mm radius. Banding and noise get amplified. A derivative shares every depth error.','normal','normal'],
  recutslope:['2.5   /   Redraw fields','recutmaps','recutslope','Front','Torso','Does depth have enough detail for a normal map?',
    'The colour and range pixels match exactly. A is the separate normal prediction. B is derived from the depth in this same view. Select Hips or Rear for residual edges.','normal','normal'],
  vnormal:['2.1   /   V mask slope','contourslope','contourslope','Front','Torso','Does the V leave a slope change?',
    'The independent normal request failed. B shows a local slope computed from depth at 6 mm radius. Noise and banding are amplified, so this diagnostic cannot independently verify shape.','colour','normal'],
  vdepth:['2.1   /   V mask depth','contourslope','contourslope','Left','Torso','Check the external contour against the depth field',
    'Compare the silhouette and the turn into the ribs. Treat the field as a relative estimate. A smooth surface can still reflect support from a garment.','colour','depth'],
  cut:['2.1   /   Neckline','zones','beach','Front','Torso','What changes with a V neckline?',
    'Same eight face guides, camera requests and pose. Compare coverage down the centre of the chest, then select Hips and Rear. Camera, proportions and skin can still drift.'],
  revised:['2.1   /   Revise colour','zones','recut','Front','Hips','Can the cut change while the body stays fixed?',
    'B saw A and was asked to change only the blue regions. Look at the leg openings, waist and fingers, then the neckline. The concealed colour in A is unknown. A new pattern on B is a prediction.'],
  beach:['2.1   /   Draw or revise','beach','recut','Front','Fit','Two ways to ask for the same cut',
    'A starts from eight head views. B starts from the broad colour masks and requests the same swimwear as A. Compare the neckline, rear coverage, waist, face and profiles.'],
  maskdepth:['2.1   /   Mask depth','zonemaps','zonemaps','Front','Torso','Does the boundary leave a step in depth?',
    'A and B use the same camera grid. Compare across the top edge of the blue, then at the waist and hips. Subtle shading can conceal a jump.','colour','depth'],
  masknormal:['2.1   /   Mask slope','zonemaps','zonemaps','Front','Torso','Do colour edges become ridges?',
    'Only the channel changes between panels. Look for an imprint of the upper edge and side of the blue region. A natural change of slope under the chest can coincide with a colour edge.','colour','normal'],
  previous:['2.1   /   Swimsuit to masks','core','zonemaps','Left','Torso','What shape survives in the fields?',
    'Smoothing instructions are the same in both requests. Compare the turn under the chest, upper edge, shoulder and waist. These are relative depth predictions.','depth','depth'],
  scan:['2.1   /   Scanwear','multi','scan','Left','Torso','Does a scan brief change the profile?',
    'Same eight head guides, build, pose and cameras. Compare the lower turn of the chest, shoulder straps and waistband with the original swimsuit. Switch to Rear to see what the scanwear hides.'],
  masks:['2.1   /   Colour masks','scan','zones','Rear','Fit','Where can colour coverage replace scanwear?',
    'The scanwear prompt asks for soft, non-forming pieces. The other specifies two opaque regions in the colour channel. Check the back, waist and upper legs. Switch to Skin proxy to see the estimate.'],
  profile:['2.1   /   Scan profile','scan','zones','Left','Torso','Does the lower contour survive?',
    'Look at the underside of the chest, the transition to the ribs and the abdomen. A larger projection on its own does not indicate a more accurate body. Both samples have the same head guides.'],
  approach:['2.1   /   Baseline to masks','multi','zones','Front','Fit','Inspect the whole body',
    'The original digital swimsuit beside colour masks. Check for changes in pose, contour, identity and visible skin before choosing a version.'],
  smoothness:['2.1   /   Seam check','scanmaps','zonemaps','Rear','Torso','What remains of the garment?',
    'Both measurement passes ask for a smooth continuous mannequin surface. Compare the normal directions and then depth around the shoulder blades, waist and sides.','canonical','normal'],
  angled:['2.3   /   Diagonal faces','multi','head','L 45','Face','How well does the angled head survive?',
    'Compare the nose, cheek contour and near eye with the same direction from the close sheet. Switch to Front for a pupil-centred comparison. Source angles are requests. They can differ.'],
  anchors:['2.3   /   One or eight anchors','fine','multi','Front','Face','Can more head angles prevent drift?',
    'Same body prompt with one front reference on A and an eight-cell head sheet on B. Check both obliques, then change to Hand to see where the pose changed.'],
  range:['2.5   /   Depth scale','fine-detail','scaled-detail','Palm','Fit','Can the prompt calibrate distances?',
    'The same pixels appear in both requests. A asks for a metre-wide depth range. B asks for 9 levels per centimetre. Neither scale is measured. Compare with the thumb edge before accepting distances.','depth','depth'],
  cast:['2.3   /   Body and face','fine','head','Front','Face','Is it the same person at both scales?',
    'Pupil spacing sets the zoom. Check the nose, lip line, shape of the jaw and marks on both cheeks. Turn to a profile to inspect the silhouette. Use the close sheet for face detail. Hair and eyebrows are excluded.'],
  texture:['2.4   /   Cheek samples','fine','head','Front','Cheek','Where does repeated detail end?',
    'One full figure beside the retained close view. Compare the pattern of freckles and creases. More pixels can contain new texture without repeating any particular pore. The head supplies one pigment reference.'],
  half:['2.5   /   Field resolution','half','fine','Front','Hand','How many map pixels are useful?',
    'Same 8K source, identical conditioning bytes and prompt. A uses half-size fields with a downsampled colour grid. Compare the finger boundaries and slopes. A rough fit may miss the benefit of finer sampling. The raw X direction was reversed on A. The decoded version is selected.','canonical','normal'],
  detail:['2.4   /   Handedness','fine-extremities','fine-detail','Palm','Fit','Two close-ups conditioned on the same body',
    'A asks for the right hand. B specifies which side of the image contains the thumb and big toe. Compare the thumb, knuckles, creases, then select the sole.'],
  maps:['2.1   /   Ignore garment edges','swim','smooth','Rear','Torso','Do straps become geometry?',
    'Same source pixels. The smooth pass removes the clasp and reduces the median normal jump across the rear edges from 17.2° to 1.8°. Raw red is reversed on B. Invert that channel for fitting. Hidden shape remains an estimate.','normal','normal'],
  camera:['2.2   /   View count','ten','orbit','Front','Fit','What do more cameras buy?',
    'The ten-view trial includes two pitched views with uncertain foreshortening. Eight level views give the hands more room. Follow the links to see what the solver loses at the wrists and what known cameras recover.'],
  budget:['2.5   /   Subscription pilot','subscription','body','Front','Face','How much detail fits on the subscription sheet?',
    'One Antigravity result at 1,344 × 756 versus the same text through the API. About 22 versus 75 pixels span the mouth. Compare the wrists front and rear. The subscription pilot tests layout, with no identity image or matched aspect ratio.'],
  resolution:['2.4   /   Body resolution','atlas','fine','Front','Hand','Sampling and pose both matter',
    'Same prompt, same head. B has twice the linear resolution. A also rotates the palms inward. Check the same fingers from behind and in profile. The two generations cannot isolate the effect of resolution alone.'],
  coverage:['2.1   /   Coverage','matched','shaded','Left','Torso','Where does the chest turn under?',
    'Same head and body brief. The sports top adds a band and holds the silhouette higher. The blue panels leave a lower turn into the ribcage. Both shapes are generated. Compare the other profile and the front.'],
  skin:['2.1   /   Exposed skin','shaded','paint','Rear','Fit','What remains hidden?',
    'Compare the upper back, waist and upper legs. Switch to Skin proxy to exclude most of the blue. The mask is a colour test and can select lips and eyes. Covered skin stays unknown.'],
  material:['2.1   /   Surface cues','panels','shaded','Front','Torso','A clear profile can still lack depth cues',
    'The flat panel loses gradient information. The shaded one reveals separate forms. A shadow below a form can also mislead a depth estimate.'],
  extra:['2.2   /   Additional cameras','fine','fine-check','L 135','Fit','Where is the camera?',
    'On the right the request was 155°. The face turns to the other side. Allowing the opposite direction raised outline overlap from 71% to 85%. Check High and Low for foreshortening. These views never entered the geometry fit.','colour','colour','L 155'],
  stance:['2.2   /   Stance','atlas','wide','Front','Fit','What does a larger angle at the shoulder change?',
    'A asks for 26 degrees and B for 45. Inspect the gaps under the arms, then the palms and shoulders. B has more room at the sides, fewer pixels down the body and still turns the palms inward.'],
  sampling:['2.2   /   Coverage vs detail','shaded','orbit','Front','Face','Sharing pixels with obliques',
    'At the same requested image size the extra row costs samples across each feature. Both layouts use the same head tile. Try Hand and Feet, then inspect an oblique on B.'],
  likeness:['2.3   /   Identity','body','guided','Front','Face','Changing the anchor',
    'The first four-view generation uses words alone. The second adds a hairless head tile. Compare to the head sheet, especially the chin, eye spacing and nose.'],
  digits:['2.4   /   Hand capture','fine','fine-extremities','Front','Other hand','How stable is a new close-up?',
    'Compare the left hand of the character on the right of the front image with the palm. The close-up requested the right hand and returned the left. Creases, nails and the sole suggest plausible detail. Do not copy new spots back to the body.','colour','colour','Palm'],
  close:['2.4   /   Native detail','orbit','head','Front','Cheek','Where does the extra detail come from?',
    'Aligned by the eyes. The wide view cannot verify individual pores in the native close-up. Use 1∶1 to see the actual sampling difference.']
}
function openStudy(k){
  const [,a,b,u,region,,,l,r,v=u]=studies[k]
  const set=catalog[s.person]
  navigate({person:s.person,study:k,a:set[a].key,b:set[b].key,u,v,region,l,r})
}
async function start(){
  catalog=await json('catalog.json')
  s=parse(location.search)
  s.person??=catalog.orla?'orla':Object.keys(catalog)[0]
  if(!Object.hasOwn(catalog,s.person))throw Error('Missing local character '+s.person)
  const set=catalog[s.person]
  const available=Object.keys(studies).filter(k=>(k!=='half'||s.person==='orla')&&set[studies[k][1]]&&set[studies[k][2]])
  if(!s.a){
    const first=s.study||(available.includes('contour')?'contour':available.includes('cast')?'cast':available[0])
    if(first){
      if(!available.includes(first))throw Error('Unavailable comparison '+first)
      const [,a,b,u,region,,,l='colour',r='colour',v=u]=studies[first]
      Object.assign(s,{study:first,a:set[a].key,b:set[b].key,u,v,region,l,r})
    }else{
      const k=Object.values(set)[0]
      Object.assign(s,{a:k.key,b:k.key,u:k.views[0],v:k.views[0]})
    }
  }
  rows=await Promise.all(names.map(k=>json('data/'+s[k]+'.json')))
  if(rows.some(r=>r.name!==s.person))throw Error('Wrong subject for requested build')
  for(const name of Object.keys(catalog))button($('people'),title(name),()=>navigate({person:name}),name===s.person)
  const study=studies[s.study]
  if(study&&(study[1]!==rows[0].role||study[2]!==rows[1].role))throw Error('Wrong study for selected builds')
  options($('finding'),[['','Choose a comparison'],...available.map(k=>[k,studies[k][0]])],s.study,k=>{if(k)openStudy(k)})
  $('topic').textContent=study?.[5]||'Inspect the source pixels'
  $('reason').textContent=study?.[6]||'Pick any two references. Selecting an angle changes both panels when available. Choose different channels to check registration. All map values are predictions.'
  if(s.person==='orla'){
    for(const [text,href] of [
      ['4 vs 8 known','/sculpt/?a=dd50a6319ca09d9ce61f9160b9b6b14e51d38812433cd50e5612cf60cad4fd18&b=fd6c4e19e4eb6765257439fa0d758e58f2ecba088178f373a07f7e5d460dc1e9&v=10&mode=errors&source=mask'],
      ['8 vs 10 known','/sculpt/?a=58ba929c145b294d0c85aa0a7135917842d3ad0b61f6bc13e5e6b645cea75e7c&b=922a583b131f063da8cec72d8c0b35f212170fe3d6e358c7e500cdc61f630a0a&v=11&mode=depth&source=depth'],
      ['4 vs 6 generated','/sculpt/?a=ffcf1e85067dd0a87595a55079c214bb48010cc3c4f9f38e082376bb1d9aa9e9&b=8aad634176f06f9132ae60159144a7e79b3ac45282dba1e6fe3e47bdf14cb1d9&v=7&mode=errors&source=mask'],
      ['New rear view','/sculpt/?a=50193e9360c94cef79e87bf1a3e77aa4c539d71b3ad2dd366bee1d4933d48e26&b=cbc53201092d1ecf32aafd7878737b31f58c1c20784ac991fd6659debb491e18&v=1&mode=errors&source=mask'],
      ['New low view','/sculpt/?a=52e006d4ceb2063be5ddc65e7b86783699acd6bd021c275f621c58bf96624f66&b=eb0a67b5920313a2c3eaacd4e54fc8201ce0b530acf5e7452c27ffb4a780c493&v=3&mode=errors&source=mask'],
      ['Wrist loss','/sculpt/?a=90ce1f0816ecf4264708fc096eed221791228eacce1c5b066abf2e593370e57d&b=b1163492851a40802bb519860661c44228900e49d5b502914e96b3a679b0fa55&mode=errors&source=mask']
    ]){
      const a=document.createElement('a')
      a.href=href
      a.textContent=text+' ↗'
      $('links').append(a)
    }
  }
  $('sync').setAttribute('aria-pressed',String(!s.free))
  $('sync').onclick=()=>{
    s.free=s.free?null:'1'
    $('sync').setAttribute('aria-pressed',String(!s.free))
    save()
  }
  for(const r of regions)button($('regions'),r,()=>{reset(r);draw()})
  for(const row of rows){
    const p=document.createElement('p'),t=row.stats
    const a=Object.hasOwn(t,'spread')?'Height spread '+pct(t.spread)+' · Front / reflected rear '+pct(t.facing)+' · Mirrored profiles '+pct(t.sides)+'. *Projection is the maximum forward extent between 24 and 33.5% down the body measured from the front contour at 38%, scaled by design height. Pose, perspective and abdomen shape all affect it.':'Face comparisons centre on detected pupils where available. Poses and scale can drift.'
    const source=row.inputs.normalSource?' Normal map calculated from depth · '+row.inputs.normalSource+'.':''
    p.textContent=row.size.join(' × ')+' original · '+a+source+' Source SHA-256 '+row.inputs.files.colour
    $('metrics').append(p)
  }
  document.querySelector('main').hidden=false
  panels=[0,1].map(setup)
  $('areas').onclick=()=>{s.areas=s.areas?null:'1';draw()}
  $('pixels').onclick=()=>{s.native=s.native?null:1;s.z=s.Z=1;draw()}
  $('reset').onclick=()=>{reset();clear();draw()}
  $('mark').onclick=()=>markMode(!mark)
  $('clear').onclick=()=>{clear();draw()}
  $('annotation').hidden=!s.on
  for(const k of ['note','cause']){
    $(k).value=s[k]||''
    $(k).oninput=()=>{s[k]=$(k).value;save()}
  }
  $('copy').onclick=async()=>{
    save()
    try{await navigator.clipboard.writeText(location.href);$('copy').textContent='Copied'}
    catch{$('copy').textContent='Copy address bar'}
    setTimeout(()=>$('copy').textContent='Copy link',1800)
  }
  window.addEventListener('resize',draw)
  await update()
  document.body.dataset.ready='true'
}
start().catch(fail)
