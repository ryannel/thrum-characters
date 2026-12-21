import {regions,clamp,parse,url,viewport} from './state.js'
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
  if(rows[1-i].views.includes(v))s[angles[1-i]]=v
  reset(s.region)
  update().catch(fail)
}
function markMode(value){
  mark=value
  document.body.classList.toggle('marking',value)
  $('mark').setAttribute('aria-pressed',String(value))
}
function draw(){
  if(!panels)return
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
    options(p.get('.channel'),Object.keys(f.images).map(k=>[k,k==='skin'?'Skin proxy':title(k)]),s[channels[i]],v=>{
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
    return image
  }))
  if(rev!==revision)return
  images.forEach((im,i)=>panels[i].image=im)
  draw()
  $('copy').disabled=false
}
const studies={
  coverage:['2.1   /   Coverage','matched','shaded','Left','Torso','Where does the chest turn under?',
    'Same head and body brief. The sports top adds a band and holds the silhouette higher. The blue panels leave a lower turn into the ribcage. Both shapes are generated. Compare the other profile and the front.'],
  skin:['2.1   /   Exposed skin','shaded','paint','Rear','Fit','What remains hidden?',
    'Compare the upper back, waist and upper legs. Switch to Skin proxy to exclude most of the blue. The mask is a colour test and can select lips and eyes. Covered skin stays unknown.'],
  material:['2.1   /   Surface cues','panels','shaded','Front','Torso','A clear profile can still lack depth cues',
    'The flat panel loses gradient information. The shaded one reveals separate forms. A shadow below a form can also mislead a depth estimate.'],
  sampling:['2.2   /   Coverage vs detail','shaded','orbit','Front','Face','Sharing pixels with obliques',
    'At the same requested image size the extra row costs samples across each feature. Both layouts use the same head tile. Try Hand and Feet, then inspect an oblique on B.'],
  likeness:['2.3   /   Identity','body','guided','Front','Face','Changing the anchor',
    'The first four-view generation uses words alone. The second adds a hairless head tile. Compare to the head sheet, especially the chin, eye spacing and nose.'],
  close:['2.4   /   Native detail','orbit','head','Front','Cheek','Where does the extra detail come from?',
    'Aligned by the eyes. The wide view cannot verify individual pores in the native close-up. Use 1∶1 to see the actual sampling difference.']
}
function openStudy(k){
  const [,a,b,u,region]=studies[k]
  const set=catalog[s.person]
  navigate({person:s.person,study:k,a:set[a].key,b:set[b].key,u,v:u,region})
}
async function start(){
  catalog=await json('catalog.json')
  s=parse(location.search)
  s.person??=catalog.orla?'orla':Object.keys(catalog)[0]
  if(!Object.hasOwn(catalog,s.person))throw Error('Missing local character '+s.person)
  const set=catalog[s.person]
  const available=Object.keys(studies).filter(k=>set[studies[k][1]]&&set[studies[k][2]])
  if(!s.a){
    const first=s.study||available[0]
    if(first){
      if(!available.includes(first))throw Error('Unavailable comparison '+first)
      const [,a,b,u,region]=studies[first]
      Object.assign(s,{study:first,a:set[a].key,b:set[b].key,u,v:u,region})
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
  for(const r of regions)button($('regions'),r,()=>{reset(r);draw()})
  for(const row of rows){
    const p=document.createElement('p'),t=row.stats
    const a=Object.hasOwn(t,'spread')?'Height spread '+pct(t.spread)+' · Front / reflected rear '+pct(t.facing)+' · Mirrored profiles '+pct(t.sides)+'. *Projection is the maximum forward extent between 24 and 33.5% down the body measured from the front contour at 38%, scaled by design height. Pose, perspective and abdomen shape all affect it.':'Face comparisons centre on detected pupils where available. Poses and scale can drift.'
    p.textContent=row.size.join(' × ')+' original · '+a+' Source SHA-256 '+row.inputs.files.colour
    $('metrics').append(p)
  }
  document.querySelector('main').hidden=false
  panels=[0,1].map(setup)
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
