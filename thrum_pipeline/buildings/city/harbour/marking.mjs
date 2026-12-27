// Bundled with projection.mjs into a single page. No network or browser storage.
const $=id=>document.getElementById(id)
const {spec,name}=JSON.parse($('data').textContent)
const initial=spec.limits
const [w,h]=spec.source_px
const W=spec.markup_width, H=W*h/w
const source=$('source')
await source.decode()
const photo=$('photo'), wall=$('wall')
const g=photo.getContext('2d'), ctx=wall.getContext('2d')
const small=document.createElement('canvas')
small.width=source.naturalWidth
small.height=source.naturalHeight
const input=small.getContext('2d')
input.drawImage(source,0,0)
const pixels=new Uint32Array(input.getImageData(0,0,small.width,small.height).data.buffer)
const clean=document.createElement('canvas')
const labels=['Left at ground','Right at ground','Upper left','Upper right']
const keys=['mode','span','height','kit','basis','bays','count']
const rounded=x=>Math.round(x*10000)/10000
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x))
const lot=i=>'H'+String(i+1).padStart(2,'0')
const history=[]
let points=[], divs=[], patterns=[], aperture=0, dragging=null, wallDrag=null
let map, edited, cacheKey=''
const count=()=>$('mode').value==='datum'?4:2
const span=()=>Number($('span').value)
const high=()=>Number($('height').value)
const ready=()=>points.length===count() && points.every(p=>p?.length===2 && p.every(Number.isFinite))
const snapshot=()=>structuredClone({points,divs,patterns,settings:keys.map(id=>$(id).value),shared:$('shared').checked})
function remember(){
  history.push(snapshot())
  if(history.length>90)history.shift()
  $('undo').disabled=false
}
function undo(){
  if(!history.length)return
  const state=history.pop()
  ;({points,divs,patterns}=state)
  keys.forEach((id,i)=>{$(id).value=state.settings[i]})
  $('shared').checked=state.shared
  $('undo').disabled=history.length===0
  refresh()
}
function restore(){
  $('span').value=initial.frontage??''
  $('mode').value=initial.datum||!initial.projection?'datum':initial.projection==='flat'?'flat':'auto'
  $('height').value=initial.datum?.height??''
  $('kit').value=spec.rules.kit || (spec.rules.rows?'canal':'georgian')
  $('basis').value=initial.scale_basis||''
  $('shared').checked=!!spec.rules.continuous
  points=structuredClone([...(initial.baseline||[]),...(initial.datum?.top||[])])
  divs=[...(spec.rules.divisions||[])]
  patterns=spec.rules.rows?.map(r=>r.join(' '))||['3 3']
  $('bays').value=patterns[0]
  $('count').value=spec.rules.rows?.length||5
  refresh()
}
function controls(){
  const target=$('pointGrid')
  target.replaceChildren()
  labels.slice(0,count()).forEach((name,i)=>{
    const row=document.createElement('div')
    const label=document.createElement('small')
    label.textContent=(i+1)+' · '+name
    row.append(label)
    ;['x','y'].forEach((axis,j)=>{
      const item=document.createElement('input')
      item.type='number'
      item.step='any'
      item.min=0
      item.max=j?H:W
      item.value=points[i]?.[j]??''
      item.setAttribute('aria-label',name+' '+axis)
      item.id='point'+i+axis
      item.placeholder=axis
      item.addEventListener('change',()=>{
        remember()
        while(points.length<=i)points.push([null,null])
        points[i][j]=item.value===''?null:Number(item.value)
        refresh(false)
      })
      row.append(item)
    })
    target.append(row)
  })
}
function table(){
  const target=$('houseRows')
  target.replaceChildren()
  patterns.forEach((pattern,i)=>{
    const row=target.insertRow()
    row.insertCell().textContent=lot(i)
    const input=document.createElement('input')
    input.value=pattern
    input.setAttribute('aria-label',lot(i)+' bays')
    input.addEventListener('input',()=>{
      remember()
      patterns[i]=input.value
      validate()
    })
    row.insertCell().append(input)
    row.insertCell().className='width'
    const last=row.insertCell()
    if(i>0){
      const merge=document.createElement('button')
      merge.textContent='−'
      merge.setAttribute('aria-label','Merge '+lot(i)+' into previous house')
      merge.addEventListener('click',()=>{
        remember()
        patterns.splice(i,1)
        divs.splice(i-1,1)
        $('count').value=patterns.length
        refresh()
      })
      last.append(merge)
    }
  })
}
function makeMarks(){
  if(!ready())throw Error('Mark '+labels[aperture].toLowerCase()+'.')
  if(points.some(([x,y])=>x<0||x>W||y<0||y>H))throw Error('Keep each mark inside the photograph.')
  if((points[1][0]-points[0][0])*w/W<128)throw Error('Use at least 128 source pixels along the ground.')
  if(count()===4 && points.slice(2).some((p,i)=>(points[i][1]-p[1])*w/W<=8))
    throw Error('Mark both height points above their ground points.')
  if(!map)throw Error('Check the position and scale of the wall.')
  if(!$('basis').value.trim())throw Error('Describe the source or assumption behind your scale.')
  const rows=checkBays(patterns,$('shared').checked)
  const limits={
    projection:$('mode').value==='flat'?'flat':'perspective',
    frontage:span(),scale_basis:$('basis').value.trim(),baseline:points.slice(0,2),
  }
  if(count()===4)limits.datum={height:high(),top:points.slice(2)}
  const rules={divisions:divs,rows}
  if($('kit').value==='georgian')rules.kit='georgian'
  if($('shared').checked)rules.continuous=true
  if(spans().some((v,i)=>!Number.isFinite(v)||v<=0||($('mode').value!=='auto'&&(v<2.5995||v>22.0005))))
    throw Error('Set divisions so every house is 2.6–22 m wide. Check the frontage.')
  return {...spec,limits,rules}
}
function report(text,ok=false){
  $('result').textContent=text
  $('result').dataset.ok=String(ok)
  $('save').disabled=$('download').disabled=!ok
}
function validate(){
  try{
    edited=makeMarks()
    const n=edited.rules.rows.flat().reduce((a,b)=>a+b,0)
    report(patterns.length+' houses · '+n+' upper windows · '+span()+' m',true)
  }catch(e){edited=null;report(e.message)}
}
const bounds=()=>[0,...divs.map(x=>map.along(x)),span()]
function spans(){
  const b=bounds()
  return b.slice(1).map((v,i)=>v-b[i])
}
function drawPhoto(){
  const fx=photo.width/W, fy=photo.height/H
  const s=photo.width/Math.max(300,photo.clientWidth)
  g.drawImage(source,0,0,photo.width,photo.height)
  g.lineJoin='round'
  g.font='bold '+Math.round(12*s)+'px system-ui'
  g.textAlign='center'
  g.textBaseline='middle'
  function line(a,b,colour,weight){
    g.beginPath()
    g.moveTo(a[0]*fx,a[1]*fy)
    g.lineTo(b[0]*fx,b[1]*fy)
    g.lineWidth=(weight+1.6)*s
    g.strokeStyle='#11231eed'
    g.stroke()
    g.lineWidth=weight*s
    g.strokeStyle=colour
    g.stroke()
  }
  const exists=i=>points[i]?.every(Number.isFinite)
  if(exists(0)&&exists(1))line(points[0],points[1],'#ffde84',2)
  if(exists(2)&&exists(3))line(points[2],points[3],'#7cf7e1',2)
  if(map){
    for(const x of bounds())line(map.point(x,0),map.point(x,23),'#fffdec',1.25)
  }
  points.forEach(([x,y],i)=>{
    if(!exists(i))return
    const px=x*fx,py=y*fy
    g.beginPath()
    g.arc(px,py,9.5*s,0,Math.PI*2)
    g.fillStyle=i<2?'#ffde84':'#7cf7e1'
    g.fill()
    g.lineWidth=1.6*s
    g.strokeStyle='#17362d'
    g.stroke()
    g.fillStyle='#132a22'
    g.fillText(i+1,px,py+.5*s)
  })
}
function rectify(){
  // Nearest-pixel preview only. Python always measures the original image.
  const key=JSON.stringify([points,span(),high()])
  if(key===cacheKey)return
  const ppm=Math.min(36,1900/span())
  wall.width=clean.width=Math.round(ppm*span())
  wall.height=clean.height=Math.round(ppm*23)
  const fg=clean.getContext('2d')
  const im=fg.createImageData(clean.width,clean.height)
  const result=new Uint32Array(im.data.buffer)
  for(let y=0,k=0;y<im.height;y++){
    const z=23*(1-(y+.5)/im.height)
    for(let x=0;x<im.width;x++,k++){
      const [u,v]=map.point(span()*(x+.5)/im.width,z)
      const i=Math.floor(u*small.width/W),j=Math.floor(v*small.height/H)
      if(i>=0&&i<small.width&&j>=0&&j<small.height)result[k]=pixels[j*small.width+i]
    }
  }
  fg.putImageData(im,0,0)
  cacheKey=key
}
function reflect(){
  drawPhoto()
  const widths=map?spans():[]
  document.querySelectorAll('.width').forEach((cell,i)=>{
    cell.textContent=widths.length?widths[i].toFixed(2):'—'
  })
  $('preview').hidden=!map
  $('split').disabled=!map
  if(!map)return
  rectify()
  const scale=wall.width/Math.max(300,wall.clientWidth)
  const coords=bounds().map(x=>wall.width*x/span())
  ctx.clearRect(0,0,wall.width,wall.height)
  ctx.drawImage(clean,0,0)
  ctx.textAlign='center'
  ctx.font='600 '+Math.round(12*scale)+'px system-ui'
  coords.forEach((p,i)=>{
    ctx.fillStyle='#132c22aa'
    ctx.fillRect(p-2*scale,0,4*scale,wall.height)
    ctx.fillStyle='#fffef5'
    ctx.fillRect(p-scale,0,2*scale,wall.height)
    if(i>0){
      const mid=(p+coords[i-1])*.5
      ctx.fillStyle='#1a433bf7'
      ctx.fillRect(mid-16*scale,2*scale,32*scale,21*scale)
      ctx.fillStyle='white'
      ctx.fillText(lot(i-1),mid,17*scale,30*scale)
    }
  })
}
function refresh(rebuild=true){
  $('mode').dataset.previous=$('mode').value
  if(rebuild){controls();table()}
  aperture=Array.from({length:count()},(_,i)=>i).find(i=>!points[i]?.every(Number.isFinite))??count()
  const auto=$('mode').value==='auto'
  $('high').hidden=count()!==4
  $('note').textContent=auto
    ?'This preview assumes equal scale across the wall. The fitter will estimate perspective from the image. Use four marks for reliable widths.'
    :count()===2?'Mark the ground at each end of the square-on view. The whole photo can be used if the ground is the bottom edge.'
    :'Pick one flat wall. The two upper marks must sit directly above the ground marks at the same real height.'
  $('prompt').textContent=aperture===count()?'Drag a numbered mark to adjust it.':(aperture+1)+' / '+count()+'   '+labels[aperture]
  map=null
  try{
    if(ready())map=wallProjection(points,span(),high())
    reflect()
    validate()
  }catch(e){edited=null;reflect();report(e.message)}
}
function eventPoint(ev){
  const r=photo.getBoundingClientRect()
  return [rounded(W*clamp((ev.clientX-r.left)/r.width,0,1)),Math.min(H,rounded(H*clamp((ev.clientY-r.top)/r.height,0,1)))]
}
photo.onpointerdown=ev=>{
  if(dragging!==null || ev.button!==0)return
  const [x,y]=eventPoint(ev)
  const dist=points.map(([u,v])=>Number.isFinite(u)&&Number.isFinite(v)?Math.hypot(u-x,v-y):Infinity)
  const old=dist.indexOf(Math.min(...dist))
  const id=old!==-1 && dist[old]*photo.clientWidth/W<15?old:aperture
  if(id>=count())return
  remember()
  dragging=id
  photo.setPointerCapture(ev.pointerId)
  points[id]=[x,y]
  refresh(false)
}
photo.onpointermove=ev=>{
  const p=eventPoint(ev)
  $('position').textContent=p.map(x=>x.toFixed(1)).join(' , ')
  if(dragging!==null){points[dragging]=p;refresh(false)}
}
photo.onpointerup=photo.onpointercancel=()=>{
  if(dragging!==null){dragging=null;controls()}
}
function along(ev){
  const r=wall.getBoundingClientRect()
  return clamp((ev.clientX-r.left)/r.width,0,1)*span()
}
function updateCut(i,u){
  const b=bounds()
  const next=clamp(u,b[i]+.1,b[i+2]-.1)
  divs[i]=rounded(map.point(next,0)[0])
  reflect()
  validate()
}
wall.onpointerdown=ev=>{
  if(!map||wallDrag!==null||ev.button!==0)return
  const target=along(ev)
  const b=bounds()
  const dist=b.slice(1,-1).map(x=>Math.abs(x-target))
  const nearest=dist.indexOf(Math.min(...dist))
  remember()
  if(nearest>=0&&dist[nearest]*wall.clientWidth/span()<=11)wallDrag=nearest
  else{
    wallDrag=b.findIndex(x=>x>=target)-1
    if(wallDrag<0)wallDrag=0
    divs.splice(wallDrag,0,rounded(map.point(target,0)[0]))
    patterns.splice(wallDrag+1,0,patterns[wallDrag])
    $('count').value=patterns.length
    table()
  }
  wall.setPointerCapture(ev.pointerId)
  updateCut(wallDrag,target)
}
wall.onpointermove=ev=>{if(wallDrag!==null)updateCut(wallDrag,along(ev))}
wall.onpointerup=wall.onpointercancel=()=>{wallDrag=null}
$('split').onclick=()=>{
  const n=Number($('count').value)
  if(!Number.isInteger(n)||n<1||n>60){report('Choose 1–60 houses.');return}
  remember()
  divs=Array.from({length:n-1},(_,i)=>rounded(map.point(span()*(i+1)/n,0)[0]))
  patterns=Array(n).fill($('bays').value)
  refresh()
}
$('copy').onclick=()=>{remember();patterns.fill($('bays').value);refresh()}
$('mode').onchange=()=>{
  const mode=$('mode').value
  $('mode').value=$('mode').dataset.previous
  remember()
  $('mode').value=mode
  points=points.slice(0,count())
  refresh()
}
for(const id of ['kit','span','height','basis','shared']){
  $(id).addEventListener('focus',remember)
  $(id).addEventListener('input',()=>refresh(false))
}
$('reset').onclick=()=>{remember();restore()}
$('again').onclick=()=>{remember();points=[];divs=[];patterns=[$('bays').value];refresh()}
$('undo').onclick=undo
window.addEventListener('keydown',e=>{
  if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='z'&&e.target.tagName!=='INPUT'){e.preventDefault();undo()}
})
for(const [id,n] of [['fit',1],['zoom',2],['more',4]]){
  $(id).onclick=()=>{
    for(const key of ['fit','zoom','more'])$(key).setAttribute('aria-pressed',String(key===id))
    const port=$('overview')
    const cx=(port.scrollLeft+port.clientWidth*.5)/port.scrollWidth
    const cy=(port.scrollTop+port.clientHeight*.5)/port.scrollHeight
    $('pane').style.width=100*n+'%'
    port.scrollLeft=cx*port.scrollWidth-port.clientWidth*.5
    port.scrollTop=cy*port.scrollHeight-port.clientHeight*.5
    reflect()
  }
}
function download(){
  if(!edited)return
  const uri=URL.createObjectURL(new Blob([JSON.stringify(edited,null,2)+'\n'],{type:'application/json'}))
  const item=document.createElement('a')
  item.download='frontage-marks.json'
  item.href=uri
  item.click()
  setTimeout(()=>URL.revokeObjectURL(uri),1500)
}
$('save').onclick=$('download').onclick=download
$('credit').textContent=spec.credit||''
for(const [id,field] of [['link','link'],['licence','license_url']]){
  if(/^https:\/\//.test(spec[field])){$(id).href=spec[field];$(id).hidden=false}
}
$('hash').textContent='Source SHA-256 · '+spec.image_sha256
$('photoName').textContent=name+' · '+w+' × '+h+' px'
$('units').textContent='Pixels from the top left at '+W+' px wide. Points stay in the original frame as you zoom.'
photo.width=small.width
photo.height=small.height
restore()
window.addEventListener('resize',reflect)
