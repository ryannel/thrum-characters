const $ = id => document.getElementById(id)
const data = JSON.parse($('record').textContent)
const {plate, review, frames} = data
const editable = Boolean(data.guide)
let draft = structuredClone(data.guide)
let active = 0, selected = 0, frame = 0, focus = null
let refit = new Set()
const history = []
const flags = review.points.filter(p => p.state !== 'observed').sort((a,b) => a.matched.length-b.matched.length)
const id = i => 'H' + String(i+1).padStart(2,'0')
const cuts = () => draft?.cuts || data.cuts
const key = () => id(active)
const house = () => draft?.houses[key()]
const start = () => cuts()[active]
const width = () => cuts()[active+1] - start()
const round = v => Math.round(v*1000)/1000
const add = (host,tag,label,cls) => {
  const a = document.createElement(tag)
  a.textContent = label || ''
  if(cls) a.className = cls
  host.append(a)
  return a
}
const option = (parent,text,value) => {
  const el=add($(parent),'option',text)
  el.value=value
  return el
}
const shade = {observed:'#63edb5',review:'#ffb747',inferred:'#eca6fd',added:'#98d5ff',matched:'#63edb5',unclear:'#ffb747',absent:'#c1ccc8'}
function credit(host,source) {
  host.replaceChildren()
  add(host,'span',source.credit || 'Local reference, rectified for study.')
  for(const [label,url] of [['Source',source.link],['Licence',source.license_url]]) {
    if(url && /^https?:\/\//i.test(url)){
      host.append(' · ')
      const a=add(host,'a',label)
      a.href=url
      a.target='_blank'
      a.rel='noopener noreferrer'
    }
  }
}
function note(group,v,label) {
  const part=add(group,'span')
  add(part,'strong',String(v))
  part.append(label)
}
function download() {
  const doc = editable ? structuredClone(draft) : review
  if(editable) for(const name of refit) delete doc.houses[name]
  const link=document.createElement('a')
  const url=URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)+'\n'],{type:'application/json'}))
  link.href=url
  link.download=editable?'guide.json':'evidence.json'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(url),1200)
}
$('save').onclick=download
$('heading').textContent=editable?'Edit the frontage':'Compare the photographs'
$('basis').textContent=plate.span+' m run  ·  '+(data.scale || 'assumed scale')
if (data.issues.length) {
  const box=$('hold')
  box.hidden=false
  add(box,'strong','Build paused')
  for(const entry of data.issues){
    const row=add(box,'div')
    const b=add(row,'button',entry.id)
    b.onclick=()=>choose(Math.max(0,cuts().findIndex((a,k)=>a<=entry.extent[0]&&entry.extent[0]<cuts()[k+1])))
    row.append(entry.reason)
  }
  add(box,'div','Save a guide and rerun to recheck these original flags.')
}
const totals=review.totals
if(!editable){
  for(const k of ['editor','finish','reset','undo']) $(k).hidden=true
  $('decisions').hidden=$('extra').hidden=false
  $('save').textContent='Export evidence'
  for(const [value,name] of [[frames.length,'photos'],[totals.openings,'openings'],[totals.supported,'matched again'],[totals.unsupported_flagged,'flags without another match']])note($('metrics'),value,name)
  for(const row of totals.views) {
    const tr=add($('gains'),'tr')
    for(const n of [row.view,row.matches,row.additional,row.additional_flagged])add(tr,'td',String(n))
  }
  for(const item of review.priorities){
    const p=add($('tasks'),'p')
    const b=add(p,'button',item.lot,'move')
    b.onclick=()=>inspect(flags.find(f=>f.id===item.slots[0]))
    p.append(' · '+item.reason+'. '+item.slots.length+' on upper '+(item.levels.length===1?'level ':'levels ')+item.levels.join(', ')+'.')
  }
  $('next').onclick=()=>inspect(flags[(flags.findIndex(x=>x.id===focus?.id)+1)%flags.length])
  $('next').disabled=!flags.length
}
const images = frames.map(({photo,credits},i)=>{
  option('frame', i===0 ? 'Original photograph' : 'Extra view '+i,i)
  credit(add($('allCredits'),'p'),credits)
  const im=new Image()
  im.src=photo
  return im
})
if(images.length===1) {
  $('frame').hidden=true
  $('allCredits').hidden=true
}
await Promise.all(images.map(im=>im.decode()))
function legend() {
  const box=$('legend')
  box.replaceChildren()
  let labels={observed:'Observed',review:'Review',inferred:'Inferred'}
  if(frame!==0) labels={matched:'Matched',unclear:'No match',absent:'No alignment'}
  else if(editable) labels.added='Edited'
  for(const [k,v] of Object.entries(labels)){
    const el=add(box,'span')
    add(el,'i').style.background=shade[k]
    el.append(v)
  }
}
function rowItems(h){
  const list=h?.rows ? h.rows.slice() : []
  if(h?.attic)list.push({x:[h.attic[0]],bottom:h.attic[1],width:h.attic[2],height:h.attic[3]})
  return list
}
function allPoints(){
  if(!editable) return review.points
  return cuts().slice(1).flatMap((_,i)=>{
    const lot=id(i)
    if(refit.has(lot)) return []
    return rowItems(draft.houses[lot]).flatMap((r,k)=>r.x.map((x,j)=>{
      const box=[x,r.bottom,r.width,r.height]
      const prev=review.points.find(p=>p.lot===lot && p.bay===j+1 && p.level===k+1 && Math.abs(data.cuts[i]-cuts()[i])<.001)
      if(prev && box.every((n,t)=>Math.abs(n-prev.box[t])<.001))return prev
      return {box,lot,state:'added',level:k+1,bay:j+1,matched:[],aligned:[]}
    }))
  })
}
function state(p){
  if(frame===0 || p.state==='added') return p.state
  return p.matched.includes(frame)?'matched':(p.aligned.includes(frame)?'unclear':'absent')
}
const toggled=k=>$(k).getAttribute('aria-pressed')==='true'
function elevation(canvas,left,right,local){
  const view=images[frame]
  const full=right-left
  const factor=Math.min(local?92:plate.ppm,4600/full)
  canvas.width=Math.round(full*factor)
  canvas.height=Math.round(plate.top*factor)
  const ctx=canvas.getContext('2d')
  ctx.drawImage(view,-left*factor,0,plate.span*factor,canvas.height)
  ctx.scale(factor,factor)
  ctx.translate(-left,plate.top)
  ctx.scale(1,-1)
  const edge=local?.043:Math.max(.042,.00175*plate.span)
  function bar(x,y,u,v,tint,weight) {
    ctx.strokeStyle=tint
    ctx.lineWidth=weight
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke()
  }
  if(toggled('boundaries')){
    cuts().forEach((x,i)=>{
      if(i===cuts().length-1)return
      const end=cuts()[i+1]
      const h=draft?.houses[id(i)]
      if(!local && active===i){
        ctx.fillStyle='rgba(12,27,42,.37)'
        ctx.fillRect(0,0,x,plate.top);ctx.fillRect(end,0,plate.span-end,plate.top)
      }
      const border=(i===active || i===active-1)?'#fffbe6':'#bde3ec'
      if(h && !refit.has(id(i)) && h.eave){
        const off=x+(h.attic?.[0] ?? (end-x)/2)
        const peak=h.apex||h.eave
        bar(x,h.eave,end,h.eave,border,.8*edge)
        const points=data.contours?.[h.crown]
        if(points && peak>h.eave)for(const sign of [-1,1]){
          const reach=Math.min(off-x,end-off)-.04
          const poly=points.map(([u,z])=>[off+sign*u*reach,h.eave+(peak-h.eave)*z])
          for(let j=1;j<poly.length;j++)bar(...poly[j-1],...poly[j],border,.85*edge)
        }
      }
      bar(x,0,x,plate.top,border,edge)
    })
    bar(plate.span,0,plate.span,plate.top,'#fffbe6',edge)
  }
  if(toggled('boxes')) for(const pt of allPoints()){
    const [u,b,w,h]=pt.box
    const ix=Number(pt.lot.slice(1))-1
    const a=cuts()[ix]+u-.5*w
    const chosen=editable?(local && active===ix && pt.level===selected+1):pt.id===focus?.id
    ctx.lineWidth=edge*1.65
    ctx.strokeStyle='rgba(0,0,0,.49)'
    ctx.strokeRect(a,b,w,h)
    ctx.lineWidth=edge
    ctx.strokeStyle=shade[state(pt)]
    ctx.strokeRect(a,b,w,h)
    if(chosen){
      ctx.fillStyle='rgba(255,255,255,.22)'
      ctx.fillRect(a,b,w,h)
      ctx.strokeStyle='#fff'
      ctx.strokeRect(a-.115,b-.115,w+.23,h+.23)
    }
  }
}
function draw(){
  legend()
  elevation($('overview'),0,plate.span,false)
  elevation($('crop'),start()-.21,start()+width()+.21,true)
  $('active').textContent=key()
  $('size').textContent=round(width())+' m'
  credit($('attribution'),frames[frame].credits)
  $('houses').replaceChildren()
  for(let i=0;i<cuts().length-1;i++){
    const b=add($('houses'),'button',id(i),i===active?'on':'')
    b.setAttribute('aria-pressed',String(i===active))
    b.onclick=()=>choose(i)
  }
  if(editable) editor()
  else evidence()
}
function choose(i){
  active=i;selected=0
  focus=flags.find(p=>p.lot===key()) || review.points.find(p=>p.lot===key())
  draw()
}
function inspect(p){
  if(!p)return
  active=Number(p.lot.slice(1))-1
  focus=p
  selected=p.level-1
  draw()
}
for(const name of ['boxes','boundaries']){
  $(name).onclick=()=>{$(name).setAttribute('aria-pressed',String(!toggled(name)));draw()}
}
for(const name of ['overview','crop']){
  const el=$(name)
  el.onclick=e=>{
    const rect=el.getBoundingClientRect()
    const ratio=Math.min(rect.width/el.width,rect.height/el.height)
    const col=(e.clientX-rect.x-rect.width*.5)/(ratio*el.width)+.5
    const row=(e.clientY-rect.y-rect.height*.5)/(ratio*el.height)+.5
    if(col<0||col>1||row<0||row>1)return
    const x=(name==='crop' ? start()-.21+col*(width()+.42) : col*plate.span)
    const floor=(1-row)*plate.top
    const i=cuts().findIndex((a,k)=>a<=x && cuts()[k+1]>x)
    if(i<0)return
    const item=allPoints().find(({box,lot})=>lot===id(i) && Math.abs(x-cuts()[i]-box[0])<box[2]/2+.13 && floor>box[1]-.13 && floor<box[1]+box[3]+.13)
    if(item)inspect(item);else choose(i)
  }
}
$('frame').onchange=()=>{frame=Number($('frame').value);draw()}
function evidence(){
  $('flagList').replaceChildren()
  for(const p of flags){
    const b=add($('flagList'),'button',p.id)
    b.setAttribute('aria-pressed',String(focus?.id===p.id))
    add(b,'span',p.matched.length?p.matched.length+(p.matched.length===1?' match':' matches'):'Check again')
    b.onclick=()=>inspect(p)
  }
  if(!focus)return
  const [x,b,w,h]=focus.box
  $('focus').textContent=focus.id
  $('flagInfo').textContent=(focus.flags?.join(', ') || 'Observed')+' · '+w+' × '+h+' m. '+focus.matched.length+' matches in '+focus.aligned.length+' aligned views.'
  $('thumbs').replaceChildren()
  images.forEach((im,k)=>{
    const missing=k && !focus.aligned.includes(k)
    const f=add($('thumbs'),'figure','',missing?'absent':'')
    const canvas=add(f,'canvas')
    canvas.width=300;canvas.height=300
    const ctx=canvas.getContext('2d')
    const span=Math.max(w,h)*1.61
    if(!missing){
      const size=span*plate.ppm
      ctx.drawImage(im,(start()+x)*plate.ppm-size/2,(plate.top-b-h*.5)*plate.ppm-size/2,size,size,0,0,300,300)
      ctx.lineWidth=3
      ctx.strokeStyle=k?(focus.matched.includes(k)?shade.matched:shade.unclear):shade[focus.state]
      ctx.strokeRect(150-w*150/span,150-h*150/span,w*300/span,h*300/span)
    }
    const label=k?'View '+k+' · '+(missing?'Unaligned':focus.matched.includes(k)?'Matched':'No match'):'Original · '+focus.state
    add(f,'figcaption',label)
    canvas.setAttribute('aria-label',label)
    if(!missing)canvas.onclick=()=>{$('frame').value=k;frame=k;draw()}
  })
}
const inputs=['sill','width','height','positions','count']
function editor(){
  const h=house()
  const rows=rowItems(h)
  selected=Math.max(0,Math.min(rows.length-1,selected))
  const row=rows[selected]
  const attic=Boolean(h?.attic && selected===h.rows.length)
  const pending=refit.has(key())
  $('undo').disabled=!history.length
  $('metrics').replaceChildren()
  const metrics=[[cuts().length-1,'houses'],[allPoints().length,'openings'],[refit.size,'to refit'],[history.length,'changes']]
  for(const [v,k] of metrics)note($('metrics'),v,k)
  $('row').replaceChildren()
  rows.forEach((v,j)=>option('row',j===h.rows.length?'Attic':'Upper '+(j+1),j))
  for(const field of $('editor').querySelectorAll('input,select,button'))field.disabled=pending
  for(const field of $('finish').querySelector('fieldset').querySelectorAll('input,select'))field.disabled=pending
  $('editorTitle').textContent=key()+' · '+(pending?'Pending refit':'Window rows')
  $('dirty').textContent=pending?'Save and rerun the guide to measure this frontage.':'Save the guide to replay these changes offline. The original scan stays intact.'
  $('cut').value=round(start()+width())
  $('location').value=round(start()+width()/2)
  $('cut').disabled=$('merge').disabled=active===cuts().length-2
  $('divide').disabled=width()<2*data.minimum
  $('location').disabled=$('divide').disabled
  const warning=[...data.issues,...data.reviewed].find(item=>item.extent?.[0]===start()&&item.extent?.[1]===cuts()[active+1])
  $('decision').hidden=!data.grid || !warning || pending || !h?.rows.length
  $('note').value=draft.decisions?.[key()]??''
  $('reason').textContent=warning?.reason||''
  $('messages').textContent=''
  if(!h){
    $('messages').textContent='New divisions need a fresh fit.'
    return
  }
  if(data.kit==='georgian'){
    $('crown').disabled=true
    $('stoop').max=5
    $('coat').options[1].textContent='Stone'
  }
  $('row').value=String(selected)
  for(const name of inputs)$(name).disabled=!row||pending
  $('row').disabled=$('drop').disabled=!row||pending
  $('count').disabled=!row||attic||pending
  $('count').min=selected===0?2:1
  $('apex').disabled=h.crown==='cornice'||pending
  $('attic').disabled=h.crown==='cornice'||pending
  $('attic').textContent=h.attic?'Remove attic sash':'Add attic sash'
  $('add').disabled=pending || h.rows.length>=5
  $('door').replaceChildren()
  h.rows[0]?.x.forEach((x,j)=>option('door',String(j+1),j))
  const properties={crown:h.crown,apex:h.apex,eave:h.eave,depth:h.depth,frameColour:h.frame,flowers:h.flowers,door:h.door,stoop:h.stoop,wall:'#'+h.wall,coat:h.coat,
    sill:row?.bottom,width:row?.width,height:row?.height,count:row?.x.length,positions:row?.x.join(', ')}
  for(const [k,v] of Object.entries(properties))$(k).value=v??''
  const alerts=[]
  if(data.kit==='georgian'&&(h.stoop>5 || h.rows[0]?.bottom<4.03)) alerts.push('Keep 1–5 steps and a first sill at least 4.03 m above grade.')
  let top=3.45
  h.rows.forEach((r,j)=>{
    if(r.bottom<top+.161||r.width<.45||r.width>2.4||r.height<.77||r.height>3.85||r.x.some((x,k)=>x<.123+r.width/2||x>width()-.123-r.width/2||(k>0&&x-r.x[k-1]<Math.max(j===0?1.1:0,r.width+.116))))alerts.push('Check upper '+(j+1)+' clearances.')
    top=r.bottom+r.height
  })
  if(!h.rows.length)alerts.push('Add window rows.')
  else if(h.eave<=top+.17 || h.eave>25)alerts.push('Check the eaves.')
  if(h.crown!=='cornice' && (h.apex<h.eave+.7 || h.apex>h.eave+6.6 || (h.attic && (h.attic[1]<h.eave+.13||h.attic[1]+h.attic[3]+1.21>=h.apex))))alerts.push('Check the gable and attic clearance.')
  $('messages').textContent=pending?'New divisions need a fresh fit.':alerts.join(' ')
}
function snapshot(){
  return {draft:structuredClone(draft),active,selected,refit:new Set(refit)}
}
function restore(step) {
  ;({draft,active,selected,refit}=step)
  draw()
}
function change(action) {
  const prior=snapshot()
  try {
    action()
    if(draft.decisions) {
      for(const k in draft.decisions) if(JSON.stringify(prior.draft.houses[k])!==JSON.stringify(draft.houses[k]) && draft.decisions[k]===prior.draft.decisions?.[k])delete draft.decisions[k]
      if(!Object.keys(draft.decisions).length)delete draft.decisions
    }
    history.push(prior)
    if(history.length>128)history.shift()
    draw()
  } catch(e) {
    restore(prior)
    $('messages').textContent=e.message
  }
}
function number(input){
  if(!input.value || !Number.isFinite(Number(input.value)))throw Error('Use a number in metres.')
  return Number(input.value)
}
function spacing(n){
  return Array.from({length:n},(_,k)=>round(width()*(k+.5)/n))
}
if(editable){
  $('note').onchange=()=>change(()=>{
    const note=$('note').value.trim()
    draft.decisions??={}
    if(note) draft.decisions[key()]=note
    else delete draft.decisions[key()]
    if(!Object.keys(draft.decisions).length) delete draft.decisions
  })
  $('reset').onclick=()=>change(()=>{draft=structuredClone(data.guide);active=selected=0;refit.clear()})
  $('undo').onclick=()=>history.length&&restore(history.pop())
  $('row').onchange=()=>{selected=Number($('row').value);draw()}
  for(const k of ['eave','apex','stoop','depth','door','crown','frameColour','coat','wall','flowers']){
    $(k).onchange=()=>change(()=>{
      const h=house()
      if(k==='crown'){
        h.crown=$(k).value
        if(h.crown==='cornice')h.apex=h.attic=null
        else h.apex??=round(h.eave+3.8)
      } else if(k==='frameColour')h.frame=$(k).value
      else if(k==='wall')h.wall=$(k).value.slice(1)
      else if(['flowers','coat'].includes(k))h[k]=$(k).value
      else h[k]=number($(k))
    })
  }
  for(const k of inputs)$(k).onchange=()=>change(()=>{
    const h=house(),r=rowItems(h)[selected]
    if(k==='count'){
      const n=number($(k))
      if(!Number.isInteger(n) || n<Number($(k).min)||n>12)throw Error('Choose a valid bay count.')
      r.x=spacing(n)
      r.width=round(Math.min(r.width,width()/n-.32))
    }else if(k==='positions'){
      const x=$(k).value.trim().split(/[, ]+/).map(Number)
      if(!x.every(Number.isFinite)||x.length!==r.x.length)throw Error('Provide one centre per opening.')
      r.x=x
    }else r[k==='sill'?'bottom':k]=number($(k))
    if(selected===h.rows.length)h.attic=[r.x[0],r.bottom,r.width,r.height]
    if(!selected)h.door=Math.min(h.door,r.x.length-1)
  })
  $('add').onclick=()=>change(()=>{
    const h=house(),prev=h.rows.at(-1)
    if(!prev)h.rows.push({bottom:4.71,x:spacing(2),width:1,height:1.88})
    else h.rows.push({...structuredClone(prev),bottom:round(prev.bottom+prev.height+1.11)})
    const top=h.rows.at(-1)
    selected=h.rows.length-1
    h.eave=round(top.bottom+top.height+.52)
    if(h.apex)h.apex=round(h.eave+3.8)
  })
  $('drop').onclick=()=>change(()=>{
    const h=house()
    if(selected===h.rows.length)h.attic=null
    else h.rows.splice(selected,1)
    if(h.rows.length)h.door=Math.min(h.door,h.rows[0].x.length-1)
  })
  $('attic').onclick=()=>change(()=>{
    const h=house()
    h.attic=h.attic?null:[round(width()*.5),round(h.eave+.3),.87,1.35]
    if(h.attic) {
      selected=h.rows.length
      h.apex=Math.max(h.apex,round(h.eave+3.22))
    }
  })
  for(const k of ['cut','merge','divide'])$(k).onchange=null
  function reshape(kind){
    change(()=>{
      const prev=cuts().slice()
      const i=active+1
      if(kind==='divide')draft.cuts.splice(i,0,number($('location')))
      else if(kind==='merge')draft.cuts.splice(i,1)
      else draft.cuts[i]=number($('cut'))
      const houses={},pending=new Set()
      for(let j=0;j<cuts().length-1;j++){
        const a=cuts()[j],b=cuts()[j+1],n=prev.indexOf(a)
        if(round(b-a)<data.minimum||round(b-a)>22)throw Error('Keep each frontage between '+data.minimum+' and 22 metres.')
        if(n>=0 && prev[n+1]===b && !refit.has(id(n)))houses[id(j)]=draft.houses[id(n)]
        else pending.add(id(j))
      }
      delete draft.decisions
      draft.houses=houses
      refit=pending
      selected=0
    })
  }
  $('cut').onchange=()=>reshape('move')
  $('merge').onclick=()=>reshape('merge')
  $('divide').onclick=()=>reshape('divide')
}
choose(flags.length && !editable?Number(flags[0].lot.slice(1))-1:0)
document.documentElement.dataset.ready='true'
