import {editionIndex,edgeQuery,bodySampleQuery,patchQuery,groups,chapters,pairedDecision,regions,clamp,parse,url,viewport,focus,coverageBoxes,countCoverage,conflictQuery,subsets,paintRays,sumRays,openings,openingGuide,scoreOpening} from './state.js'
import {nativeSampleQuery,comparePrompts,rearComparison,paintBodySources,jointWindow,regionChannel,footStudy,lockCounts,lockStep} from './state.js'
const nativeReports=new Map()
let bodyReview
import {faceComparison,geometryKeys,photoQuery,decodeSamples,decodeSlopes} from './state.js'
let poseChoices,faceStudy,geometryChoices
const $=id=>document.getElementById(id)
const names=['a','b'],angles=['u','v'],channels=['l','r']
const pct=n=>(100*n).toFixed(1)+'%'
const title=s=>s[0].toUpperCase()+s.slice(1)
const coverageMap=r=>r.survey||r.combinations||r.tolerance||r.cut
const regionName=r=>rows.every(row=>row.scanPose)?({Cheek:'Under chin',Hand:'Right hand','Other hand':'Left hand'})[r]||r:r
const panelLabel=i=>rows.some(r=>r.h3)&&!rows.some(r=>r.h3Study)?({guide:'Guide',description:'A',portrait:'B'}[rows[i].h3]||'Source'):names[i].toUpperCase()
let s,catalog,archive,rows,panels,report,wrapper,mark=false,revision=0
const isBriefs=data=>data.version==='swimmer-v2'
const sourceRole=role=>role.replace(/^v[12]-/,'')
const cutLabels={
  dots:['Illustration · first angle','Illustration · second angle'],
  minimal:['Preferred · round masks','Short prompt · shape left to Nano'],
  pigment:['Flat overlay · text only','Shaded pigment · text only'],
  pigmentedit:['Earlier hip edit · image conditioned','Shaded pigment · text only'],
  pigmentface:['Original round masks · text only','Shaded pigment · text only'],
  photo:['Coverage target · edited','New photographic turn · text only'],
  photoface:['Original round masks · text only','New photographic turn · text only'],
  sides:['Preferred · original from text','Outer hip edit · image conditioned'],
  gap:['Preferred · round masks','Revised hip instructions'],
  round:['Previous · pointed upper edges','Round upper masks · tapered lower panels'],
  regions:['First text prompt · no attachments','Specified hip profiles · no attachments'],
  fresh:['Edited from a previous body','Text only · no attachments'],
  shell:['Text only · blue material','Text only · illustrated mannequin'],
  hipdepth:['Clear hips · colour','Predicted depth'],
  hipnormal:['Clear hips · colour','Predicted normals'],
  hipedge:['Clear hips · colour','Change in normal direction'],
  hipfit:['Connected sides · separate fit','Clear hips · separate fit'],
  hipcolour:['Painted IDs · connected sides','Outer hip edit'],
  hiparea:['Painted IDs · connected sides','Outer hip edit'],
  hipgain:['Original V mask','Original + hip edit candidates'],
  paintdepth:['Painted IDs · colour','Predicted depth'],
  paintnormal:['Painted IDs · colour','Predicted normals'],
  paintedge:['Painted IDs · colour','Change in normal direction'],
  paintfit:['Original V mask','Painted IDs · separate fit'],
  painted:['Original V mask','Painted regions · lower bridge'],
  outfits:['Halter swimsuit · straps and band','Painted regions · clear back'],
  editarea:['Halter swimsuit','Painted regions'],
  editgain:['Original V mask','Original + painted candidates'],
  haltergain:['Original V mask','Original + halter candidates'],
  back:['Edited swimsuit · straps and back band','V colour mask · clear back'],
  cutsurface:['Edited swimsuit','V colour mask'],
  men:['Original · upper mask','Revised · swim briefs only'],
  mensurface:['Original · upper mask','Revised · swim briefs only']
}
function setEdition(edition){
  catalog=Object.fromEntries(Object.entries(archive).map(([name,row])=>[name,editionIndex(row,edition&&row['v2-contour']?edition:null)]))
}
function dataIndex(data){
  return editionIndex(archive[data.name]||{},isBriefs(data)?'briefs':null)
}
function fail(e){
  $('orbit').hidden=true
  $('error').textContent=e.message+' · Inspection open. Restore the exact bank or return to /references/.'
  $('error').hidden=false
  $('batch').hidden=true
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
async function copy(){
  save()
  try{await navigator.clipboard.writeText(location.href);$('copy').textContent='Copied'}
  catch{$('copy').textContent='Copy address bar'}
  setTimeout(()=>$('copy').textContent='Copy link',1800)
}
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
  const channel=key.startsWith('cut-')?'edit':sourceRole(key).startsWith('survey-')?'eight':key==='colour-subsets'?'visibility':key==='colour-tolerance'?'base':'colour'
  if(channel==='colour'&&!coverageMap(rows[1-i])){
    delete s.opening
    delete s.drop
    delete s.dropB
  }
  navigate({...s,[names[i]]:catalog[s.person][key].key,[view]:angle,[channels[i]]:channel,study:null,tab:null})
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
  if(faceStudy){
    const i=panels.indexOf(p)
    if(s[angles[i]]!=='Front'||s[channels[i]]!=='colour'){
      el.hidden=true
      return
    }
    el.textContent='Forehead, nose and both cheeks · measured at the signed scale'
    ctx.save()
    for(const box of faceStudy.samples[s[names[i]]].boxes){
      for(const [w,c] of [[2.7,'#162226'],[1.2,'#ffde90']]){
        ctx.lineWidth=w/scale
        ctx.strokeStyle=c
        ctx.strokeRect(...box)
      }
    }
    ctx.restore()
    return
  }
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
function setupOpening(){
  if(!rows.some(coverageMap))return
  $('opening').hidden=false
  const controls={}
  const pair=rows.every(coverageMap)
  if(!pair)delete s.dropB
  const sync=()=>{
    const option=openings[s.opening]
    $('split').hidden=!option||!pair
    $('split').setAttribute('aria-pressed',String(s.dropB!=null))
    $('adjust').hidden=$('openingHelp').hidden=!option
    $('adjustB').hidden=!option||s.dropB==null
    $('sideA').textContent=s.dropB==null?'Tip':'A'
    for(const [k,b] of Object.entries(controls))b.setAttribute('aria-pressed',String((s.opening||'off')===k))
    if(!option)return
    for(const suffix of ['','B']){
      const value=s['drop'+suffix]??s.drop
      Object.assign($('drop'+suffix),{min:option.min,max:option.max,value})
      $('dropValue'+suffix).textContent=value+'% down from crown'
    }
    $('openingHelp').textContent='White outlines test a proposed opening on the projected rough surface. The short line separates the third nearest the tip. Gaps include blue, conflicts and missing colour. '+
      (s.opening==='v'?'Use Front.':'Use Front or Rear.')+' These pixel shares depend on pose and framing.'
  }
  controls.off=button($('outlines'),'Off',()=>{delete s.opening;delete s.drop;delete s.dropB;sync();draw()})
  for(const [k,p] of Object.entries(openings)){
    controls[k]=button($('outlines'),p.label,()=>{
      if(s.opening!==k){
        s.drop=p.initial
        if(s.dropB!=null)s.dropB=p.initial
      }
      s.opening=k
      const target=k==='hip'&&s.u==='Rear'?'Rear':'Front'
      const change=rows.every(r=>r.views.includes(target))&&(s.u!==target||s.v!==target)
      sync()
      reset(p.region)
      if(change){
        clear()
        s.u=s.v=target
        update().catch(fail)
      }else draw()
    })
  }
  $('split').onclick=()=>{
    if(s.dropB==null)s.dropB=s.drop
    else delete s.dropB
    sync()
    draw()
  }
  for(const key of ['drop','dropB'])$(key).oninput=e=>{s[key]=Number(e.target.value);sync();draw()}
  sync()
}
function showOpening(ctx,p,i,scale){
  const el=p.get('.openingScore')
  el.hidden=!s.opening||!coverageMap(rows[i])
  delete el.dataset.score
  if(el.hidden)return
  const view=s[angles[i]]
  if(view!=='Front'&&!(s.opening==='hip'&&view==='Rear')){
    el.textContent=s.opening==='v'?'Use Front for the neckline test.':'Use Front or Rear for the hip test.'
    return
  }
  const guide=openingGuide(frame(i).box,s.opening,i===1?s.dropB??s.drop:s.drop)
  if(!p.buffer)p.buffer=p.image.getContext('2d').getImageData(0,0,p.image.width,p.image.height)
  const d=scoreOpening(p.buffer,guide)
  el.dataset.score=JSON.stringify(d)
  el.textContent=d.total?[
    pct(1-d.eligible/d.total)+' gap',pct(d.repeated/d.total)+' repeated',
    d.atTip?pct(1-d.usableTip/d.atTip)+' gap at tip ('+d.atTip+' px)':'No tip samples',
    d.total+' projected pixels'
  ].join(' · '):'Opening outside the rough surface'
  ctx.save()
  ctx.lineJoin='round'
  for(const [[x,y],[a,b],[c]] of guide){
    ctx.beginPath()
    ctx.moveTo(x,y)
    ctx.lineTo(a,b)
    ctx.lineTo(c,b)
    ctx.closePath()
    ctx.moveTo(x+(a-x)/3,y+(b-y)/3)
    ctx.lineTo(x+(c-x)/3,y+(b-y)/3)
    for(const [colour,weight] of [['#0c1820',3],['white',1.4]]){
      ctx.lineWidth=weight/scale
      ctx.strokeStyle=colour
      ctx.stroke()
    }
  }
  ctx.restore()
}
function draw(){
  if(!panels)return
  $('areas').setAttribute('aria-pressed',String(!!s.areas))
  $('pixels').setAttribute('aria-pressed',String(!!s.native))
  const extremity=['Hand','Other hand','Feet'].includes(s.region)
  $('follow').hidden=!extremity||!rows.some((r,i)=>r.kind==='body'&&frame(i)?.joints?.length===63)
  $('follow').setAttribute('aria-pressed',String(!!s.follow))
  for(const b of $('regions').children)b.setAttribute('aria-pressed',String(b.textContent===regionName(s.region)))
  if(poseChoices){
    const region=$('regions'),active=region.querySelector('[aria-pressed=true]')
    if(active)region.scrollLeft=active.offsetLeft-region.firstChild.offsetLeft-(region.clientWidth-active.offsetWidth)/2
  }
  for(const [i,p] of panels.entries()){
    if(!p.image)continue
    const f=frame(i),c=p.canvas,ratio=devicePixelRatio
    const {width:w,height:h}=c.getBoundingClientRect()
    if(!w||!h)continue
    c.width=Math.round(w*ratio)
    c.height=Math.round(h*ratio)
    const overview=i===0&&s.a===s.b&&rows[i].role==='signed-design'
    const v=p.v=viewport(overview?{...s,region:'Fit',native:null}:s,i,f,rows[i].kind,w,h,ratio)
    const ctx=c.getContext('2d')
    ctx.fillStyle=rows[i].scanPose?'#f5f5f5':coverageMap(rows[i])?'#0e1518':['colour','before','skin'].includes(s[channels[i]])?'white':'black'
    ctx.fillRect(0,0,c.width,c.height)
    ctx.imageSmoothingEnabled=v.scale*ratio<1
    ctx.imageSmoothingQuality='high'
    if(s.native){v.left=Math.round(v.left*ratio)/ratio;v.top=Math.round(v.top*ratio)/ratio}
    ctx.setTransform(ratio*v.sx,0,0,ratio*v.scale,v.left*ratio,v.top*ratio)
    if(f.size&&rows[i].h3Study){
      const box=f.placement?.[s[channels[i]]]||[0,0,...f.size]
      ctx.drawImage(p.image,...box)
    }else ctx.drawImage(p.image,0,0)
    showWindows(ctx,p,ratio*v.scale)
    showOpening(ctx,p,i,v.scale)
    p.dot.hidden=rows[i].geometryStudy?.delivery?!s.on:s.on!==names[i]
    if(!p.dot.hidden){
      p.dot.style.left=v.left+(s.mx+.5)*v.sx+'px'
      p.dot.style.top=v.top+(s.my+.5)*v.scale+'px'
    }
    const label=[p.image.width+' × '+p.image.height+' px',(ratio*v.scale).toFixed(2)+'×']
    if(rows[i].h3Study){
      const box=f.placement?.[s[channels[i]]]||[0,0,...f.size]
      label[1]=(ratio*v.scale*box[2]/p.image.width).toFixed(2)+'×'
      if(f.occlusion)label.push(f.angle.join('° / ')+'° · '+f.occlusion.blocked.trunk.toFixed(1)+'% torso hidden')
      else if(f.form)label.push(f.angle.join('° / ')+'° · '+(s[channels[i]]==='design'?'Signed sheet':'Prescribed camera'))
      else if(s.follow&&extremity&&f.joints?.length===63)label.push(jointWindow(f,s.region)?
        ({Hand:'Right hand','Other hand':'Left hand',Feet:'Feet'})[s.region]+' · estimated position, check occlusion':'Low confidence · fixed window')
      else if(f.sample)label.push(f.sample.views[+s[channels[i]].startsWith('oblique')]+' · native window')
      else if(s[channels[i]].startsWith('mesh'))label.push('Mannequin · inferred')
      else if(f.rearRead&&s[channels[i]]==='textureMargin')label.push('Candidate colour · '+(100*f.rearRead.clear[10]).toFixed(2)+'%')
      else if(f.result&&/^(requested|joints)Error$/.test(s[channels[i]]))label.push('Withheld outline · '+pct(f.result.diagnostic[s[channels[i]].replace('Error','')]))
      else if(rows[i].conflicts&&s[channels[i]].startsWith('conflict')){
        const score=rows[i].conflicts.observations[s[angles[i]]][s[channels[i]]]
        label.push(pct(score.fraction)+' incompatible · '+score.rejected.toLocaleString('en')+' rays')
      }
      else if(rows[i].selection&&s[channels[i]]==='eligible'){
        const score=rows[i].selection.area.Body[s[subsetKey(i)]]
        label.push(pct(score[2])+' clear · '+pct(score[3])+' repeated')
      }
      else if(f.sources&&s[channels[i]].startsWith('skin'))label.push('Projected sources · reloaded GLB')
      else if(f.result&&/^(raw|guard|broad|volume|surfaceSupport)/.test(s[channels[i]]))label.push('Reloaded GLB · '+(f.result.used?'fit':'withheld'))
      else if(f.probe&&['before','colour'].includes(s[channels[i]]))label.push(s[channels[i]]==='before'?'First input':'Second input')
      else if(s[channels[i]]!=='colour')label.push(({guide:'Camera guide',deviation:'Fixed camera',candidate:'Interior only',
        spot:'Input · extra colour',control:'Normal change · 0–12°',controlZ:'Depth change · 0–5%',
        outlineFit:'Refitted outline',excluded:'Blue + amber excluded'})[s[channels[i]]]||'Predicted · RGB coordinates')
      if(f.projectionFit)label.push('Outline '+f.projectionFit.yaw+'° / '+f.projectionFit.pitch+'°')
      else if(f.camera)label.push('Joints '+f.camera.yaw+'° / '+f.camera.pitch+'°')
    }
    if(rows[i].ranking){
      p.get('strong').textContent=names[i].toUpperCase()+' · '+title(f.actor)
      label.unshift(title(f.actor)+' · '+f.original+(f.reflected?' reflected':''))
    }
    if(coverageMap(rows[i])){
      const {tolerance,survey,combinations}=rows[i],ch=s[channels[i]]
      const score=rows[i].cut?rows[i].cut.regions[ch].body:tolerance?tolerance.regions[ch].body:survey?survey.probes.relaxed[ch]:sumRays(combinations.body,s[subsetKey(i)])
      if(tolerance){
        const px=Object.values(tolerance.radii).map(r=>r[ch])
        label.push('±'+Math.min(...px)+(Math.min(...px)===Math.max(...px)?'':'–'+Math.max(...px))+' native px')
      }
      label.push(pct(score.supported)+' eligible',pct(score.repeated)+' repeated',pct(score.conflict)+' conflict')
    }
    if(rows[i].projection&&s[channels[i]]!=='colour'){
      const rec=rows[i].projection.views[s[angles[i]]],ch=s[channels[i]],score=rec.scores['rear6-both'][ch]
      label.push(pct(score.below)+' below head',pct(score.overall)+' whole')
      if(ch==='shift')label.push('Offset '+rec.offsetPx+' px')
      if(ch==='search')label.push('Fit '+rec.estimated.join('° / ')+'°')
    }
    if(rows[i].patch)label.push('Registered sample · '+(rows[i].role==='skin-facing'?'Front':rows[i].role==='skin-repeat'?'Same pixels resampled':s[angles[i]]))
    if(f.confidence&&s[channels[i]]==='confidence'){
      const d=f.confidence
      label.push(pct(d.valid)+' retained',pct(d.low)+' low confidence',pct(d.rejected)+' face away')
    }
    if(f.face)label.push('Mouth '+Math.round(f.face.mouth)+' px','Eyes '+Math.round(f.face.pupil)+' px')
    if(s[channels[i]]==='transfer')label.push(pct(report.transfer[s[angles[i]]].portion)+' eligible colours')
    else if(f.skin)label.push(pct(f.skin)+' warm pixels')
    if(Number.isFinite(f.profile?.prominence))label.push('Peak '+f.profile.peak+'% down','Projection '+(f.profile.prominence*rows[i].inputs.height).toFixed(1)+' mm*')
    const side=f.result?.profile
    const variant=/^(raw|guard|broad|volume)(Normal|Depth)$/.exec(s[channels[i]])?.[1]
    const projection=side?side[variant||'reference']?.projection:f.profile?.projection
    if(Number.isFinite(projection))label.push((variant?'Mesh':'Source')+' projection '+(100*projection).toFixed(2)+'% of height')
    if(Number.isFinite(f.profile?.top))label.push('Rear blue starts '+(100*f.profile.top).toFixed(2)+'% down')
    if(rows[i].inputs.normalSource&&['normal','bend'].includes(s[channels[i]]))label.push('Derived from depth')
    if(f.depthIoU)label.push('Map overlap '+pct(f.depthIoU)+' / '+pct(f.normalIoU))
    const camera=report?.rough.cameras[s[angles[i]]]
    if(camera&&report.keys[rows[i].role]===s[names[i]]&&rows[i].kind==='body'){
      const shown=camera.search?.angle
      label.push(shown?'Fit '+shown.join('° / ')+'°':'Nominal '+camera.angle[0]+'°')
    }
    if(rows[i].geometryStudy?.delivery){
      label.splice(2,Infinity,mapLabel(i))
      mapReading(i)
    }
    p.get('.readout').textContent=label.join(' · ')
  }
  patchEvidence()
  bodyEvidence()
  rankEvidence()
  edgeLegend()
  $('status').textContent=s.on?panelLabel(names.indexOf(s.on))+' · pixel '+s.mx+', '+s.my:s.native?'Source pixels · display zoom':'Linked framing · '+regionName(s.region)
  save()
}
function setup(i){
  const el=$('panel').content.firstElementChild.cloneNode(true)
  $('cards').append(el)
  const get=sel=>el.querySelector(sel),canvas=get('canvas')
  const p={get,canvas,dot:get('i')}
  if(rows[i].combinations||rows[i].selection)setupAngles(i,p)
  get('strong').textContent=panelLabel(i)
  get('a').textContent=s[names[i]].slice(0,8)+' ↗'
  get('a').href='data/'+s[names[i]]+'.json'
  const label=cutLabels[s.study]?.[i]
  if(label){
    get('.cut').hidden=false
    get('.cut').textContent=names[i].toUpperCase()+'   /   '+label
  }
  const lookup=catalog[s.person]
  const entries=Object.entries(lookup).filter(([k,d])=>
    (!k.startsWith('turn-')||k===rows[i].role)&&
    (k===sourceRole(k)||d.key!==lookup[sourceRole(k)]?.key))
  const active=entries.find(([,d])=>d.key===s[names[i]])?.[0]
  const choices=entries.map(([role,d])=>[role,d.title])
  if(!active)choices.unshift(['history',rows[i].scanPose?rows[i].h3Study:title(rows[i].role)+' · saved'])
  const front=rows.findIndex(r=>r.scanFront)
  if(geometryChoices){
    options(get('.pick'),Object.entries(geometryChoices),s[names[i]],key=>{
      if(!rows[i].geometryStudy?.delivery)clear()
      const state={...s,[names[i]]:key,prompts:null}
      if(s[channels[i]]==='patch')state[channels[i]]='normal'
      navigate(state)
    })
  }else if(rows.some(r=>r.drive)){
    const side=rows.findIndex(r=>r.drive)
    const item=rows[side]
    const input=s[names[side]]
    const menu=[[item.drive.signed,'Approved sheet'],[input,item.h3Study]]
    options(get('.pick'),menu,s[names[i]],key=>{
      clear()
      reset(s.region)
      const chosen=key===input?s[angles[side]]:signedAngle(s[angles[side]])
      navigate({...s,[names[i]]:key,[angles[i]]:chosen,[channels[i]]:'colour',prompts:null})
    })
  }else if(rows.some(r=>r.faceSheet)){
    const {index,original,signed,key,capture}=headComparison()
    const items=capture&&i!==index?[[s[names[i]],'H3 · dedicated head']]:[[key,'Head proposal']]
    if(!capture&&(index!==i||rows[1-i].faceSheet))items.unshift([original,'Original portrait'],[signed,'Approved body sheet'])
    options(get('.pick'),items,s[names[i]],choice=>{
      clear()
      reset('Face')
      navigate({...s,[names[i]]:choice,u:'Front',v:'Front',free:null})
    })
    get('.pick').disabled=items.length===1
  }else if(front>=0&&rows.every((r,j)=>r.scanFront||s[names[j]]===rows[front].scanFront.signed)){
    const menu=[[rows[front].scanFront.signed,'Approved sheet']]
    const candidates=new Map()
    rows.forEach((row,j)=>{
      if(!row.scanFront)return
      const comparison=row.scanFront.comparison
      candidates.set(s[names[j]],comparison?.label||'Shaded guide')
      if(comparison)for(const entry of comparison.others)candidates.set(entry.key,entry.label)
    })
    if(faceStudy){
      menu.length=0
      for(const k of faceStudy.order){
        if(k===faceStudy.signed&&s[names[1-i]]===k)continue
        menu.push([k,faceStudy.samples[k].label])
      }
    }else menu.push(...candidates)
    options(get('.pick'),menu,s[names[i]],key=>{
      clear()
      reset(s.region)
      navigate({...s,[names[i]]:key,[angles[i]]:'Front',[channels[i]]:'colour',prompts:null})
    })
  }else if(poseChoices){
    options(get('.pick'),Object.entries(poseChoices),s[names[i]],key=>{
      clear()
      reset(s.region)
      navigate({...s,[names[i]]:key})
    })
  }else options(get('.pick'),choices,active||'history',k=>choose(i,k))
  let drag
  canvas.onpointerdown=e=>{
    if(mark){
      const x=Math.floor((e.offsetX-p.v.left)/p.v.sx), y=Math.floor((e.offsetY-p.v.top)/p.v.scale)
      const [w,h]=rows[i].h3Study?frame(i).size:[p.image.width,p.image.height]
      if(x<0||y<0||x>=w||y>=h)return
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
const subsetKey=i=>(rows[i].selection?'keep':'choose')+(i?'B':'A')
function setupAngles(i,p){
  const key=subsetKey(i)
  const selection=rows[i].selection
  s[key]??=selection?(i?1023:selection.best[6].colour.mask):(i?255:125)
  const group=p.get('.angles')
  group.hidden=false
  group.classList.toggle('ten',!!selection)
  const title=document.createElement('strong')
  p.get('.preset').append(title)
  const select=value=>{
    s[key]=value
    paint(p,i)
    draw()
    angleEvidence()
  }
  const choices=selection?{'First 4':15,'First 6':63,'Best 6':selection.best[6].colour.mask,
    'Best 8':selection.best[8].colour.mask,'All 10':1023}:subsets
  const sets=Object.entries(choices).map(([label,mask])=>[button(p.get('.preset'),label,()=>select(mask)),mask])
  const sources=rows[i].views.map((view,n)=>button(p.get('.sources'),view,()=>select(s[key]^(1<<n))))
  p.reflect=value=>{
    for(const [b,mask] of sets)b.setAttribute('aria-pressed',String(value===mask))
    sources.forEach((b,j)=>b.setAttribute('aria-pressed',String(!!(value&(1<<j)))))
    title.textContent=sources.filter((_,j)=>value&(1<<j)).length+' sources'
  }
}
function paint(panel,i){
  const mask=s[subsetKey(i)]
  panel.reflect(mask)
  if(!panel.packed)return
  const {buffer,image,packed}=panel
  const colour=rows[i].selection?paintBodySources:paintRays
  colour(buffer.data,packed,mask)
  image.getContext('2d').putImageData(buffer,0,0)
}
// Browsers can apply different downsampling filters to an <img> and a canvas.
// Use the same native canvas path for generated and precomputed coverage maps.
function coverageCanvas(original){
  const image=document.createElement('canvas')
  image.width=original.width
  image.height=original.height
  const ctx=image.getContext('2d',{willReadFrequently:true})
  ctx.drawImage(original,0,0)
  return image
}
function bitGrid(original){
  const image=coverageCanvas(original),ctx=image.getContext('2d')
  const packed=ctx.getImageData(0,0,image.width,image.height).data
  return {image,packed,buffer:ctx.createImageData(image.width,image.height),windows:null}
}
function guideStrip(item){
  const labels={'signed.png':'Approved sheet','pose.png':'Pose guide','detail.png':'Face crop','local.png':'Local Orla face',
    'panel.png':'Approved front','front.png':'Captured front','head.png':'Head proposal','concept.png':'Original portrait'}
  const strip=document.createElement('div')
  strip.className='pictureInputs'
  for(const [i,k] of item.study.guides.entries()){
    const ref=item.guides[k]
    if(!Object.hasOwn(labels,k)||!/^[a-f0-9]{64}$/.test(ref))throw Error('Missing capture input')
    const link=document.createElement('a'),img=document.createElement('img'),label=document.createElement('span')
    link.href=img.src='data/'+ref+'.png'
    link.target='_blank'
    link.rel='noopener'
    img.alt='Picture '+(i+1)+' · '+labels[k]
    label.textContent=(i+1)+' · '+labels[k]+' ↗'
    link.title='Open original '+img.alt
    link.append(img,label)
    strip.append(link)
  }
  return strip
}
function promptButton(tabs,text){
  const box=$('prompts')
  const toggle=button(tabs,text,()=>{
    if(s.prompts)delete s.prompts
    else s.prompts='1'
    display()
    save()
  })
  function display(){
    box.hidden=!s.prompts
    toggle.setAttribute('aria-pressed',String(!!s.prompts))
  }
  toggle.setAttribute('aria-controls','prompts')
  display()
}
function copyPrompt(panel,text){
  const b=button(panel,'Copy prompt',async()=>{
    try{await navigator.clipboard.writeText(text);b.textContent='Copied'}
    catch{b.textContent='Select the text below'}
    setTimeout(()=>b.textContent='Copy prompt',1800)
  })
  b.className='copyPrompt'
  b.removeAttribute('aria-pressed')
}
function showPrompts(tabs){
  const box=$('prompts'),items=[frame(0),frame(1)]
  box.replaceChildren()
  box.hidden=true
  if(items.some(t=>!t.graph||!t.study?.prompt)){
    delete s.prompts
    return
  }
  const split=comparePrompts(...items.map(t=>t.study.prompt))
  for(const [i,t] of items.entries()){
    const panel=document.createElement('article')
    const title=document.createElement('strong'),meta=document.createElement('span'),p=document.createElement('p')
    title.textContent=names[i].toUpperCase()+' · '+s[angles[i]]
    meta.textContent=' · '+t.study.prompt.trim().split(/\s+/).length+' words · '+t.study.sampler+' · seed '+(t.study.seed??12345)
    const rewrite=split[i].every(d=>d.changed)
    if(rewrite)meta.textContent+=' · All sentences differ'
    else if(split[i].some(d=>d.changed))meta.textContent+=' · Gold sentences appear only here'
    else if(items[0].study.prompt===items[1].study.prompt)meta.textContent+=' · Same text'
    for(const d of split[i]){
      const piece=d.changed&&!rewrite?document.createElement('mark'):document.createTextNode('')
      piece.textContent=d.text
      p.append(piece)
    }
    p.tabIndex=0
    if(faceStudy){
      title.textContent=names[i].toUpperCase()+' · '+faceStudy.samples[s[names[i]]].label
      copyPrompt(panel,t.study.prompt)
      panel.append(title,meta,guideStrip(t),p)
    }else panel.append(title,meta,p)
    box.append(panel)
  }
  promptButton(tabs,faceStudy?'Compare prompts':'Prompts')
}
function showScanPose(tabs){
  document.body.classList.add('pose-study')
  $('prompts').hidden=true
  const support=rows.some((r,i)=>['baseTen','tiltTen','tiltTwelve'].includes(s[channels[i]]))
  $('budget').textContent=support?'Pink = unseen　 Gold = once　 Teal = twice or more':'Orange shows where the arm hides the body.'
  $('topic').textContent=support?'Camera coverage on the standard MakeHuman body':'Arm overlap on the standard MakeHuman body'
  $('reason').textContent=[...new Set(rows.map(r=>r.finding))].join(' ')+(support?
    ' Turning the rig changes the viewing angle. The colours count cameras over the selected set.':
    ' Each pose stays fixed as the camera moves. Left and right follow the figure.')
  for(const [text,u,v=u,region='Fit'] of [['Profile','Left'],['Front','Front'],['Both low views','Low L','Low R'],['Under chin','Low','Low R','Cheek']]){
    const link=document.createElement('a')
    link.href=url({person:s.person,poses:s.poses,a:s.a,b:s.b,u,v,region,...(u===v?{}:{free:1})})
    link.textContent=text
    tabs.append(link)
  }
  if(poseChoices){
    const show=document.createElement('a')
    show.href=url({person:s.person,poses:s.poses,a:s.b,b:s.b,u:'Low L',v:'Low L',
      l:'baseTen',r:'tiltTwelve',region:'Cheek'})
    show.textContent='10 vs 12'
    tabs.append(show)
  }
  $('links').replaceChildren()
  $('edgeTable').hidden=$('angleTable').hidden=false
  $('edgeNumbers').replaceChildren()
  $('angleNumbers').replaceChildren()
  const percent=n=>n.toFixed(1)+'%'
  const keys=['upper','waist','hip']
  table('edgeNumbers','Hidden by arms in this projection. Test the same rays with the arms removed. Gaps count visible adjacent fingertips separated by at least three background pixels at 682 × 1,023.',
    ['Pose','View','Upper torso','Waist','Hips','Finger gaps','Front height'],rows.map((r,j)=>{
      const m=frame(j).occlusion,n=Object.values(m.gaps).flat().filter(x=>x>=3).length
      return [r.h3Study,s[angles[j]],...keys.map(k=>percent(m.blocked[k])),n+' / 8',r.frames.Front.occlusion.figure+' px']
    }))
  const recipe=rows[0].stats['Tilted 12']?'Original 10 adds High and Low to the eight level cameras. Tilted 12 adds Low L, Low R, Top L and Top R to the level eight. Tilted 10 omits both level rear diagonals.':'Low pair replaces High and Low with Low L and Low R. All 12 keeps both pairs.'
  table('angleNumbers','Area seen at least once / twice on this rig. Triangle centres must be visible within 60° of facing the camera. '+recipe,
    ['Pose','Camera set','Left hand','Right hand','Under chin','Crown','Feet underneath'],
    rows.flatMap((r,j)=>j&&s.a===s.b?[]:r.scanPose.order.map(k=>[r.h3Study,k,...['Left','Right','chin','crown','soles'].map(id=>r.stats[k][id].map(percent).join(' / '))])))
}
function showCoverChecks(tabs,measured){
  const mapped=measured.filter(item=>item.frames.Front.coverChecks)
  if(!mapped.length)return
  const paired=mapped.length===2,latest=mapped.at(-1),key=s[names[rows.indexOf(latest)]]
  const torso=['Torso','Waist','Neckline','Hips'].includes(s.region)?s.region:'Torso'
  tabs.replaceChildren()
  const add=(text,a,b,region,l='colour',r='colour')=>{
    const link=document.createElement('a')
    link.href=url({person:s.person,a,b,region,l,r,u:'Front',v:'Front'})
    link.textContent=text
    tabs.append(link)
  }
  add('Face',latest.scanFront.signed,key,'Face')
  add(paired?'Colour':'Full body',paired?s.a:key,key,'Fit','colour',paired?'colour':'normal')
  for(const [text,channel] of [['Depth','nearDepth'],['Normals','nearNormal'],['Slopes','nearSlope']])
    add(text,paired?s.a:key,key,torso,paired?channel:'colour',channel)
  add('Full vs crop',key,key,torso,'normal','nearNormal')
  add('Test spot',key,key,'Waist','controlZ','control')
  if(paired)showPrompts(tabs)
  $('budget').textContent=paired?'Two fronts · matched settings':'One front · two map sizes'
  $('topic').textContent=paired?'Cover edges · two captures':'Cover edges · '+latest.scanFront.comparison.label
  const spot=[s.l,s.r].some(c=>['spot','control','controlZ'].includes(c))
  const example=latest.frames.Front.control
  $('reason').textContent=spot&&example?
    'A flat test spot on the same photo changed the predicted normal by '+example.median.toFixed(2)+'° at the rim and '+example.outer.toFixed(2)+'° farther away. Depth changes are relative to the torso range.':
    'Compare the turn across each blue edge with the turn just inside and outside it. A large excess can flag a seam. A nearby anatomical fold can also change the normal. Slopes come from adjacent depth samples.'
  $('edgeTable').hidden=false
  $('edgeNumbers').replaceChildren()
  const lines=[]
  for(const row of mapped){
    const values=row.frames.Front.coverChecks
    for(const [grid,label] of [['_crop','Torso'],['full','Full']]){
      for(const [area,part] of [['Left','Left patch'],['Right','Right patch'],['Waist','Lower cover · top'],['Lower','Lower cover · rest']]){
        const t=values[grid][area],angle=n=>n.toFixed(2)+'°'
        const data=t?[t.count,angle(t.turn.edge),angle(t.turn.nearby),angle(t.turn.excess),t.depth.ratio.toFixed(2)+'×']:['—','—','—','—','—']
        lines.push([row.scanFront.comparison.label,label,part,...data])
      }
    }
  }
  table('edgeNumbers','Left and right follow the image. Compare four-pixel spans across each boundary with parallel spans eight pixels away. Excess is the median paired difference. Depth ratio compares median absolute steps. The torso crop samples a smaller area per pixel.',
    ['Front','Map','Area','Spans','Edge','Nearby','Excess','Depth ratio'],lines)
}
function showCaptureFront(tabs){
  const rank=r=>r.scanFront?r.scanFront.comparison?.others.length||0:-1
  const i=rank(rows[0])>rank(rows[1])?0:1,r=rows[i],b=s[names[i]],a=r.scanFront.signed
  const comparison=r.scanFront.comparison
  const paired=rows.every(r=>r.scanFront)&&s.a!==s.b
  const sameGuide=paired&&rows[0].scanFront.pose===rows[1].scanFront.pose
  const head=s.region==='Face',roll=r.stats.ruler[2]
  $('budget').textContent=paired?'Two capture trials':'Approved sheet · one capture proposal'
  const links=[
    ['Design',a,b,'Fit'],['Face',a,b,'Face'],
    [r.stats.approximate?'Approximate scale':'At signed scale',a,b,'Face',{native:1,Z:r.stats.signedSpan/roll}],
    ['Pose guide',b,b,'Fit',{l:'guide'}],['Outline',b,b,'Fit',{r:'deviation'}]]
  if(!paired&&!faceStudy&&!r.stats.missingEyes)links.push(['Prompt',b,b,'Fit',{l:'guide',prompts:1}])
  if(comparison?.others.length&&(!faceStudy||faceStudy.order.includes(comparison.others[0].key)))
    links.push(['Previous',comparison.others[0].key,b,s.region])
  for(const [text,x,y,region,extra] of links){
    const link=document.createElement('a')
    link.href=url({person:'orla',a:x,b:y,region,faces:s.faces,...extra})
    link.textContent=text
    tabs.append(link)
  }
  $('prompts').replaceChildren()
  $('prompts').hidden=!s.prompts
  if(paired){
    if(!rows.every(row=>row.frames.Front.coverChecks))showPrompts(tabs)
  }else if(faceStudy||r.stats.missingEyes){
    const f=r.frames.Front
    const desc=document.createElement('article'),brief=document.createElement('p'),meta=document.createElement('strong')
    brief.textContent=f.study.prompt
    meta.textContent=comparison.label+' · '+f.study.sampler+' · seed '+f.study.seed
    copyPrompt(desc,f.study.prompt)
    desc.append(meta,brief)
    $('prompts').append(guideStrip(f),desc)
    promptButton(tabs,'Prompt & inputs')
  }
  else if(s.prompts){
    const brief=document.createElement('p')
    brief.textContent=r.frames.Front.study.prompt
    $('prompts').append(brief)
  }
  $('topic').textContent=paired?rows.map(x=>x.scanFront.comparison?.label||'Shaded guide').join(' / '):comparison?.verdict||
    (r.stats.eyesOpen===false?'Rejected · eyes closed':'Signed character · new scan proposal')
  const delta=[s.l,s.r].includes('deviation')
  $('reason').textContent=delta?'Orange extends beyond the stock body. Blue is missing. Outline overlap '+pct(r.stats.pose.overlap)+' without alignment. '+(comparison?'The stock body is a check. Only the joint drawing was supplied for pose.':''):
    sameGuide?'Same signed character and pose drawing. Compare the cheeks, bridge of the nose, lid shape and mouth corners. Both fronts are proposals.':
    paired?'Compare the physique, gaze and hand position. The pose drawing, input order and wording changed together. Closed lids use approximate eye centres.':head&&r.stats.approximate?
    'No visible pupils. The face windows use estimated lid centres. Compare the mouth, jaw and shadow across the face. The signed sheet has '+r.stats.signedSpan.toFixed(1)+' pixels between pupils.':head?
    r.stats.signedSpan.toFixed(1)+' px between pupils on the sheet, '+roll+' in the capture. '+r.finding:r.finding
  $('links').replaceChildren()
  $('angleTable').hidden=$('edgeTable').hidden=true
  $('lightTable').hidden=false
  $('lightNumbers').replaceChildren()
  const measured=paired?rows:[r]
  if(faceStudy){
    const item=document.getElementById('sampleTable')
    item.hidden=false
    $('sampleNumbers').replaceChildren()
    const selected=[...new Set([a,s.a,s.b])]
    table('sampleNumbers','Front colours at 50 px between pupils. Nose and cheeks show extra redness over the forehead (Lab a*). Local contrast shows the strength of small dark details on each cheek and the forehead. Shadows, noise and texture all contribute.',
      ['Reference','Nose','Cheeks','Left contrast','Right contrast','Forehead contrast'],
      selected.map(k=>{
        const {label,values:v}=faceStudy.samples[k]
        return [label,...[v.nose,v.cheeks,v.left,v.right,v.forehead].map(x=>x.toFixed(2))]
      }))
  }
  table('lightNumbers',(measured.some(x=>x.stats.approximate)?'Closed lids use approximate centres. ':'')+'Differences in stops between paired skin samples and between cheeks and the darkest neck patch. Shape and pigmentation can affect these readings.',
    ['Trial','Forehead','Temples','Cheeks','Neck','Clipped'],measured.map(({stats,scanFront})=>{
      const {pairs,clipped}=stats.light
      return [scanFront.comparison?.label||'Shaded guide',pairs.forehead,pairs.temple,pairs.cheek,stats.neck.stop,pct(clipped)]
    }))
  showCoverChecks(tabs,measured)
  if(measured.some(q=>q.stats.missingEyes)){
    const failed=measured.find(q=>q.stats.missingEyes)
    if(!measured.some(q=>q.frames.Front.coverChecks)){
      $('topic').textContent=failed.scanFront.comparison.verdict
      $('reason').textContent=failed.finding
    }else{
      $('budget').textContent='Map test only · missing eyes'
    }
    $('lightTable').hidden=true
  }
}
function signedAngle(view){
  return ['Front','L 45','Left','Rear'].includes(view)?view:'Front'
}
function showDrive(tabs){
  const i=rows[1].drive?1:0, row=rows[i], f=frame(i), id=s[names[i]], v=s[angles[i]]
  const a=row.drive.signed, map=f.images.nearNormal&&f.images.nearDepth
  $('budget').textContent='Orla · '+row.views.length+' '+(row.views.length===1?'view':'views')+' · '+(map?'Sapiens2 5B':'Colour only')
  $('topic').textContent=row.h3Study+' · '+v
  $('reason').textContent='Requested yaw '+f.study.angle[0]+'°, elevation '+f.study.angle[1]+'°. '+(f.warning||row.finding)
  const links=[
    ['Design',a,signedAngle(v),'Fit'],['Face',a,signedAngle(v),'Face'],['Pose',id,v,'Fit','guide'],
    ...(map?[['Fields',id,v,'Fit','depth','normal'],['Upper edge',id,v,'Torso','colour','nearNormal'],
      ['Waist',id,v,'Waist','nearDepth','nearNormal']]:[])]
  for(const [text,first,u,region,l='colour',r='colour'] of links){
    const el=document.createElement('a')
    el.textContent=text
    el.href=url({person:'orla',a:first,b:id,u,v,region,l,r})
    if(first===s.a&&s.b===id&&s.u===u&&s.l===l&&s.r===r&&s.region===region)el.setAttribute('aria-current','page')
    tabs.append(el)
  }
  const box=$('prompts')
  box.replaceChildren()
  for(const [j,r] of rows.entries()){
    if(!r.drive||j&&s.a===s.b&&s.u===s.v)continue
    const t=frame(j), p=document.createElement('article')
    const title=document.createElement('strong')
    title.textContent=s[angles[j]]+' · H3 Image · '+t.study.sampler.toUpperCase()+' · seed '+t.study.seed
    copyPrompt(p,t.study.prompt)
    p.append(title,guideStrip(t),document.createTextNode(t.study.prompt))
    box.append(p)
  }
  promptButton(tabs,'Inputs + prompt')
}
const photoMenu='3575c3b8f9025fef220c37d7fb327f3711b697f887001ca3314d2a6b26222690'
const photoSamples=new Map()
const slopeIndex='23619bb8b35d25a3f496ed578963ac0540bcf6af27bf5ea4bf91b50ba5f8032b'
let slopeData
function cachedTile(tile,decode) {
  if(!/^[a-f0-9]{64}\.json$/.test(tile))throw Error('Missing numerical tile')
  if(!photoSamples.has(tile)){
    if(photoSamples.size>=8)photoSamples.delete(photoSamples.keys().next().value)
    photoSamples.set(tile,json('data/'+tile).then(decode).catch(error=>{
      photoSamples.delete(tile)
      throw error
    }))
  }
  return photoSamples.get(tile)
}
async function slopeReading(stage,id,x,y,step) {
  slopeData??=json('data/'+slopeIndex+'.json').catch(error=>{slopeData=null;throw error})
  const table=await slopeData
  if(table.schema!==1||table.menu!==photoMenu||table.step!==step)throw Error('Wrong slope stage')
  const read=await cachedTile(table.stages[stage][id],decodeSlopes)
  return read(x%step,y%step)
}
const fields={colour:'Photo',normal:'Normals',depth:'Depth',slope:'Slopes of depth',
  agreement:'Angular difference',outline:'Outline changes'}
const fieldNotes={
  colour:'The original 5,632 × 8,448 photo fixes the camera and outline.',
  normal:'RGB gives the direction facing right, up and toward the camera.',
  depth:'Lighter is nearer. The scale assumes a height of 1.71 m.',
  slope:'Slopes show the local direction calculated from adjacent depths. Amber means a missing neighbour.',
  agreement:'Direction mismatch between the predicted normals and depth slopes. Dark teal ≤ 5°, mint ≤ 10°, amber ≤ 25°, red above 25°, purple where a neighbour is missing.',
  outline:'Teal remains. Pink marks 266 backdrop pixels removed from the earlier outline at four finger gaps. No pixels were added.'
}
function mapLabel(i) {
  const ch=s[channels[i]],d=rows[i].geometryStudy.delivery
  if(ch==='colour')return 'Original photo'
  if(ch==='agreement')return 'Predicted vs depth-derived directions'
  if(ch==='outline')return d.changes?'Restored '+d.changes.added.toLocaleString()+' · Removed '+d.changes.removed.toLocaleString():'Pink · removed backdrop'
  if(ch==='slope')return 'Calculated from adjacent depths'
  if(ch==='depth')return d.id==='joined'?'Before diagonal correction':'Brighter is closer'
  return d.id==='body'?'Single prediction on photo grid':'28 windows · camera space'
}
function mapDownload(i) {
  const link=panels[i].get('a'), ch=s[channels[i]], d=rows[i].geometryStudy.delivery
  const key=ch==='slope'?'depth':ch
  const data=d.downloads[key]
  const file=data||frame(i).images[ch]
  if(!/^[a-f0-9]{64}\.png$/.test(file))throw Error('Missing native map')
  link.removeAttribute('target')
  link.href='data/'+file
  link.download='orla-front-'+d.id+'-'+(data?key+'16':ch)+'.png'
  link.textContent=(data?ch==='slope'?'Depth 16':'16-bit':'PNG')+' ↓'
  link.title='Download '+(data?'16-bit ':'')+fields[data?key:ch].toLowerCase()+' · 5,632 × 8,448'
  link.setAttribute('aria-label',link.title)
}
function mapReading(i) {
  const p=panels[i],d=rows[i].geometryStudy.delivery,box=p.get('.windows')
  const {step,tiles,windows}=d.pixels
  const x=s.mx, y=s.my, ch=s[channels[i]], stage=s[names[i]]
  box.hidden=!s.on
  if(!s.on){p.mapMark=null;return}
  const mark=[x,y,ch,stage].join(',')
  if(p.mapMark===mark)return
  p.mapMark=mark
  box.title=''
  const id=Math.floor(x/step)+','+Math.floor(y/step)
  const tile=tiles[id]
  const empty='Outside the silhouette'
  if(!tile){box.textContent=empty;return}
  const showSlope=s.geometry===photoMenu&&['slope','agreement'].includes(ch)
  box.textContent='Reading map values…'
  const format=v=>v.map(t=>t.toFixed(3)).join(', ')
  Promise.all([cachedTile(tile,decodeSamples),showSlope?slopeReading(stage,id,x,y,step):null])
    .then(([read,result])=>{
      if(p.mapMark!==mark)return
      const v=read(x%step,y%step)
      if(!v){box.textContent=empty;return}
      if(showSlope){
        if(!result)throw Error('Different slope support')
        box.title='Derived from adjacent float depths. The angle compares this direction to the predicted normal at the same pixel.'
        box.textContent=result.slope?'From depth ('+format(result.slope)+') · '+result.degrees.toFixed(2)+'° from prediction':
          'Missing neighbour · Direction unavailable here'
        return
      }
      const src=windows[v.leading]
      const crop=src?.replace(/([a-z])([0-9])$/,'$1 $2').replace(/([a-z])([A-Z])/g,'$1 $2').toLowerCase()
      const origin=crop?' · Main crop '+crop:''
      box.textContent='Predicted normal ('+format(v.normal)+') · Depth '+v.mm.toFixed(3)+' mm'+origin
      box.title='Decoded from the 16-bit files. Positive height is closer.'+(src?' The last label is the most heavily weighted normal window.':'')
    }).catch(()=>{
      if(p.mapMark===mark)box.textContent=showSlope?'Slope reading unavailable. See Method to check the stage.':
        'Pixel unavailable. Open the 16-bit file to check this sample.'
    })
}
function showPhotoMaps(tabs){
  document.body.classList.add('photoMaps')
  $('verdict').textContent='Orla · Front maps'
  $('budget').textContent='One photo · 5,632 × 8,448'
  $('sync').hidden=true
  $('mark').textContent='Inspect a pixel'
  $('mark').title='Click a point to read its normal and depth in both panels. Copy link keeps the pixel and both views.'
  $('prompts').setAttribute('aria-label','How the maps were made')
  $('foot').firstElementChild.textContent='Drag to pan · Wheel to zoom · Shift for one side'
  const modes=[['Photo + normals','colour','normal'],['Photo + depth','colour','depth'],
               ['Both maps','normal','depth'],['Check slopes','normal','slope'],['Differences','colour','agreement']]
  for(const [text,l,r] of modes)button(tabs,text,()=>{
    Object.assign(s,{l,r})
    update().catch(fail)
  },s.l===l&&s.r===r)
  for(const [i,p] of panels.entries()){
    p.get('.view').hidden=true
    p.get('.pick').setAttribute('aria-label',panelLabel(i)+' stage')
    p.get('.channel').setAttribute('aria-label',panelLabel(i)+' layer')
    p.get('.pick').title='Choose the stage of processing to inspect'
    p.get('.channel').title='Choose the image or diagnostic to display'
    mapDownload(i)
  }
  const main=$('prompts')
  main.replaceChildren()
  for(const [i,row] of rows.entries()){
    if(i&&s.a===s.b)continue
    const article=document.createElement('article')
    const name=document.createElement('strong')
    name.textContent=row.h3Study
    const info=document.createElement('p')
    info.textContent=frame(i).study.prompt
    const record=document.createElement('a')
    record.textContent='Measurement record ↗'
    record.href='data/'+s[names[i]]+'.json'
    record.target='_blank'
    record.rel='noopener'
    article.append(name,info,record)
    main.append(article)
  }
  promptButton(tabs,'Method')
  const active=new Set([s.l,s.r])
  $('topic').textContent=s.a===s.b?rows[0].h3Study:rows.map(r=>r.h3Study).join(' vs ')
  const notes=[...active].filter(k=>k!=='colour'||active.size===1).map(k=>fieldNotes[k])
  if(s.a===s.b&&!active.has('outline')&&!active.has('agreement'))notes.push(frame(0).note)
  else if(active.has('outline')&&rows.every(r=>r.geometryStudy.delivery.changes)){
    notes[notes.indexOf(fieldNotes.outline)]='Teal is the original silhouette. Gold restores visible foot pixels. Pink removes backdrop at the finger gaps and between the legs. Each panel compares its stage with the original outline.'
  }
  else if(s.a!==s.b&&active.size===1&&s.l==='normal'&&rows[0].stats.normal.field===rows[1].stats.normal.field)
    notes.push('These normals are identical. Only the depth changed.')
  $('reason').textContent=notes.join(' ')
}
function showGeometry(tabs){
  if(rows.every(r=>r.geometryStudy?.delivery))return showPhotoMaps(tabs)
  $('budget').textContent='Orla · same front · predicted geometry'
  const registered=rows.every(r=>r.geometryStudy.registration)
  const views=registered?[['Photo','colour','matchedGap'],['Matched grid','matchedGap','matchedGap'],
    ['Direct fit','directGap','directGap'],['Resize effect','pathGap','pathGap'],['Slopes','slope','slope']]:
    [['Colour', 'colour','normal'],['Normals','normal','normal'],['Depth','depth','depth'],
    ['Depth vs normals','depth','normal'],['Slopes','slope','normal'],['Across covers','normal','normal','Torso']]
  for(const [text,l,r,region] of views){
    if(!frame(0).images[l]||!frame(1).images[r])continue
    button(tabs,text,()=>{
      clear()
      if(region)reset(region)
      Object.assign(s,{l,r})
      update().catch(fail)
    },s.l===l&&s.r===r&&(region?s.region===region:!(l==='normal'&&r==='normal'&&s.region==='Torso')))
  }
  const box=$('prompts')
  box.replaceChildren()
  for(const [i,row] of rows.entries()){
    if(i&&s.a===s.b)continue
    const f=frame(i), p=document.createElement('article')
    const title=document.createElement('strong')
    title.textContent=row.geometryStudy.method
    const desc=document.createElement('p')
    desc.textContent=f.study.prompt
    p.append(title,desc)
    box.append(p)
  }
  promptButton(tabs,'Method')
  $('topic').textContent=s.a===s.b?rows[0].h3Study:rows.map(r=>r.h3Study).join(' vs ')
  $('reason').textContent=[...new Set(rows.map((r,i)=>frame(i).note||r.finding))].join(' ')
  if(registered){
    const gaps=rows.map((row,i)=>row.geometryStudy.registration[s[channels[i]]])
    if(!gaps.some(Boolean))return
    const caption={directGap:'Direct fit vs original',matchedGap:'Matched grid vs original',pathGap:'Two resize paths'}
    const differences=gaps.flatMap((stat,i)=>stat?[
      names[i].toUpperCase()+' · '+stat.over2.toLocaleString()+' over 2 mm ('+pct(stat.over2/stat.valid)+')'
    ]:[])
    const distinct=[...new Set(gaps.flatMap((stat,i)=>stat?[caption[s[channels[i]]]]:[]))]
    $('topic').textContent=distinct.join(' / ')+'　'+differences.join('　')
    $('reason').textContent='Teal ≤ 2 mm · Gold > 2 mm · Red > 5 mm · Dark outside measured areas. '+
      'On gold or red pixels no depth can be within 1 mm of both estimates. Scale assumes 1.71 m.'
  }
}
function showH3(){
  const set=catalog.orla,tabs=$('tabs')
  tabs.replaceChildren()
  if(geometryChoices)return showGeometry(tabs)
  if(rows.some(r=>r.drive))return showDrive(tabs)
  if(rows.every(r=>r.scanPose))return showScanPose(tabs)
  if(rows.some(r=>r.scanFront))return showCaptureFront(tabs)
  if(bodyReview){
    const {report,native,steps}=bodyReview
    const side=names.findIndex(key=>s[key]===native)
    const name=side<0?'':s[angles[side]]
    const step=steps.findIndex(row=>row.view===name)+1
    const back=$('backToSculpt')
    back.href=step?'/sculpt/?'+new URLSearchParams({walk:report,step}):'/sculpt/'
    back.textContent=step?'Sculpt · '+name+' ↗':'Sculpts ↗'
  }
  $('budget').textContent=s.a===s.b?rearComparison(frame(0),frame(1)):''
  showPrompts(tabs)
  const history=document.createElement('details')
  const summary=document.createElement('summary')
  summary.textContent='Earlier trials'
  history.append(summary)
  const related=document.createElement('details')
  const more=document.createElement('summary')
  more.textContent='Related comparisons'
  related.append(more)
  let destination=related
  function pair(label,a,b,region='Face',q={}){
    if(!a||!b)return
    const link=document.createElement('a')
    link.href=url({person:'orla',a,b,region,...q})
    link.textContent=label
    if(a===s.a&&b===s.b&&(!q.u||q.u===s.u)&&(!q.v||q.v===s.v)&&
      (q.l||'colour')===s.l&&(q.r||'colour')===s.r&&s.region===region)link.setAttribute('aria-current','page')
    destination.append(link)
  }
  const pick=k=>set['h3-'+k]?.key
  const i=rows[1].h3Study?1:0,f=frame(i),id=s[names[i]],v=s[angles[i]]
  const at=(f.form||f.mesh)?v:'Front'
  const fresh=['direct','signed'].includes(f.study?.source)||!!f.sample?.fit
  const surfaces=set['h3-review_final']||set['h3-review_pilot']||set['h3-review_mixed']||set['h3-review_volume']||set['h3-review_blend']
  const orbit=orbitStudy(set)
  const candidates=set['h3-orbitSubset']||set['h3-orbitReserveSubset']
  const turn=orbit?.key||pick('final')||pick('pilot')||pick('mixed')||pick('sweep')||pick('primary')
  const anchor=pick('final')||pick('pilot')||pick('blend48')||pick('even48')||pick('active48')||pick('active16')||pick('primary')
  const proof=pick('sensitivity48')
  if(rows.every((row,k)=>row.h3Study&&frame(k).images.nearNormal&&frame(k).images.nearDepth)){
    const choices=[['Colour','colour'],['Depth','nearDepth'],['Normals','nearNormal'],['Bend','nearBend']]
    for(const [label,ch] of choices){
      if(![0,1].every(k=>frame(k).images[ch]))continue
      const active=rows.map((r,i)=>regionChannel(frame(i),s.region,ch))
      const b=button(tabs,'Both · '+label,()=>{
        ;[s.l,s.r]=active
        update().catch(fail)
      },s.l===active[0]&&s.r===active[1])
      b.title='Keep both selected views, marks, pan and zoom'
    }
  }
  if(turn){
    if(turn!==pick('primary'))pair('Rotation',turn,turn,'Fit',{u:'Front',v:orbit?'L 45':set['h3-final']?'Right':'Left',free:1})
    if(orbit){
      if(candidates){
        const target=candidates.views.includes(v)?v:'Front'
        pair('Camera subsets',candidates.key,candidates.key,'Fit',
          {u:target,v:target,l:'eligible',r:'eligible'})
      }
      const angle=orbit.views.includes(v)?v:'L 45'
      const conflict=pick('orbitConflicts')||pick('orbitFirstConflicts')
      pair('Outline conflicts',conflict,conflict,'Fit',{u:angle,v:angle,l:'conflict6',r:'conflict10'})
      const limbs=pick('orbitSelectedDetail')||pick('orbitLimbs')
      pair('Hands & feet',limbs,limbs,'Fit',{u:'Front other hand',v:'Front other hand',l:'normal',r:'nearNormal'})
      if(set['h3-final']?.views.includes(angle))pair('Previous turn',pick('final'),orbit.key,s.region,{u:angle,v:angle})
      if(f.images.guide&&rows[i].role.startsWith('h3-orbit')){
        pair('Camera guide',id,id,'Fit',{u:v,v,l:'guide',r:'colour'})
        pair('Outline error',id,id,'Fit',{u:v,v,l:'guide',r:'deviation'})
      }
    }
    if(f.images.arcSamples)pair('Edge samples',id,id,'Hips',{u:v,v,l:'arcSamples',r:'nearNormal'})
    if(f.images.outlineFit)pair('Fitted outline',id,id,'Fit',{u:v,v,l:'colour',r:'outlineFit'})
    if(!f.window&&rows[i].role.startsWith('h3-orbit')){
      for(const site of ['head','hand','other hand','foot A','foot B']){
        const label=v+' '+site
        const local=['orbitSelectedDetail','orbitLimbs','orbitDetail'].map(k=>set['h3-'+k])
          .find(c=>c?.views.includes(label)&&c.sources?.[label]===f.source)
        if(local)
          pair('Local '+site,local.key,local.key,'Fit',{u:label,v:label,l:'normal',r:'nearNormal'})
      }
    }
    if(rows.some(r=>r.role.startsWith('h3-orbit')))destination=history
    pair('Design',set['signed-design']?.key,anchor,'Fit')
    pair('Face',pick('guide'),anchor)
    pair('Projection',pick('profiles'),pick('profiles'),'Torso',{u:'Left',v:'Right',free:1})
    const single=pick('singleFields')||pick('singleRear')
    const rear=single||pick('rearFields')||pick('afterRear')
    pair('Rear change',rear,rear,'Hips',{u:'Original',v:single?'Single':'Positive',free:1})
    if(f.posterior){
      const audit=pick('rearAudit')
      const left=s.u!==v&&set['h3-rearAudit']?.views.includes(s.u)?s.u:v==='Original'?'Single':'Original'
      pair('Rear colour',audit,audit,'Hips',{u:left,v,free:1})
      pair('Usable pixels',audit,audit,'Hips',{u:left,v,l:'textureMargin',r:'textureMargin',free:1})
      pair('Show margin',audit,audit,'Hips',{u:v,v,r:'textureMargin'})
      const measured=pick('singleFields')||pick('rearFields')
      const hasBoth=measured&&[left,v].every(k=>set[pick('singleFields')?'h3-singleFields':'h3-rearFields'].views.includes(k))
      const compare=hasBoth?{u:left,v,free:1}:{u:'Original',v:'Anatomy',free:1}
      pair(hasBoth?'Rear normals':'Earlier normals',measured,measured,'Hips',{...compare,l:'nearNormal',r:'nearNormal'})
      pair(hasBoth?'Rear depth':'Earlier depth',measured,measured,'Hips',{...compare,l:'nearDepth',r:'nearDepth'})
    }
    if(pick('sources')){
      const angle=set['h3-sources'].views.includes(v)?v:'Rear'
      pair('Colour sources',pick('sources'),pick('sources'),'Fit',{u:angle,v:angle,l:'skinFour',r:'skinTen'})
    }
    pair('Light',pick('lighting'),pick('lighting'),'Face',{u:'Tent',v:'Fill',free:1})
    pair('Edit settings',pick('settings'),pick('settings'),'Fit',{u:'Euler',v:'New seed',free:1})
    pair('Euler vs LCM',pick('samplers'),pick('samplers'),'Hand',{u:'Euler',v:'LCM',free:1,native:1})
    pair('Coverage',pick('coverage48'),pick('coverage48'),'Torso',{u:'Original',v:set['h3-coverage48']?.views.includes('Low')?'Low':'Inward',free:1})
    pair('Soft edge test',pick('rims'),pick('rims'),'Fit',{u:'Hard',v:'Quarter',l:'control',r:'control',free:1})
    pair('Head & hand',pick('local48'),pick('local48'),'Fit',{u:'Front head',v:'Front head',l:'normal',r:'nearNormal'})
    if(!f.probe)pair('Is it colour?',proof,proof,'Fit',{u:'Hue',v:'Hue',l:'before',r:'colour'})
    if(!f.result&&surfaces){
      const angle=surfaces.views.includes(v)?v:'Front'
      pair('Sculpt comparison',surfaces.key,surfaces.key,'Torso',{u:angle,v:angle,l:'guardNormal',r:'broadNormal'})
    }
    if(pick('review_final')){
      pair('Right contour',pick('review_final'),pick('review_final'),'Torso',{u:'Right',v:'Right',r:'volumeNormal'})
      pair('4 vs 6 fitted',pick('review_pilot'),pick('review_final'),'Fit',{u:'L 45',v:'L 45',l:'volumeNormal',r:'volumeNormal'})
      const check=['L 45','R 45','High','Low'].includes(v)?v:'L 45'
      pair('Camera check',pick('review_final'),pick('review_final'),'Fit',{u:check,v:check,l:'requestedError',r:'jointsError'})
    }
    if(!f.sample){
      const sample=set['h3-native']||set['h3-native4']
      if(sample){
        const k=sample.views.includes('Waist')?'Waist':sample.views[0]
        pair('Skin patches',sample.key,sample.key,'Fit',{u:k,v:k,l:'fine',r:'obliqueFine'})
      }
    }
    destination=history
    pair('First sheet',pick('primary'),pick('primary'),'Fit',{u:'Front',v:'Left',free:1})
    pair('Portrait only',pick('guide'),pick('portrait48'))
    pair('Missing eyes',pick('portrait16'),pick('portrait48'))
    pair('Brow & lashes',pick('primary'),anchor)
    pair('16 vs 48 MP',pick('active16'),pick('active48'))
    pair('Hands',pick('active16'),pick('active48'),'Hand')
    pair('Sheet failure',pick('direct4'),pick('orbit4'),'Fit',{u:'Sheet',v:'Sheet'})
    pair('Missed angle',pick('sweep'),pick('mixed'),'Fit',{u:'L 45',v:'L 45'})
    pair('First sculpt',pick('review_volume'),pick('review_volume'),'Torso',{l:'rawNormal',r:'volumeNormal'})
    if(fresh)pair('Other experiments',pick('photo16'),pick('texture16'))
    destination=related
  }
  if(f.window){
    pair('Local prediction',id,id,'Fit',{u:v,v,l:'colour',r:'nearNormal'})
    pair('Normals by scale',id,id,'Fit',{u:v,v,l:'normal',r:'nearNormal'})
    pair('Depth by scale',id,id,'Fit',{u:v,v,l:'depth',r:'nearDepth'})
    if(f.images.fullContext)pair('Include backdrop',id,id,'Fit',{u:v,v,l:'fullContext',r:'cropContext'})
  }
  if(f.quality&&rows[i].frames['New seed']){
    for(const [name,v] of [['Sampler','Texture'],['Guide','Trim'],['Size','16 MP'],['Seed','New seed']]){
      pair(name,id,id,'Fit',{u:'Euler',v,free:1})
    }
  }
  if(f.probe){
    pair('Inputs',id,id,'Fit',{u:v,v,l:'before'})
    pair('Normal change',id,id,'Fit',{u:v,v,r:'control'})
    pair('Depth change',id,id,'Fit',{u:v,v,r:'controlZ'})
    if(rows[i].frames.Quarter){
      for(const [label,ch] of [['Marks','colour'],['Normals','control'],['Depth','controlZ']]){
        pair('Hard vs soft · '+label,id,id,'Fit',{u:'Hard',v:'Quarter',l:ch,r:ch,free:1})
      }
    }else pair('Two fronts',pick('sensitivity4'),proof,'Fit',{u:v,v,l:'control',r:'control'})
    if(rows[i].frames.Filtered){
      pair('Filter · normals',id,id,'Fit',{u:'Blue',v:'Filtered',l:'control',r:'control',free:1})
      pair('Filter · depth',id,id,'Fit',{u:'Blue',v:'Filtered',l:'controlZ',r:'controlZ',free:1})
    }
  }
  if(!fresh){
    pair('Design fit',pick('shape'),pick('shape'),'Fit',{u:'Left',v:'Left',l:'design'})
    pair('Withheld',pick('rest'),pick('shape'),'Fit',{u:'L 45',v:'L 45',l:'difference',r:'difference'})
    pair('Mannequin',pick('form'),pick('form'),'Fit',{u:at,v:at,r:'labels'})
    pair('Layer vs normals',pick('form'),pick('form'),'Torso',{u:at,v:at,l:'labels',r:'normal'})
    pair('Layer vs depth',pick('form'),pick('form'),'Torso',{u:at,v:at,l:'bands',r:'depth'})
    pair('Portrait',pick('guide'),f.form||f.sample?pick('cast16'):id,'Face',{v:f.form||f.sample?'Front':v})
    pair('Prompt',pick('portrait'),pick('photo48'))
    pair('Resolution',pick('photo16'),pick('photo48'))
    pair('Sampler',pick('photo16'),pick('texture16'))
    if(pick('flat16')){
      pair('Light',pick('texture16'),pick('flat16'))
      pair('Crops',pick('flat16'),pick('tight16'))
    }else pair('Light + crops',pick('texture16'),pick('tight16'))
    pair('Colour',pick('tight16'),pick('ink16'),'Torso')
    pair('First guided front',pick('cast16'),pick('cast16'),'Fit',{l:'guide'})
    pair('Face guide',pick('cast16'),pick('blank16'),'Face')
    pair('35° above',pick('words_cast16_high'),pick('guided_cast16_high'),'Fit',{u:'High',v:'High'})
    pair('Profile crop',pick('guided_cast16_left'),pick('crop_cast16_left'),'Fit',{u:'Left',v:'Left'})
    pair('Turn',pick('ring'),pick('ring'),'Fit',{u:'Front',v:'Left',free:1})
    pair('Skin samples',pick('pores'),pick('pores'),'Fit',{u:'Cheek',v:'Cheek',r:'obliqueColour'})
  }
  if(f.sample){
    for(let k=0;k<2;k++){
      const sample=frame(k).sample
      if(!sample?.display||k===1&&s.a===s.b&&s.u===s.v)continue
      const q=nativeSampleQuery('orla',sample,s[angles[k]],nativeReports.get(sample.display))
      const a=document.createElement('a')
      a.textContent=s.a===s.b&&s.u===s.v?'Original pixels':names[k].toUpperCase()+' · originals'
      a.href=url(q)
      tabs.append(a)
    }
    if([pick('native'),pick('oppositeSkin')].includes(id)){
      const peer=set[id===pick('native')?'h3-oppositeSkin':'h3-native']
      if(peer?.views.includes(v)){
        pair('Other oblique',peer.key,peer.key,'Fit',{u:v,v,l:'fine',r:'obliqueFine'})
        pair('Both obliques',pick('native'),pick('oppositeSkin'),'Fit',{u:v,v,l:'obliqueColour',r:'obliqueColour'})
      }
    }
    for(const [name,l,r] of [['Same rays','colour','obliqueColour'],['Broad','broad','obliqueBroad'],
        ['Fine','fine','obliqueFine'],['Round trip','fine','returnFine'],['Half size','fine','halfFine'],['1 px shift','fine','offsetFine']]){
      if(f.images[r])pair(name,id,id,'Fit',{u:v,v,l,r})
    }
  }
  if(f.images.guide)pair('Target vs result',id,id,'Fit',{u:v,v,l:'guide'})
  if(f.matching){
    pair('Alignment',id,id,'Fit',{u:v,v,r:'deviation'})
    pair('Skin check',id,id,'Torso',{u:v,v,r:'candidate'})
  }
  if(f.maps&&!f.window){
    pair('Depth',id,id,'Torso',{u:v,v,r:'nearDepth'})
    pair('Normals',id,id,'Torso',{u:v,v,r:'nearNormal'})
    pair('Edges',id,id,'Torso',{u:v,v,r:'nearBend'})
    if(f.control?.clear){
      pair('Test spot',id,id,'Waist',{u:v,v,l:f.images.spot?'spot':'nearNormal',r:'control'})
      if(f.images.controlZ)pair('Depth change',id,id,'Waist',{u:v,v,l:'spot',r:'controlZ'})
    }
    if(f.images.excluded)pair('Excluded',id,id,'Torso',{u:v,v,l:'nearNormal',r:'excluded'})
    if(f.mesh){
      pair('Normals vs mesh',id,id,'Torso',{u:v,v,l:'nearNormal',r:'meshNormal'})
      pair('Depth vs mesh',id,id,'Torso',{u:v,v,l:'nearDepth',r:'meshDepth'})
    }
  }
  if(f.sources){
    pair('4 vs 6 cameras',id,id,'Fit',{u:v,v,l:'skinFour',r:'skinSix'})
    pair('8 vs 10 cameras',id,id,'Fit',{u:v,v,l:'skinLevel',r:'skinTen'})
    pair('Pose sensitivity',id,id,'Fit',{u:v,v,l:'skinTen',r:'skinStable'})
    pair('Original vs sources',id,id,'Hips',{u:'Rear',v:'Rear',r:'skinTen'})
  }
  if(f.result){
    const {index,builds,stage}=f.result
    pair('Before & after',id,id,'Torso',{u:v,v,l:'rawNormal',r:stage+'Normal'})
    if(builds.broad)pair('Hard vs gradual',id,id,'Torso',{u:v,v,l:'guardNormal',r:'broadNormal'})
    if(builds.volume)pair('Starting shape',id,id,'Fit',{u:v,v,l:'broadNormal',r:'volumeNormal'})
    pair('Surface depth',id,id,'Torso',{u:v,v,l:'rawDepth',r:stage+'Depth'})
    pair('Support',id,id,'Fit',{u:v,v,r:'surfaceSupport'})
    const open=document.createElement('a')
    open.textContent='Sculpts ↗'
    open.href='/sculpt/?'+new URLSearchParams({a:builds.raw,b:builds[stage],v:index})
    tabs.append(open)
  }
  if(related.childElementCount>1)tabs.append(related)
  if(history.childElementCount>1)tabs.append(history)
  const notes=rows.flatMap((r,j)=>r.h3Study?[frame(j).note]:[])
  $('topic').textContent=rows[i].h3Study+' · '+v
  const orbitRows=rows.filter(r=>r.role?.startsWith('h3-orbit'))
  $('reason').textContent=[...new Set([...orbitRows.map(r=>r.finding),...notes.filter(n=>!orbitRows.length||n!=='Pending review')])].join(' ')
  if([s.l,s.r].includes('arcSamples'))$('reason').textContent+=' Green marks the upper arc of the lower patch. Gold marks the ends of the comparison chords eight pixels either side. Occlusion folds can inflate the whole boundary reading.'
  const updated=rows.map((row,k)=>{
    const old=frame(k),latest=set[row.role]
    const migrated=old.maps||['h3-coverage48','h3-blend48','h3-compact48','h3-even48','h3-inset48','h3-fade48'].includes(row.role)
    return migrated&&old.study?.source==='direct'&&latest?.views.includes(s[angles[k]])&&latest.key!==s[names[k]]?latest.key:s[names[k]]
  })
  if(updated[0]!==s.a||updated[1]!==s.b){
    const open=document.createElement('a')
    open.textContent='Open current maps'
    open.href=url({...s,a:updated[0],b:updated[1]})
    tabs.prepend(open)
    $('reason').textContent+=' Archived comparison. Open current maps to see the latest predictions and foreground range in this framing.'
  }
  if([s.l,s.r].some(c=>c==='depth'||c==='nearDepth')&&f.ranges){
    $('reason').textContent+=' Brighter is nearer. Each depth image uses its own 1st to 99th percentiles on valid subject pixels.'
  }
  if([s.l,s.r].includes('excluded'))$('reason').textContent+=' In the protected fit, blue and an amber margin of 1% of the frame height supply no local surface updates. The entire silhouette remains in use.'
  if([s.l,s.r].some(c=>c.startsWith('mesh')))$('reason').textContent+=' Mesh channels show a fitted mannequin. Its surface ignores all colour labels. Raw predictions may read colour as relief. Depth scales and normal conventions differ.'
  if(f.matching){
    const m=f.matching
    if(f.job?.startsWith('shot_')&&[s.l,s.r].some(c=>c==='guide'||c==='deviation')){
      $('reason').textContent+=f.job.endsWith('_standard')?
        ' The grey figure is the standard MakeHuman HM08 body. Only its camera changes. The photograph supplies appearance. The template supplies no vertices to the sculpt.':
        ' The grey figure is a camera guide. It uses Orla’s front outline, profile thickness and estimated front and rear depth. Only the resulting photographs and their own maps go into the sequential sculpt.'
    }
    $('reason').textContent+=' Fixed camera · '+pct(m.overlap)+' outline overlap'+(m.pigment==null?'':' · '+pct(m.pigment)+' blue overlap')+' · 90th percentile edge distance '+m.contour90+' px at '+m.width+' px wide.'
    if([s.l,s.r].includes('deviation'))$('reason').textContent+=' Blue is missing, orange is extra.'+(m.pigment==null?'':' Pink marks a colour mismatch.')
    if([s.l,s.r].includes('candidate'))$('reason').textContent+=' Blue is masked. Amber and purple lack support. Remaining pixels still need lighting and consistency checks.'
  }
  $('angleTable').hidden=true
  $('angleNumbers').replaceChildren()
  $('edgeTable').hidden=true
  $('edgeNumbers').replaceChildren()
  const lights=rows.flatMap((r,j)=>{
    const g=frame(j).light
    if(!g||j===1&&s.a===s.b&&s.u===s.v)return []
    return [[r.h3Study,g.pairs.forehead,g.pairs.temple,g.pairs.cheek,g.side+(g.flag?' · check':''),g.tail,pct(g.clipped)]]
  })
  $('lightNumbers').replaceChildren()
  $('lightTable').hidden=!lights.length||s.region!=='Face'
  if(lights.length)table('lightNumbers','Face exposure in stops. Negative means image right is darker. Check a median difference over ⅓ stop. Local brightening is the 99th percentile over a soft neighbourhood. Pigment and shape also contribute.',
    ['Front','Forehead','Temple','Cheek','Median','Local brightening','Clipped'],lights)
  if(f.projectionFit){
    $('angleTable').hidden=false
    const selected=rows[i].views.length>1||s.a===s.b?rows[i].views.map(k=>[k,rows[i].frames[k]]):
      rows.flatMap((r,j)=>frame(j).projectionFit?[[names[j].toUpperCase()+' · '+s[angles[j]],frame(j)]]:[])
    table('angleNumbers','Yaw / elevation in degrees. Search uses the fitted mannequin, centered outlines and a small weight for blue placement. The alternative is another plausible direction. Joint estimates are separate. A match can partly reflect the guide itself.',
      ['View','Target','Outline fit','Overlap','Alternative','Joints','Check'],selected.map(([k,a])=>{
        const c=a.projectionFit
        if(!c)return [k,'—','—','—','—','—','Missing']
        const joints=a.camera
        return [k,c.target.join(' / '),c.yaw+' / '+c.pitch,pct(c.score),c.alternative.join(' / '),
          joints?joints.yaw+' / '+joints.pitch:'—',c.status+(joints&&joints.status!=='Near target'?' · '+joints.status:'')]
      }))
  }else if(f.bilateral){
    $('angleTable').hidden=false
    const showRange=Object.hasOwn(f,'rangeAxes')
    const axisNote=showRange?' Range estimates tilt between shoulders and ankles in the point map. Overlapping wrists cannot supply yaw. All estimates are uncertain.':' Front and rear views give too little evidence for a second estimate of elevation.'
    const showFit=!!f.shapeFit
    const fitNote=showFit?' Shape fits the colour outline to a coarse volume from the front, right and rear. Overlap is intersection over union after alignment. These three inputs also define the volume.':''
    if(showFit&&[s.l,s.r].includes('outlineFit')){
      const m=f.shapeFit
      $('reason').textContent+=' Green is shared. Orange extends beyond the estimate. Blue is missing. '+pct(m.iou)+' overlap after fitting, median edge error '+m.medianPx+' px and 90th percentile '+m.p90Px+' px at '+m.height+' px subject height.'
    }
    table('angleNumbers','Yaw / elevation in degrees. Joints use the front and right profile. Spans use the front and paired shoulders, elbows and wrists. Both use the same predicted landmarks.'+axisNote+fitNote,
      ['View','Target','Joints','Spans',...showRange?['Range']:[],...showFit?['Shape','Overlap']:[],'Residual','Assessment'],rows[i].views.map(k=>{
        const {camera:c,bilateral:b,rangeAxes:r,shapeFit:m,turnCheck:t}=rows[i].frames[k]
        const degrees=q=>q.yaw==null?'—':q.yaw+' / '+q.pitch
        let label=b.status==='Measured'?c.status:b.status
        if(b.status==='In line'&&c.status==='Off target')label='Verify elevation'
        if(c.status==='Anchor'&&b.status!=='Wrong direction')label='Anchor'
        if(r&&Math.abs(r.pitch-c.pitch)>8&&label!=='Wrong direction')label='Verify elevation'
        if(t&&t.status!=='Consistent spans'&&label!=='Wrong direction')label=t.status
        return [k,c.target.join(' / '),degrees(c),degrees(b),...showRange?[r?(r.yaw??'—')+' / '+r.pitch:'—']:[],...showFit?[degrees(m),pct(m.iou)]:[],pct(c.residual),label]
      }))
    if(f.bilateral.status==='Wrong direction')$('reason').textContent+=' Rejected. Both nose and toes face the other way. The camera name records the request.'
    if(f.turnCheck&&f.turnCheck.status!=='Consistent spans')$('reason').textContent+=' '+f.turnCheck.status+'. Width relative to the front is '+pct(Math.abs(f.turnCheck.head))+' across facial landmarks and '+pct(Math.abs(f.turnCheck.body))+' across the upper body.'
  }else if(f.camera){
    $('angleTable').hidden=false
    table('angleNumbers','Target and fitted yaw / elevation in degrees. Front and '+(f.camera.profile||'Left')+' supply reference joints. Wrist sensitivity is the yaw change when both wrists are omitted. Residual is a fraction of body height. A fit can absorb pose changes.',
      ['View','Target','Fit','Without wrists · Δ','Residual','Assessment'],rows[i].views.map(k=>{
        const c=rows[i].frames[k].camera
        const warning=c.status==='Anchor'&&(c.wristSensitivity>8||c.residual>.025||Math.abs(c.yaw-c.target[0])>8)
        return [k,c.target.join(' / '),c.yaw+' / '+c.pitch,c.wristSensitivity+'°',pct(c.residual),warning?'Check anchor':c.status]
      }))
  }
  if(f.form&&f.score){
    $('angleTable').hidden=false
    table('angleNumbers','Overlap excluding hair and feet, rows 290–1149. Middle includes the arms, rows 355–742. Both compare with the dressed outer silhouette. Withheld views are from the same sheet.',
      ['View','Use','Outline','Middle','Forward shortfall'],rows[i].views.map(k=>{
        const c=rows[i].frames[k].score
        return [k,c.held?'Withheld':'Fit',pct(c.overlap),pct(c.middle),c.profile?c.profile.chest+' px at chest · '+c.profile.abdomen+' px at waist':'—']
      }))
  }
  if(f.sample){
    $('angleTable').hidden=false
    const sample=f.sample
    $('reason').textContent+=' '+sample.views.map((label,j)=>label+' at '+sample.pixels[j].join(', ')).join(' → ')+'.'
    const surface=sample.fit?'the reloaded sculpt':'the fitted mannequin'
    if(Object.keys(rows[i].missing||{}).length)$('reason').textContent+=' Unavailable sites include '+Object.keys(rows[i].missing).join(', ')+'.'
    table('angleNumbers','Correlation on fixed rays through '+surface+'. The shift is chosen on broad detail alone. The last three columns use the first image as a control. Round trip sends it through the other camera and back. A low score cannot distinguish drift, light and invented texture.',
      ['Site','Broad','Middle','Fine','Fine after shift','Round trip','½ size','1 px shift'],rows[i].views.map(k=>{
        const p=rows[i].frames[k].sample,d=p.projected
        return [k,...[d.fixed.broad,d.fixed.middle,d.fixed.fine,d.aligned.fine,p.returned?.fixed.fine,p.reduced.fixed.fine,p.shifted.fixed.fine].map(n=>n==null?'—':n.toFixed(3))]
      }))
  }
  if(f.changed)$('reason').textContent+=' Small and broad colour layers affect '+f.changed.map(n=>n.toLocaleString()).join(' and ')+' pixels. Geometry replay changed 0 depth and 0 normal samples.'
  if(rows.some((_,k)=>frame(k).edge?.length)){
    $('edgeTable').hidden=false
    table('edgeNumbers','Blue boundary compared with neighbouring strips in the torso prediction. Larger ratios indicate stronger changes at the edge. A natural crease can also cause this.',
      ['Panel','Region','Samples','Normal turn','Nearby','Depth step ratio'],rows.flatMap((row,k)=>
        k&&s.a===s.b&&s.u===s.v?[]:(frame(k).edge||[]).map(e=>[names[k].toUpperCase(),e.region,e.count,e.turn+'°',e.near+'°',e.ratio+'×'])))
  }
  if(f.control?.clear){
    $('reason').textContent+=' Adding a flat blue test mark to the abdomen changed the predicted normals at its edge by '+f.control.median+'° median and '+f.control.p90+'° at the 90th percentile.'
    if(f.control.outer!=null)$('reason').textContent+=' Distant foreground changed by '+f.control.outer+'°. Median depth change at the mark was '+pct(f.control.zMedian)+' of the depth span versus '+pct(f.control.zOuter)+' farther away.'
    if([s.l,s.r].includes('control'))$('reason').textContent+=' Bright areas show a larger change in normal direction, from black at 0° to white at 12°.'
    if([s.l,s.r].includes('controlZ'))$('reason').textContent+=' Depth change uses the same torso camera. The scale runs from 0 to 5% of the depth span.'
  }
  if(f.probe){
    $('edgeTable').hidden=false
    const subset=rows[i].views.flatMap(k=>{
      const d=rows[i].frames[k].probe
      return [[k,d.boundary,d.away],...(d.upper?[['↳ Upper',d.upper,d.away],['↳ Lower',d.lower,d.away]]:[])]
    })
    const caption=f.probe.radial?'All three tests use the same annulus from 42% to 110% of the radius. The peak is the largest median in a two-pixel ring. Depth uses the original torso span after alignment on distant pixels.':'Median change on a fixed camera. Depth is a percentage of the original torso depth span. Align global depth on distant pixels. Colour controls preserve linear luminance to within 0.005 on a 0–1 scale.'
    table('edgeNumbers',caption,
      ['Test','Edge pixels','Normals','Far away','Depth','Far away'],subset.map(([k,a,b])=>
        [k,a.n,a.normal.toFixed(2)+'°',b.normal.toFixed(2)+'°',a.depth.toFixed(2)+'%',b.depth.toFixed(2)+'%']))
    if(f.probe.radial){
      $('angleTable').hidden=false
      table('angleNumbers','Peak change by distance from the centre. A lower peak can accompany a broader error.',
        ['Test','Normal peak','Normal p90','Depth peak','Depth p90'],rows[i].views.map(k=>{
          const d=rows[i].frames[k].probe
          return [k,d.normalPeak.toFixed(2)+'°',d.boundary.normal90.toFixed(2)+'°',d.depthPeak.toFixed(2)+'%',d.boundary.depth90.toFixed(2)+'%']
        }))
    }
    $('reason').textContent+=' Select a test below either image. Light areas show a larger change. Normal differences span 0–12°, depth differences 0–5%.'
  }
  if(f.window){
    $('angleTable').hidden=false
    table('angleNumbers','Full-frame output and crop prediction on the same rays. Mask overlap uses warm RGB as a rough check. Compare median normal turn and positive, affine-aligned depth residual over common interior. Both are predictions.',
      ['Region','RGB','Whole grid','Crop grid','Overlap · whole / crop','Normal difference','Depth residual'],rows[i].views.map(k=>{
        const w=rows[i].frames[k].window
        return [k,w.native.join(' × '),w.pixels.join(' × '),'768 × 1024',pct(w.whole)+' / '+pct(w.local),
          w.normal==null?'—':w.normal+'°',w.relative==null?'—':pct(w.relative)]
      }))
  }
  if(f.extent){
    $('angleTable').hidden=false
    const ref=rows[i].frames.Original.extent
    const relative=(x,y)=>(100*x/y).toFixed(1)+'%'
    table('angleNumbers','Full-resolution pixels. Navel to first blue at the middle and highest corner. Width is the widest blue row below the navel. Areas use the same colour threshold, relative to Original. These are colour measurements, not inferred opacity.',
      ['Front','Middle','Corner','Width','Lower area','Chest area'],rows[i].views.map(k=>{
        const e=rows[i].frames[k].extent
        return [k,e.gap,e.corner,e.width,relative(e.lower,ref.lower),relative(e.upper,ref.upper)]
      }))
  }
  if(f.posterior){
    $('angleTable').hidden=false
    const first=rows[i].frames.Original.posterior
    table('angleNumbers','Same seed, source and camera request. Upper width is the widest row in the top fifth of the blue. Widths are relative to the hip silhouette. Area is adjusted for figure height. A smaller area alone cannot establish coverage.',
      ['Rear wording','Top from crown','Upper width','Widest row','Area vs original'],rows[i].views.map(k=>{
        const d=rows[i].frames[k].posterior
        return [k,...[d.top,d.upper,d.width,d.area/first.area].map(n=>(100*n).toFixed(2)+'%')]
      }))
    if(f.rearRead){
      $('edgeTable').hidden=false
      $('reason').textContent=rows[i].finding
      if([s.l,s.r].includes('textureMargin')){
        $('reason').textContent+=' Green passes the colour screen. Amber is within 1% of figure height of a rejected pixel. Blue shades show the centre and fade. Grey fails the warm colour check.'
      }
      $('reason').textContent+=' The summary uses a 1% margin in both windows.'
      if(set['h3-singleFields']?.views.includes('Single')){
        $('reason').textContent+=' Open Rear depth or Rear normals for the separate geometry comparison.'
      }else if(set['h3-rearFields']){
        $('reason').textContent+=' Only Original, Anatomy and Positive have depth and normal predictions. Single has colour only.'
      }else $('reason').textContent+=' This study contains colour only.'
      table('edgeNumbers','Native RGB, inner 80% of hip width, from 38% to 55% of figure height. Each margin column counts the warm pixels that remain. Upper window ends at 50% of height with a 1% margin. Fade is the median distance from faint to strong blue on the top edge.',
        ['Rear wording','Words','Top fade','No margin','0.5%','1%','1.5%','Upper window'],rows[i].views.map(k=>{
          const d=rows[i].frames[k].rearRead
          return [k,d.words,d.fade+' px',...[d.clear[0],d.clear[5],d.clear[10],d.clear[15],d.upper].map(n=>(100*n).toFixed(2)+'%')]
        }))
    }
  }
  if(Number.isFinite(f.profile?.blueSpan)&&!f.camera){
    $('angleTable').hidden=false
    table('angleNumbers','Fractions of image height from scalp to soles. Projection measures how far the chest extends past the upper abdomen. The first rear blue row is measured down from the crown. Compare side views only. A turned torso or leaning posture can bias the differences.',
      ['View','Projection','First rear blue','Widest rear blue row'],rows[i].views.flatMap(k=>{
        const p=rows[i].frames[k].profile
        if(!p)return []
        const value=x=>x==null?'—':(100*x).toFixed(2)+'%'
        return [[k,value(p.projection),value(p.top),value(p.blueSpan)]]
      }))
  }
  if(f.neck){
    $('angleTable').hidden=false
    table('angleNumbers','Stops relative to the cheeks. Neck is the darkest of twelve small central windows between 1.82 and 2.40 eye spacings below the pupils. Side compares matched regions on the two halves of the face. Both include shape and colour effects.',
      ['Front','Pupil spacing','Side','Neck','Neck pixel','Local brightening'],rows[i].views.map(k=>{
        const row=rows[i].frames[k]
        return [k,row.focusEyes[2]+' px',row.light.side,row.neck.stop,row.neck.pixel.join(', '),row.light.tail]
      }))
  }
  if(f.quality){
    $('angleTable').hidden=false
    table('angleNumbers','Same rear prompt. Differences checked on the actual graph against Euler. Background residuals use the two windows to either side of the head, measured at 1,600 px wide. Lower RMS means less variation in the paper. Correlation with Euler measures the repeated pattern. Neither scores skin realism.',
      ['Test','Changed','MP','Seed','Time','Paper RMS / 255','95th / 255','Correlation'],rows[i].views.map(k=>{
        const row=rows[i].frames[k],m=row.quality
        return [k,m.change,(row.size[0]*row.size[1]/1e6).toFixed(1),m.seed,Math.round(row.seconds)+' s',m.rms,m.tail,m.repeat]
      }))
  }
  if(rows.every(r=>r.conflicts)&&[s.l,s.r].every(c=>c.startsWith('conflict'))){
    const [a,b]=rows.map(r=>r.conflicts)
    $('reason').textContent='Orange marks pixels with no position along the camera ray that fits the other outlines. The grey area may still contain conflicts. These checks use the registered silhouettes alone.'
    $('angleTable').hidden=false
    table('angleNumbers','The selected camera never tests itself. Each check allows one extra pixel in every other view, plus a margin for the 3 mm ray spacing. Compare pose and camera placement before changing the surface.',
      ['Photo','A other views','A conflicts','A share','B other views','B conflicts','B share'],rows[0].views.map(k=>{
        const x=a.observations[k][s.l],y=b.observations[k][s.r]
        return [k,...[x,y].flatMap(d=>[d.peers.length,d.rejected.toLocaleString('en'),pct(d.fraction)])]
      }))
  }else if(rows.every(r=>r.selection)&&[s.l,s.r].includes('eligible')){
    const [a,b]=rows.map(r=>r.selection)
    $('reason').textContent='Each camera button adds or removes a colour source. Green has at least two clear sources, amber one and grey none. Blue marks pigment in any of the ten photos. Pink marks a conflict between pigment and a selected colour source. Both are excluded.'
    $('angleTable').hidden=false
    const lines=Object.keys(a.area).map(region=>{
      const j=a.area[region][s.keepA],k=b.area[region][s.keepB]
      return [region,pct(j[0]),pct(k[0]),pct(j[2]),pct(k[2]),pct(j[3]),pct(k[3]),pct(j[5]),pct(k[5])]
    })
    table('angleNumbers','Fractions of area on the fixed '+a.count+'-view closed fit. Clear samples must lie 1% of image body height inside the usable colour. Stable samples also survive the initial camera estimate. Regions use approximate body coordinates.',
      ['Region','A visible','B visible','A clear','B clear','A repeated','B repeated','A stable','B stable'],lines)
    $('edgeTable').hidden=false
    table('edgeNumbers','Best clear area at each count, retaining the front. Each row describes one subset. Geometry and pigment vetoes stay fixed. These colour sources still need a consistency check.',
      ['Count','Sources','Clear','Repeated','Stable'],Object.entries(b.best).map(([k,entry])=>{
        const e=entry.colour
        return [k,e.views.join(' · '),...[2,3,5].map(i=>pct(e.scores[i]))]
      }))
  }else if(f.result?.diagnostic&&[s.l,s.r].some(c=>/^(requested|joints)Error$/.test(c))){
    $('reason').textContent='Same mesh at two camera settings. Teal overlaps. Blue is missing geometry, orange is extra. The joint estimate uses landmarks from the held photograph. Pose changes can look like camera errors.'
    $('angleTable').hidden=false
    table('angleNumbers','These views were excluded from the shape fit. The joint estimate changes orientation, scale and centring without fitting the outline.',
      ['View','Requested','From joints','Requested overlap','Joint overlap','Change'],rows[i].views.flatMap(k=>{
        const row=rows[i].frames[k],d=row.result.diagnostic
        if(!d)return []
        return [[k,row.camera.target.join(' / '),[row.camera.yaw,row.camera.pitch].join(' / '),pct(d.requested),pct(d.joints),((d.joints-d.requested)*100).toFixed(2)+' pp']]
      }))
  }else if(f.sources&&[s.l,s.r].some(c=>/^skin(Four|Six|Level|Ten|Stable)$/.test(c))){
    const stats=rows[i].sourceArea
    const menu={four:'4 cardinal',six:'6 with rear angles',level:'8 level targets',ten:'All 10',stable:'10 · both poses'}
    $('reason').textContent='Colour sources on the same rough mesh. Green has at least two clear views, amber one, grey none. Blue is covered. Pink means clear in one view and covered in another. Check alignment before using those pixels.'
    $('reason').textContent+=' The last row counts a held view only if it is clear at both the requested and estimated camera.'
    $('angleTable').hidden=false
    table('angleNumbers','Fractions of mesh area. The 1% margin around rejected pixels tests sensitivity to misregistration. Rear overlap is the share of the rear blue area with a possible clear source elsewhere. It cannot confirm matching skin.',
      ['Sources','No margin','With 1% margin','Two or more','Conflicts','Clear without conflicts','Rear overlap'],
      Object.entries(menu).map(([k,name])=>{
        const d=stats[k]
        return [name,...[d.optimistic,d.eligible,d.repeated,d.conflict,d.unmarked,d.rear].map(n=>n==null?'—':pct(n))]
      }))
    $('edgeTable').hidden=false
    table('edgeNumbers','Area that would lose its last clear colour candidate if one camera were removed. All ten use the same fitted geometry. Elevations and front obliques were excluded from the geometry fit.',
      ['Camera','Used in fit','Only source for'],rows[i].views.map(k=>[k,rows[i].frames[k].result.used?'Yes':'No',pct(rows[i].uniqueArea[k])]))
  }else if(f.result){
    const d=f.result
    $('reason').textContent+=' The surface cameras use '+d.angle.map(a=>a+'°').join(' / ')+'. '+(d.used?'Used for fitting.':'Withheld from fitting.')+
      ' Blue and its margin count as inferred in the gradual fit. Amber means no agreeing camera, blue one and green at least two.'
    $('angleTable').hidden=false
    const labels={raw:'Raw fields',guard:'Hard exclusion',broad:'Gradual',volume:'Depth seed'}
    const list=Object.keys(d.metrics)
    if(d.profile){
      const read=k=>d.profile[k]?(100*d.profile[k].projection).toFixed(2)+'%':'—'
      $('reason').textContent+=' Chest projection relative to the upper abdomen in this view, as a fraction of figure height. Source '+read('reference')+' · '+list.map(k=>labels[k]+' '+read(k)).join(' · ')+'.'
    }
    table('angleNumbers','Overlap of the projected GLB and reference silhouettes. Joint estimates are independent of the silhouette search. A high front score can hide excess side volume.',
      ['View','Use','Fit camera','Joints',...list.map(k=>labels[k])],rows[i].views.map(k=>{
        const row=rows[i].frames[k],m=row.result
        return [k,m.used?'Fit':'Withheld',m.angle.join(' / '),row.camera?[row.camera.yaw,row.camera.pitch].join(' / '):'—',
          ...list.map(t=>pct(m.metrics[t].overlap))]
      }))
  }
}
function headComparison(){
  const index=rows.findIndex(r=>r.faceSheet)
  const r=rows[index],key=s[names[index]]
  const {original,signed}=r.faceSheet
  const other=rows[1-index],f=other.frames.Front
  const capture=other.scanFront?.signed===signed&&f?.study?.faceSheet===r.inputs.files.colour&&
    f.guides?.['head.png']+'.png'===r.frames.Front.images.colour?other:null
  if(!capture&&![original,signed,key].includes(s[names[1-index]]))throw Error('Choose the portrait or approved sheet for this proposal')
  return {r,index,original,signed,key,capture}
}
function showFaceSheet(){
  const {r,index,original,signed,key,capture}=headComparison(),tabs=$('tabs'),prompts=$('prompts')
  const [portrait,body,proposal]=r.stats.pixels
  tabs.replaceChildren()
  $('links').replaceChildren()
  $('budget').textContent='Proposal · 4K · four views'
  for(const [text,a,v] of [['Portrait',original,'Front'],['Approved sheet',signed,'Front'],
      ['Three-quarter',key,'L 45'],['Profile',key,'Left'],['Rear',key,'Rear']]){
    const link=document.createElement('a')
    link.href=url({person:r.name,a,b:key,u:'Front',v,region:a===key?'Fit':'Face',free:a===key?1:null})
    link.textContent=text
    if(s.a===a&&s.b===key&&s.u==='Front'&&s.v===v)link.setAttribute('aria-current','page')
    tabs.append(link)
  }
  const sheet=document.createElement('a')
  sheet.href='data/'+r.faceSheet.sheet
  sheet.target='_blank'
  sheet.rel='noopener'
  sheet.textContent='Full sheet ↗'
  tabs.append(sheet)
  if(capture){
    const f=capture.frames.Front,link=document.createElement('a')
    link.href=url({person:r.name,a:signed,b:s[names[1-index]],region:'Face'})
    link.textContent='Body comparison'
    tabs.append(link)
    const article=document.createElement('article'),prompt=document.createElement('p')
    prompt.textContent=f.study.prompt
    copyPrompt(article,f.study.prompt)
    article.append('H3 Image · seed '+f.study.seed,prompt)
    prompts.replaceChildren(guideStrip(f),article)
    promptButton(tabs,'Prompt & inputs')
    $('budget').textContent='Head input and full-length result'
    $('topic').textContent=capture.scanFront.comparison.verdict
    $('reason').textContent='Front eye spacing · '+Math.round(proposal)+' px in the head input · '+capture.stats.ruler[2]+' px in the result. '+capture.finding
    return
  }
  const desc=document.createElement('article'),brief=document.createElement('p'),meta=document.createElement('strong')
  brief.textContent=r.faceSheet.prompt
  meta.textContent=r.inputs.model+' · seed '+r.inputs.seed+' · '+r.size.join(' × ')
  copyPrompt(desc,r.faceSheet.prompt)
  desc.append(meta,brief)
  prompts.replaceChildren(guideStrip({study:{guides:['concept.png']},guides:{'concept.png':r.inputs.parent}}),desc)
  promptButton(tabs,'Prompt & input')
  const front=s.u==='Front'&&s.v==='Front'
  $('topic').textContent=front?'Facial likeness · compare at matched eye spacing':'Check the turn · proposed head sheet'
  $('reason').textContent=front?
    'Pixels between pupils · portrait '+Math.round(portrait)+' · approved body '+Math.round(body)+' · new head '+Math.round(proposal)+'. Compare the eyelids, smile and colour across the nose. The new sheet draws its own freckles.':
    'Check the nose, jaw, ear and hairline as the shoulders turn. Only the front has a direct portrait comparison. Side and rear details are proposals.'
}
function angleEvidence(){
  if(rows.some(r=>r.faceSheet))return showFaceSheet()
  if(rows.some(r=>r.h3Study))return showH3()
  const {combinations,tolerance}=rows[0]
  if(!(combinations||tolerance)||s.a!==s.b)return
  const bands={body:'Below head',centreFront:'Neckline',upperBack:'Upper back',sidesAtHip:'Hip sides',outerWristBand:'Wrist band',ankleAndFoot:'Ankle and foot'}
  const lines=Object.entries(bands).map(([key,title])=>{
    const [a,b]=tolerance?[s.l,s.r].map(ch=>tolerance.regions[ch][key]):[s.chooseA,s.chooseB].map(mask=>sumRays(combinations[key],mask))
    const delta=100*(b.supported-a.supported)
    return [title,pct(a.supported),pct(b.supported),(delta>.05?'+':'')+(Math.abs(delta)<.05?0:delta).toFixed(1)+' pp',
      pct(a.repeated),pct(b.repeated),pct(a.conflict),pct(b.conflict)]
  })
  $('angleTable').hidden=false
  $('angleNumbers').replaceChildren()
  table('angleNumbers','Fraction of regional surface area on the same rough mesh. Repeated means at least two eligible samples. A conflict with blue vetoes the colour even if a different camera can see skin. Change is B minus A in percentage points.',
    ['Region','A eligible','B eligible','Change','A repeated','B repeated','A conflict','B conflict'],lines)
}
async function update(){
  const rev=++revision
  $('copy').disabled=true
  const images=await Promise.all(rows.map(async(row,i)=>{
    const p=panels[i],f=frame(i)
    if(f&&row.h3Study&&!Object.hasOwn(f.images,s[channels[i]]))s[channels[i]]='colour'
    if(!f||!Object.hasOwn(f.images,s[channels[i]]))throw Error('Unavailable view or channel')
    const display=k=>row.frames[k].reflected?row.frames[k].original+' reflected':k
    options(p.get('.view'),row.views.map(k=>[k,display(k)]),s[angles[i]],v=>useView(i,v))
    const channelLabels={micro:'Finest residual',broad:'Broad structures',middle:'Middle band',fine:'Fine band',confidence:'Export support',skin:'Skin proxy',transfer:'Colour eligibility',canonical:'Decoded normals',four:'4 cardinal views',six:'6 with rear angles',eight:'All 8 views',nominal:'Centred on outline',shift:'Centred on skull',search:'Full mask search'}
    channelLabels.bend='Normal change'
    channelLabels.arcSamples='Upper edge samples'
    channelLabels.outlineFit='Fitted outline'
    if(row.conflicts)for(const [ch,cameras] of Object.entries(row.conflicts.sets))
      channelLabels[ch]=cameras.length+' outlines · conflicts'
    if(f.result){
      for(const [k,text] of Object.entries({raw:'Raw fit',guard:'Hard exclusion',broad:'Gradual',volume:'Depth seed'})){
        channelLabels[k+'Normal']=text+' · normals'
        channelLabels[k+'Depth']=text+' · depth'
      }
      channelLabels.surfaceSupport='Surface support'
      Object.assign(channelLabels,{requestedError:'Outline · requested',jointsError:'Outline · joints'})
      Object.assign(channelLabels,{skinFour:'Colour sources · 4',skinSix:'Colour sources · 6',skinLevel:'Colour sources · 8',skinTen:'Colour sources · 10',skinStable:'Colour sources · both poses'})
    }
    if(row.h3Study)Object.assign(channelLabels,{guide:'3D camera guide',nearNormal:'Torso normals',nearDepth:'Torso depth',nearBend:'Torso change',normal:'Normals',depth:'Relative depth',control:'Normal change · spot',controlZ:'Depth change · spot',spot:'Test input',excluded:'Fit exclusions',deviation:'Guide mismatch',candidate:'Interior colour'})
    if(row.scanPose)Object.assign(channelLabels,{colour:'Arm overlap',guide:'Grey guide',baseTen:'Original 10',tiltTen:'Tilted 10',tiltTwelve:'Tilted 12'})
    if(row.scanFront)Object.assign(channelLabels,{guide:'Pose input',deviation:'Stock body difference'})
    if(row.geometryStudy)Object.assign(channelLabels,{slope:'Depth slopes',normal:'Normals',depth:'Relative depth',patch:'Patch boundaries'})
    if(row.geometryStudy?.delivery)Object.assign(channelLabels,fields)
    if(row.geometryStudy?.registration)Object.assign(channelLabels,{matchedGap:'Matched grid',directGap:'Direct fit',pathGap:'Resize effect'})
    if(row.drive){
      channelLabels.guide='Pose guide'
      for(const [key,label] of Object.entries({head:'Head',hand:'Hand',other:'Other hand',footA:'Foot A',footB:'Foot B'})){
        channelLabels[key+'Normal']=label+' · normals'
        channelLabels[key+'Depth']=label+' · depth'
      }
    }
    if(f.coverChecks)Object.assign(channelLabels,{slope:'Depth slopes',nearSlope:'Torso depth slopes',bend:'Normal change',nearBend:'Torso normal change'})
    if(f.rearRead)channelLabels.textureMargin='Texture margin'
    if(f.probe)Object.assign(channelLabels,{before:'First input',colour:'Second input',control:'Normal change',controlZ:'Depth change'})
    if(f.window)Object.assign(channelLabels,{normal:'Full frame · normals',depth:'Full frame · depth',nearNormal:'Crop · normals',nearDepth:'Crop · depth',fullContext:'Full with backdrop',cropContext:'Crop with backdrop'})
    if(row.form)Object.assign(channelLabels,{colour:'Plain surface',normal:'Mesh normals',depth:'Mesh depth',labels:'Small colour layer',bands:'Wide colour layer',design:'Signed sheet',difference:'Outline error',blocking:'H3 position guide'})
    if(f.mesh)Object.assign(channelLabels,{meshDepth:'Mannequin depth',meshNormal:'Mannequin normals',meshLabels:'Mannequin colour layer'})
    if(f.sample)for(const [prefix,label] of [['oblique',f.sample.views[1]],['half','Half size'],['offset','1 px shift'],['return','Round trip']])
      for(const band of ['Colour','Broad','Middle','Fine'])channelLabels[prefix+band]=label+' · '+band.toLowerCase()
    channelLabels.visibility='Source coverage'
    if(row.selection){
      channelLabels.eligible='Selected colour sources'
      p.get('.angles').hidden=s[channels[i]]!=='eligible'
    }
    if(row.cut)Object.assign(channelLabels,{edit:'Edited sheet alone',union:'Either sheet · upper bound',repeat:'Add repeated samples',guard:'Add repeats · ±0.5%'})
    if(row.tolerance)Object.assign(channelLabels,{base:'No extra shift',quarter:'±0.25% height',half:'±0.5% height',one:'±1% height',two:'±2% height'})
    options(p.get('.channel'),Object.keys(f.images).map(k=>[k,channelLabels[k]||title(k)]),s[channels[i]],v=>{
      s[channels[i]]=v
      update().catch(fail)
    })
    const film=p.get('.film')
    film.replaceChildren()
    film.style.setProperty('--count',row.views.length)
    film.classList.toggle('poses',!!row.scanPose)
    for(const k of row.views){
      const b=button(film,display(k),()=>useView(i,k),k===s[angles[i]])
      const image=new Image()
      image.src='data/'+row.frames[k].thumb
      if(row.frames[k].reflected)image.style.transform='scaleX(-1)'
      image.alt=''
      b.prepend(image)
    }
    if(row.scanPose){
      const active=film.querySelector('[aria-pressed=true]')
      film.scrollLeft=active.offsetLeft-film.firstChild.offsetLeft-(film.clientWidth-active.offsetWidth)/2
    }
    const image=new Image()
    image.src='data/'+f.images[s[channels[i]]]
    await image.decode().catch(()=>{throw Error('Missing pixels '+image.src)})
    if(row.combinations||(row.selection&&s[channels[i]]==='eligible'))return bitGrid(image)
    if(row.selection)return {image,windows:null,buffer:null,packed:null}
    if(coverageMap(row))return {image:coverageCanvas(image),windows:null,buffer:null}
    return {image,windows:await measureWindows(f,s[angles[i]])}
  }))
  if(rev!==revision)return
  images.forEach((im,i)=>{
    Object.assign(panels[i],im)
    if(im.packed)paint(panels[i],i)
  })
  angleEvidence()
  draw()
  $('copy').disabled=false
}
const supportNote='Grey green marks usable directions. Amber includes uncertain edges, depth jumps and blue coverage. Pink points away from the camera. Blue lacks a registered field. The latter two have no exported direction or depth. The confidence fraction is among retained samples. Rejections are among registered samples.'
const supportLinks=[['Body','body','bodytrust'],['Head','head','headtrust'],['Hand and foot','detail','parttrust']]
const turns={contour:'Selected turn',guide:'Against guide',head:'Head turn',fine:'One guide',multi:'Eight guides'}
const turnStudies=Object.fromEntries(Object.entries(turns).flatMap(([k,label])=>['match','peer'].map(side=>{
  const peer=side==='peer',key=k+(peer?'peer':'match')
  const text=k==='guide'?'B shows the head at the same requested angle.':'B reflects the opposite angle. Scale follows the visible pupil spacing. Lighting, asymmetry and yaw can change the score.'
  return [key,['2.3   /   '+label+(peer?' · control':''),'turn-'+k+'-sample','turn-'+k+'-'+side,'L 45','Face',
    peer?'Closest other person · control only':'Does the face persist?',
    (peer?'This other character is a negative control. ':'')+text+' Marks refer to the unreflected original pixels.']]
})))
const studies={
  ...turnStudies,
  dots:['2.1   /   Painted markers','mannequin','mannequin','Front','Neckline','Do the painted triangles stay together?',
    'Try the sternum and hip at 1∶1, then switch the right side to Left. The hip dots narrow in profile. The large dots are intentional landmarks. Smaller flecks and shading still vary.','colour','colour','L 45'],
  minimal:['2.1   /   Unspecified mask shape','round','minimal','Front','Fit','What does Nano choose on its own?',
    'B asks only for opaque blue over intimate areas and consistency across views. It adds a band around the entire upper back and broad briefs. A is the preferred colour study. Both start from text alone.'],
  pigment:['2.1   /   Shaded pigment','photo','pigment','Front','Torso','What shape cues survive in colour?',
    'The same four shapes are requested twice. A asks for a flat overlay. B asks for matte pigment with continuous shading. Compare the upper arc, side view and hips. Neither sheet has a depth or normal prediction.'],
  pigmentedit:['2.1   /   Edit or single draw','sides','pigment','Front','Fit','Does a single draw keep both coverage and shading?',
    'A edits a generated turn. B uses only text. Check the outer hips in the obliques and compare cheek texture at 1∶1. The figures differ in pose and build.'],
  pigmentface:['2.1   /   Compare skin detail','round','pigment','Front','Face','Is the skin as detailed as the original?',
    'These are independent text-only turns. Inspect both cheeks, the lips and eyes at native resolution. Extra contrast can also come from grain.'],
  photo:['2.1   /   Photographic turn','sides','photo','Front','Fit','Does a single text prompt reproduce the edit?',
    'A is the earlier hip edit. B uses no image at all. The new prompt specifies four opaque shapes and the width of the front panel. Check both obliques for a connecting band.'],
  photoface:['2.1   /   Unedited faces','round','photo','Front','Face','How much detail survives without editing?',
    'Both turns come directly from words. Try Cheek and 1∶1. The faces are independent draws, so compare texture quality and avoid assuming the same freckles should match.'],
  sides:['2.1   /   Edit the outer hips','round','sides','Front','Fit','What changes beyond the hip bands?',
    'A starts with words only. B receives A and an instruction to change only the colour on the outer hips. Inspect the hips in the obliques, then compare the face and hands at native resolution. New skin is a prediction.'],
  gap:['2.1   /   Outer hip gap','round','gap','Front','Fit','Does a visible gap survive the turn?',
    'A is the preferred colour study. B changes only its lower mask instructions. Check the sides in the obliques as the forearms hide part of the hips in profile. The draws are independent.'],
  round:['2.1   /   Round masks','regions','round','Front','Fit','Do the upward points disappear?',
    'A specifies clear outer hips. B also specifies circular upper patches and a lower, narrower cut. Compare the upper arc head-on and the lower panel from behind. Both still have connected sides.'],
  regions:['2.1   /   Local blue regions','words','regions','Front','Fit','Can words alone keep the blue local?',
    'Only the coverage instructions change. B describes the visible strip of skin down each hip without garment terms. Both draws separate the upper patches and join the lower ones. Check the obliques where the arms leave the hip visible.'],
  fresh:['2.1   /   From scratch','hip','words','Front','Fit','What works without a body guide?',
    'A edits a previous sheet. B starts from words alone. Separate upper regions work, but the sides of the briefs return. Compare the profiles and the two front diagonals. These are different draws of the design.'],
  shell:['2.1   /   Material continuity','words','mannequin','Front','Fit','Can one finish cover a smooth shell?',
    'Both start from words alone. B is an illustrated resin display figure. Check the three dots requested on the sternum and left hip across views. Painted grain cannot establish human skin detail.'],
  hipdepth:['2.1   /   Hip edit and depth','hipmaps','hipmaps','Front','Fit','Does the lower material boundary survive in depth?',
    'Compare the separate front and rear panels with the 4K technical prediction. The colours are downsampled to match the field grid.','colour','depth'],
  hipnormal:['2.1   /   Hip edit and normals','hipmaps','hipmaps','Front','Fit','What happens to the panel corners?',
    'Compare the colour boundary with the normal field across the waist and upper legs. Inspect the obliques as well.','colour','normal'],
  hipedge:['2.1   /   Hip panel boundaries','hip-edge','hip-edge','Front','Hips','Do the blue panels leave a ridge?',
    'B shows changes in direction. Follow an edge in the table for the strongest local example. A material transition can also coincide with a real turn.','colour','bend'],
  hipfit:['2.1   /   Hip edit refit','survey-inlay','survey-hip','Rear','Hips','How stable is the gain?',
    'Each colour now has its own fields, cameras and rough fit. Compare the same rear opening on both.','eight','eight'],
  hipcolour:['2.1   /   Outer hip edit','inlay','hip','Front','Fit','Does a digital material need side straps?',
    'A is the direct parent. B requests clear lateral hip crests with full opaque front and rear coverage. Inspect both profiles, the far side in each oblique, and the rear.'],
  hiparea:['2.1   /   Outer hip coverage','cut-inlay','cut-hip','Rear','Hips','Do the hip sides stay clear across views?',
    'Project both onto the original rough fit. Check the same opening from the front and back. Pink means that another view sees blue at that point.','edit','edit'],
  hipgain:['2.1   /   Add hip samples','survey-approved','cut-hip','Rear','Hips','How much colour does the hip edit add?',
    'A gives the original colour support. B adds a candidate only if the original saw blue alone and the edit has two clear angles. Check the error margin and the upper bound.','eight','repeat'],
  paintdepth:['2.1   /   Paint and depth','inlaymaps','inlaymaps','Front','Fit','Does the blue boundary appear in depth?',
    'Compare the V, waist and hips at 1∶1. The technical pass should interpolate a smooth mannequin surface. A smooth prediction cannot confirm what is underneath.','colour','depth'],
  paintnormal:['2.1   /   Paint and normals','inlaymaps','inlaymaps','Front','Fit','Does the blue boundary appear in normals?',
    'The blue material has zero requested thickness. Look for an abrupt direction change that follows the paint. Check the same place in depth and in the neighbouring views.','colour','canonical'],
  paintedge:['2.1   /   Inspect paint boundaries','inlay-edge','inlay-edge','Front','Torso','What happens at the paint boundary?',
    'B shows changes in normal direction. The table compares each crossing with two nearby controls. A real turn of the surface can also run along the paint.','colour','bend'],
  paintfit:['2.1   /   Refit the edited sheet','survey-approved','survey-inlay','Front','Fit','Does the gain persist after a refit?',
    'A uses the approved V-mask fields. B uses the new fields and a separate camera fit. Use Same fit to isolate the choice of colour.','eight','eight'],
  painted:['2.1   /   Painted regions','contour','inlay','Front','Fit','What changes without physical clothing?',
    'A is the original V mask. B is a colour-only revision of that same sheet. Check the sides, hip crests and back, then compare the face at 1∶1. The original measurements belong to A.'],
  outfits:['2.1   /   Halter or painted regions','halter','inlay','Front','Fit','Which edit leaves the best evidence?',
    'Both edits start from the same 8K sheet. Compare the V, shoulder straps, upper back and hip openings. Neither is registered to the original at pixel precision.'],
  editarea:['2.1   /   Both edits on one fit','cut-halter','cut-inlay','Front','Fit','How much skin is visible on the same rough fit?',
    'Both edits use the original geometry and cameras. Try the V neckline, then the rear hip opening. The projection assumes alignment and gives an estimate only.','edit','edit'],
  ...Object.fromEntries(['editgain','haltergain'].map((k,i)=>[k,['2.1   /   Add '+(i?'halter':'painted')+' samples','survey-approved',i?'cut-halter':'cut-inlay','Front','Fit','Could this edit supply missing colour?',
    'B keeps A unchanged and adds only areas covered in A with at least two uncontradicted angles from the edit. The ±0.5% option requires those angles to survive an extra shift. Either sheet gives the optimistic limit. None of these alternatives certifies matching skin texture.','eight','repeat']])),

  men:['2.1   /   Men’s swimwear','v1-contour','v2-contour','Front','Fit','What did the upper mask hide?',
    'A repeats the original frozen request. B keeps the guides, cameras and pose and asks for standard men’s swim briefs. Inspect the chest, hips, profiles and hands. These are separate generations.'],
  mensurface:['2.1   /   Men’s surface coverage','v1-survey-approved','v2-survey-approved','Front','Fit','Does more visible skin give more useful colour?',
    'Each colour is projected onto its own six-view rough fit. Check the centre front and hips, then compare the amount seen more than once. Pose, camera and the fitted surface can all affect the result.','eight','eight'],
  tolerance:['2.4   /   Colour registration','colour-tolerance','colour-tolerance','Front','Fit','What survives a camera error?',
    'Keep all eight cameras and the rough fit fixed. Each contributing colour must remain eligible for every shift in a square of the selected radius. Any visible view that can reach blue vetoes the sample. This tests sensitivity, without estimating the actual error.','base','one'],
  angles:['2.2   /   Choose colour views','colour-subsets','colour-subsets','Front','Fit','What does one camera add?',
    'Toggle source angles above each figure. The filmstrip below rotates the inspection view. Six rear starts with the rough fit cameras. Six colour uses front, rear and all four diagonals. The mesh, registration and generation cost stay fixed.','visibility','visibility'],
  edges:['2.1   /   Colour edges','mask-edges','mask-edges','Front','Torso','Did the field retain the edge?',
    'B shows how much the surface normal turns across a short vertical span. Change to depth to check a suspected ridge. The table links to the strongest strip at each boundary. An anatomical fold and a colour edge can coincide.','colour','bend'],
  cheekturn:['2.4   /   Cheek across angles','skin-facing','skin-turned','L 45','Fit','What repeats on the same head?',
    'A is the front. B is the near cheek from the selected oblique. Anatomical landmarks predict a local affine map. Only broad structure steers the final translation. Select a band on both sides or mark a point to trace it to both sources.'],
  cheektest:['2.4   /   Same cheek resampled','skin-facing','skin-repeat','L 45','Fit','What does resampling alone cost?',
    'A is a sample of the original front view. B projects the very same patch through the estimated oblique grid and back. The transform is known exactly. This control excludes pose errors and generated changes.','micro','micro'],
  selected:['2.6   /   Approved surface','survey-approved','survey-approved','Front','Fit','Where can we sample the approved set?',
    'Same six-view rough mesh and fields as the approval. A shows four cardinal colours. B adds the four obliques. Turn the model or trace a conflicting triangle at native resolution.','four','eight'],
  dependency:['2.5   /   Coverage and normals','survey-contour','survey-approved','Front','Fit','Does the normal source affect measured coverage?',
    'The same eight colour sources projected onto six-view fits from depth-derived slopes and approved fields. Orla uses computed slopes for both. Fixed colour evidence can give different area estimates after a change of geometry.','eight','eight'],
  bodyskin:['2.4   /   Skin on the rough fit','body-source','body-warp','Upper back','Fit','What repeats on the body?',
    'A shows a native 64 × 64 sample. B projects the same rays through the relaxed six-view mesh into an oblique. Only fully eligible windows with a margin qualify. A shift or illumination change can spoil a match. Compare the reduction control.'],
  bodycontrol:['2.4   /   Body sampling control','body-source','body-half','Upper back','Fit','What does halving the colour grid remove?',
    'Compare native pixels with the registered 4K colour enlarged onto those exact samples. Change both channels to Fine to see the loss on this grid.','fine','fine'],
  bodytrust:['2.6   /   Body field support','confidence-body','confidence-body','Front','Fit','Where can we use the maps?',supportNote,'colour','confidence'],
  headtrust:['2.6   /   Head field support','confidence-head','confidence-head','Low','Fit','Which directions face away?',supportNote,'normal','confidence'],
  parttrust:['2.6   /   Hand and foot support','confidence-detail','confidence-detail','Thumb edge','Fit','Check gaps and cut edges',supportNote,'normal','confidence'],
  offset:['2.2   /   Camera centre','projection','projection','L 45','Fit','What changes if the camera shifts horizontally?',
    'Identical six-view mesh in two unused angles. A centres on the full outline. B estimates a horizontal shift from a strip across the skull on a four-view proxy. Score the body below the head. Blue is missing, orange is extra. Full mask search also sees the body it scores.','nominal','shift'],
  transfercut:['2.5   /   Coverage across builds','multi','contour','Left','Torso','Does the opaque area change the body underneath?',
    'Both generations use the same eight head guides. Compare where the contour turns into the ribs on the left and right, then check the front, shoulder blades and sides of the hip. The abdomen and stance can also change.'],
  transfersurface:['2.5   /   Surface across builds','survey-multi','survey-contour','Front','Fit','Does the coverage gain survive reprojection?',
    'The baseline and the V mask use the same eight face guides and the same depth-derived normal method on different body generations. Inspect the hips and back. Pink can mark a missed occlusion as well as a changed cut.','eight','eight'],
  footprint:['2.4   /   Surface coverage','survey-contour','survey-contour','Front','Fit','How many views can supply a colour sample?',
    'Both maps use the same rough six-view fit. A tests the four cardinal images. B adds the four obliques. Turn the model or select a region. A pink triangle sees blue material in one view and eligible colour in another.','four','eight'],
  cutsurface:['2.1   /   Cut and surface area','survey-recut','survey-contour','Front','Fit','Which cut supplies more usable colour?',
    'A shows the edited swimwear. B shows the V-shaped masks. Each has its own six-view fit. Inspect the neckline, then the back and hips. Select a conflict below to open both original pixels at native resolution.','eight','eight'],
  broadsurface:['2.1   /   Leg openings','survey-zones','survey-contour','Rear','Hips','What does raising the leg opening buy?',
    'Eight camera projections on each rough fit. Compare broad masks and V masks. Blue only, conflicting projections and missing surfaces are all unsuitable for automatic sampling.','eight','eight'],
  visibility:['2.4   /   Visible colour','contour','survey-contour','Front','Fit','Native colour and potential coverage',
    'The map on B estimates whether 0, 1 or several views see colour at each triangle. Shadows, wrong correspondences and errors in the rough shape can still mislead this test.','colour','eight'],
  palm:['2.4   /   Right palm','contour','contour-detail','Front','Hand','Is the palm facing the same way?',
    'Compare the thumb, finger spread and wrist width. The body determines scale. The detail sheet has its own wrist rotation and illumination. A new spot on that sheet is unconfirmed.','colour','colour','Palm'],
  sole:['2.4   /   Outside of foot','contour','contour-detail','Right','Feet','How close are the two foot profiles?',
    'Match the floor and compare the heel, arch and toes. The right edge is the toe end in both views. Select Sole on the close sheet to inspect the underside.','colour','colour','Outside'],
  planes:['2.5   /   Filtered slopes','zoneslope','zoneplane','Front','Torso','What is noise in the depth measurement?',
    'Same range values on both sides. A takes two short line fits. B uses a local plane with Gaussian weights at a 6 mm nominal scale. Smoothing reduces banding while losing narrow bends and occlusions.','normal','normal'],
  controlslopes:['2.5   /   Separate or derived','zonemaps','zoneplane','Front','Torso','Can a computed slope replace a separate normal?',
    'A is predicted from the source colour. B comes from the predicted depth in the same frame. The fields share a source. Compare the lip of the upper mask and the ridges on the torso.','normal','normal'],
  smoothv:['2.5   /   V mask fields','contourplane','contourplane','Front','Torso','What do the available V mask fields contain?',
    'A is the registered depth. B is a smoothed slope of A, calculated locally after the provider blocked the normal request. It cannot provide independent evidence. Inspect the shoulders, fingers and occluded areas.','depth','normal'],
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
  const options={person:s.person,study:k,edition:s.edition}
  if(['bodyskin','bodycontrol'].includes(k)&&catalog[s.person]['body-source'].views.includes(s.u))options.u=options.v=s.u
  if(Object.hasOwn(turnStudies,k)&&catalog[s.person][turnStudies[k][1]].views.includes(s.u))options.u=options.v=s.u
  navigate(options)
}
// Carry a measurement across the cast. Never move a source pixel or a note to
// a different person. Explicitly pin both inputs to avoid angle defaults.
async function changePerson(person){
  if(person===s.person)return
  const index=catalog[person]
  if(s.a===s.b&&rows[0].role==='signed-design'&&index['signed-design']){
    const key=index['signed-design'].key
    return navigate({person,a:key,b:key,region:s.region,native:s.native,free:s.free})
  }
  const edition=archive[person]['v2-contour']?s.edition:null
  const context={person,region:s.region,free:s.free,areas:s.areas,edition}
  const roles=studies[s.study]?.slice(1,3)
  if(roles?.every(role=>index[role])){
    const target={...context,study:s.study,chooseA:s.chooseA,chooseB:s.chooseB,
      opening:s.opening,drop:s.drop,dropB:s.dropB}
    for(const [i,role] of roles.entries()){
      const {key,views}=index[role]
      const angle=views.includes(s[angles[i]])?s[angles[i]]:views[0]
      const next=await json('data/'+key+'.json')
      const images=next.frames[angle].images
      const prefer=s[channels[i]]
      target[names[i]]=key
      target[angles[i]]=angle
      target[channels[i]]=images[prefer]?prefer:images.normal?'normal':Object.keys(images)[0]
    }
    return navigate(target)
  }
  const active=index.contour?.review
  if(report&&active&&s.tab){
    const set=groups.first.split('.').includes(s.set)?pairedDecision(active)||active:active
    const decision=await json('data/'+set+'.json')
    const data=await json('data/'+decision.report+'.json')
    const query=preset(s.tab,data)
    return navigate({...query,...context,set,u:s.u,v:s.v,evidence:s.evidence})
  }
  navigate({person,edition})
}
const sections={turn:'Turn',transfer:'Coverage mask',face:'Face',skin:'Cheek',guide:'Head maps',hands:'Palm',feet:'Foot',depth:'Depth',slopes:'Normals',part:'Part maps'}
function preset(k,data=report){
  if(!Object.hasOwn(sections,k))throw Error('Missing set section')
  const [head,body,field,detail]=data.roles
  const channel=group=>Object.values(data.metrics.maps[group].axes).includes('invert')?'canonical':'normal'
  const [a,b,u,v,region,l='colour',r='colour']={
    turn:[body,body,'Front','Rear','Fit'],
    transfer:[body,body,'Front','Front','Fit','colour','transfer'],
    face:[body,head,'Front','Front','Face'],
    skin:[body,head,'Front','Front','Cheek'],
    guide:[head,head,'Low','Low','Fit','colour','normal'],
    hands:[body,detail,'Front','Palm','Hand'],
    feet:[body,detail,'Right','Outside','Feet'],
    depth:[field,field,'Left','Left','Torso','colour','depth'],
    slopes:[field,field,'Front','Front','Torso','colour',channel('body')],
    part:[detail,detail,'Palm','Palm','Fit','depth',channel('detail')]
  }[k]
  return {a:data.keys[a],b:data.keys[b],u,v,region,l,r,tab:k,...(k==='turn'?{free:'1'}:{})}
}
function showTab(){
  const wanted=preset(s.tab)
  if(s.a!==wanted.a||s.b!==wanted.b)throw Error('Wrong images for this review')
  const m=report.metrics,p=m.parts
  const map=report.bodyNormal==='colour prediction'?'A separate prediction from the full body colour.':'Computed from depth. Banding can look like muscle or folds. No additional surface evidence.'
  const [topic,reason]={
    turn:['Why this set?',wrapper.review?.decision||(groups.first.split('.').includes(s.set)?'First attempt, saved before the visual decision. Compare the original coverage, body proportions and pose. Use Review decision to see the exclusions.':'Candidate under review. Compare front and rear colour coverage, pose and marks. The two angles start unlocked. Use the other tabs for measurements and registration.')],
    transfer:['Where can the body supply colour?','White shows candidate pixels at native resolution. Black excludes the head, opaque blue, silhouette and a safety margin. Shadows and non-skin details still need review. The head sheet supplies the ears and face.'],
    face:['Front and oblique correspondence','Matching face structure on the front and two obliques scores '+Object.values(m.faces).map(n=>n==null?'unknown':n.toFixed(2)).join(' / ')+'. Inspect the nose, cheeks and jaw. This similarity check does not establish identity on its own.'],
    skin:['Which marks survived?','The mouth spans '+Math.round(m.mouth)+' pixels on the body. Aligned cheek correlations are '+m.cheeks.correlation.broad.toFixed(2)+' for broad structures and '+m.cheeks.correlation.fine.toFixed(3)+' for fine detail. Prefer the head sheet here. The pore pattern is unverified.'],
    guide:['Where does the head observation end?','This cropped neck ends across a surface. An edge at the base cannot verify normal orientation. Check the scalp and ear outline, then switch to depth to see the earlier palette. Recorded decoding · X '+m.maps.head.axes.x+', Y '+m.maps.head.axes.y+'.'],
    hands:['Inspect the right palm','Projected hand length '+p.projectedHandMm+' mm at design height. Wrist-aligned outline overlap '+pct(p.palm.iou)+'. '+(p.wristUncertain?'The wrist estimate reached a search limit. ':'')+'Check thumb side, spread, wrist twist and third finger. New creases are hypotheses.'],
    feet:['Inspect the outside and sole','Projected foot length '+p.projectedFootMm+' mm. Outline overlap after length alignment '+pct(p.footIoU)+'. Select Sole on the right. The underside is a separate prediction.'],
    depth:['How much of the outline matches?','Minimum body mask overlap '+pct(m.maps.body.minIoU)+'. This is a relative near-bright field. Ignore the apparent metric range. Inspect the chest contour, wrist occlusion and ankle.'],
    slopes:['Where did the slopes come from?',map+' Check the colour edges and contact folds. Concealed shape remains uncertain.'],
    part:['Read the palm scale with care','5th–95th percentile depth range '+p.nominalPalmRangeMm+' mm at the requested scale. The projected thumb-edge width is about '+p.thumbEdgeWidthMm+' mm. The cut, pose and scale differ.']
  }[s.tab]
  $('topic').textContent=topic
  $('reason').textContent=reason
}
function table(id,caption,columns,lines){
  const t=$(id)
  t.createCaption().textContent=caption
  const head=t.createTHead().insertRow()
  for(const col of columns){
    const c=document.createElement('th')
    c.scope='col'
    c.textContent=col
    head.append(c)
  }
  const body=t.createTBody()
  for(const cells of lines){
    const r=body.insertRow()
    for(const value of cells)r.insertCell().append(value)
  }
}
function edgeLegend(){
  const signals=rows.flatMap((row,i)=>{
    if(!row.edges||s[channels[i]]!=='bend')return []
    return [names[i].toUpperCase()+' · '+row.edges[s[angles[i]]].gap+' px · '+(row.inputs.normalSource?'derived from depth':'separate prediction')]
  })
  $('bend').hidden=!signals.length
  $('span').textContent=signals.join('   /   ')
  for(const tr of $('edgeNumbers').querySelectorAll('tbody tr'))tr.dataset.match=String(s.u===s.v&&tr.dataset.angle===s.u)
}
function rankEvidence(){
  if(!Object.hasOwn(turnStudies,s.study))return
  const [a,b]=rows.map(r=>r.ranking)
  if(!a||!b||a.check!==b.check||a.side!=='sample'||rows[0].inputs.query!==rows[1].inputs.query||JSON.stringify(rows[0].inputs.guides)!==JSON.stringify(rows[1].inputs.guides))throw Error('Different ranking inputs')
  const peer=b.side==='peer'
  const test=a.scores[s.u]
  const closest=test.closestAlternative
  $('sampling').hidden=false
  $('bandscore').textContent=s.u===s.v?[
    'Structure across '+(test.available+1)+' characters',
    title(s.person)+' '+test.own.toFixed(4),
    'Closest other · '+title(closest)+' '+test.scores[closest].toFixed(4),
    'Gap '+(test.gap>0?'+':'')+test.gap.toFixed(4)
  ].join('   /   '):'Different angles. Link the angles and choose a view for a score.'
  $('bandscore').classList.toggle('alert',s.u===s.v&&test.gap<=0)
  const link=$('origin')
  link.textContent=peer?'Show same person ↗':'Inspect '+title(closest)+' as control ↗'
  link.href=url({person:s.person,study:a.check+(peer?'match':'peer'),u:s.u,v:s.u,region:s.region})
  const opposite=frame(1)
  $('topic').textContent=peer?'Control only · '+title(s.person)+' against '+title(opposite.actor):turnStudies[s.study][5]
}
function showEdges(){
  if(!rows[0].edges||s.a!==s.b)return
  const row=rows[0],lines=[],angles=[]
  const header='Vertical pairs span 0.4% of stature. Compare each blue crossing to the same interval two spans above and below. Excess is the median paired difference. Distances use nominal depth. All measured endpoints are low confidence. Select an edge to mark its strongest 11-column strip.'
  for(const angle of row.views){
    for(const band of ['Neckline','Lower edge','Waistband','Leg opening']){
      const record=row.edges[angle].bands[band]
      if(!record.columns)continue
      let label=angle+' · '+band
      if(record.example){
        const link=document.createElement('a')
        link.textContent=label+' ↗'
        link.href=url({...edgeQuery(s.person,s.a,row,angle,band),study:row.role==='inlay-edge'?'paintedge':row.role==='hip-edge'?'hipedge':'edges',edition:s.edition})
        label=link
      }
      const {degrees:d,nominalMm:m}=record
      lines.push([label,record.columns,...[d.edge,d.adjacent,d.excess,d.p90].map(x=>x.toFixed(1)+'°'),m.edge.toFixed(1)+' mm',m.excess.toFixed(1)+' mm'])
      angles.push(angle)
    }
  }
  if(!lines.length)return
  $('edgeTable').hidden=false
  table('edgeNumbers',header,['Angle and edge','Columns','Median turn','Nearby','Excess','90th pct.','Depth change','Depth excess'],lines)
  for(const [i,tr] of [...$('edgeNumbers').querySelectorAll('tbody tr')].entries())tr.dataset.angle=angles[i]
}
function bodyEvidence(){
  if(!['bodyskin','bodycontrol'].includes(s.study))return
  const data=rows[0].bodySamples
  if(!data||data.report!==rows[1].bodySamples?.report)throw Error('Different body sources')
  const k=s.u
  const d=data.windows[k]
  const compare=s.study==='bodyskin'?d.oblique:d.reduced
  const missing=Object.entries(data.windows).filter(([,v])=>!v).map(([k])=>k+' up to '+Math.max(...Object.values(data.largestOddSquare[k]))+' px')
  const pair=d.pair.map(v=>v.angle)
  $('sampling').hidden=false
  $('bandscore').textContent=s.u===s.v?[
    s.study==='bodyskin'?pair.join(' → '):pair[0]+' → half size',
    'Fixed · Broad '+compare.fixed.broad.toFixed(2)+' · Middle '+compare.fixed.middle.toFixed(2)+' · Fine '+compare.fixed.fine.toFixed(3),
    'RGB gap '+compare.medianMeanChannelGap.toFixed(1)+' / 255',
    missing.length?'No full window · '+missing.join(', '):null
  ].filter(Boolean).join('   /   '):'Different sites. Link the views and select a site to compare measurements.'
  const link=$('origin')
  link.hidden=s.u!==s.v||s.study!=='bodyskin'
  if(!link.hidden){
    link.textContent='Trace centre to originals ↗'
    link.href=url(bodySampleQuery(s.person,data,k))
  }
}
function patchEvidence(){
  if(!['cheekturn','cheektest'].includes(s.study))return
  const patch=rows[0].patch
  if(!patch||patch.head!==rows[1].patch?.head)throw Error('Different head sources')
  const linked=s.u===s.v
  const angle=s.on==='b'?s.v:s.u
  const d=patch.scores[angle],b=s.study==='cheekturn'?d.oblique:d.sameResampled
  const link=$('origin')
  $('sampling').hidden=false
  $('bandscore').textContent=linked?[
    'Correlation · Broad '+b.broad.toFixed(2)+' · Middle '+b.middle.toFixed(2)+' · Fine '+b.fine.toFixed(3),
    'Finest residual in quiet areas '+b.high[0].toFixed(3),
    'Same pixels resampled '+d.sameResampled.high[0].toFixed(3)+', shifted 1 px '+d.sameResampled.high[1].toFixed(3),
    s.study==='cheekturn'?'Median landmark residual '+d.landmarkResidualPx+' px'+(d.boundary?' · Translation reached its limit':''):null
  ].filter(Boolean).join('   /   '):'Different angles. Link angles and select an oblique to compare measurements.'
  link.hidden=!linked||s.study!=='cheekturn'
  if(!link.hidden)link.href=url(patchQuery(s.person,patch,angle,s.on?[s.mx,s.my]:undefined))
}
function showSurvey(){
  const areas={centreFront:'Neckline',upperBack:'Upper back',sidesAtHip:'Hip sides',outerWristBand:'Wrist band',ankleAndFoot:'Ankle and foot'}
  const lines=[]
  const added=new Set()
  for(const [i,row] of rows.entries()){
    if(!row.survey||added.has(s[names[i]]))continue
    added.add(s[names[i]])
    const tag=cutLabels[s.study]?.[i]||({'survey-recut':'Swimwear','survey-zones':'Broad mask','survey-contour':'V mask','survey-multi':'Baseline','survey-approved':s.edition?'Candidate':'Approved'})[row.role]||title(row.role.slice(7))
    const d=row.survey.probes.relaxed
    const line=(label,r)=>{
      if(r)lines.push([tag+' · '+label,...[r.supported,r.repeated,r.conflict,r.blueOnly,r.none].map(pct),r.medianRgbGap??'—',r.p90RgbGap??'—'])
    }
    for(const [n,k] of [[4,'four'],[6,'six'],[8,'eight']])line(n+' views',d[k])
    line('8 on strict fit',row.survey.probes.strict.eight)
    for(const [k,v] of Object.entries(areas)){
      line(v,d.bands[k])
      if(d.examples[k]){
        const a=document.createElement('a')
        a.href=url(conflictQuery(s.person,row.survey,k))
        a.textContent=tag+' · '+v+' ↗'
        $('examples').append(a)
      }
    }
  }
  if(!lines.length)return
  $('legend').hidden=$('surface').hidden=false
  if($('examples').childElementCount)$('examples').prepend('Trace a conflict')
  table('survey','Area below the head on the rough fit. Eligible means one or more views and no blue contradiction. Repeated means at least two such views. Region rows use all eight views and the relaxed fit. RGB gaps are mean absolute channel differences out of 255 for the two most frontal eligible samples. Lighting and projection both contribute.',
    ['Source','Eligible','Repeated','Conflict','Blue only','Missing','Median gap','90th pct. gap'],lines)
}
function renderReport(){
  const m=report.metrics,c=report.cost,r=report.rough
  const ok=Boolean(wrapper.review)
  const first=groups.first.split('.').includes(s.set)
  $('set').hidden=$('report').hidden=false
  $('set').dataset.approved=String(ok)
  $('verdict').textContent=title(s.person)+' · '+(ok?'Approved':report.reasons.length?'Flagged':first?'First attempt':'Candidate')+' · '+report.version
  $('budget').textContent=c.images+'/'+c.requests+' delivered · $'+c.usd.toFixed(2)+' est.'+(c.unpriced?' + '+c.unpriced+' unpriced':'')+' · '+(report.limitations?'Derived body normals':'Separate body normals')
  $('stamp').href='data/'+wrapper.report+'.json'
  $('stamp').textContent=wrapper.report.slice(0,8)+' ↗'
  const other=pairedDecision(s.set)
  if(other)button($('stamp').parentNode,first?'Review decision':'First attempt',()=>navigate({...s,set:other,evidence:'1'}))
  for(const [k,v] of Object.entries(sections))if(k!=='transfer'||report.transfer)button($('tabs'),v,()=>navigate({set:s.set,person:s.person,...preset(k)}),k===(s.tab||(!s.a?'turn':null)))
  if(catalog[s.person]['survey-approved']?.report===wrapper.report)button($('tabs'),'Surface coverage ↗',()=>openStudy('selected'))
  else if(catalog[s.person]['survey-contour']&&catalog[s.person].contour?.key===report.keys.contour)button($('tabs'),'Surface coverage ↗',()=>openStudy('footprint'))
  if(catalog[s.person]['colour-subsets']?.report===wrapper.report)button($('tabs'),'Choose views ↗',()=>openStudy('angles'))
  if(catalog[s.person]['colour-tolerance']?.report===wrapper.report)button($('tabs'),'Registration ↗',()=>openStudy('tolerance'))
  if(catalog[s.person]['body-source']?.report===wrapper.report)button($('tabs'),'Body samples ↗',()=>openStudy('bodyskin'))
  if(catalog[s.person]['mask-edges']?.report===wrapper.report)button($('tabs'),'Colour edges ↗',()=>openStudy('edges'))
  if(catalog[s.person]['turn-contour-sample']?.source===report.keys.contour)button($('tabs'),'Identity ↗',()=>openStudy('contourmatch'))
  if(catalog[s.person]['skin-facing']?.source===report.keys.head)button($('tabs'),'Cheek angles ↗',()=>openStudy('cheekturn'))
  if(catalog[s.person]['confidence-body']?.report===wrapper.report)button($('tabs'),'Field support ↗',()=>openStudy('bodytrust'))
  if(catalog[s.person].projection?.report===wrapper.report)button($('tabs'),'Centring ↗',()=>openStudy('offset'))
  const links=[
    ['Wrist loss','rear6-both','rear6-fit',0,'errors'],
    ['Chest profile','rear6-both','rear6-fit',2,'clay'],
    ['4 vs 6 unseen','4-both','rear6-both',1,'errors'],
    ['8 views','8-both','8-fit',7,'errors']
  ]
  for(const [label,a,b,v,mode] of links){
    const link=document.createElement('a')
    link.href='/sculpt/?'+new URLSearchParams({a:r.models[a].key,b:r.models[b].key,v,mode,source:mode==='errors'?'mask':'source'})
    link.textContent=label+' ↗'
    $('links').append(link)
  }
  const text=[
    wrapper.review?.decision,
    first?'Archived before visual review. The holdout budget was six requests and zero retries.':null,
    report.reasons.length?'Open checks · '+report.reasons.join(', '):null,
    report.limitations?report.limitations+'. Computed slopes inherit the depth errors.':null,
    'Eight level views preserve coverage. Six of them can supply a first fit. Two front obliques stay out of that comparison. The ten head views are reused. The six hand and foot views supply local shape at a different scale.',
    'Mask overlap, worst view · '+Object.entries(m.maps).map(([k,value])=>k+' '+pct(value.minIoU)).join(' · ')+'. Orientation checks use silhouette and depth slopes. Review the decoded channels when axes reverse.',
    'Front vs reflected rear '+pct(m.body.facing)+' · Mirrored side views '+pct(m.body.sides)+' · Height spread '+pct(m.body.spread)+' · Nominal height '+report.height+' m. Coverage windows count projected pixels.',
    c.requests+' submissions, '+c.retries+' retries, '+Math.round(c.seconds)+' seconds of API time. Forecast $'+c.forecast.toFixed(2)+'. Previous head costs excluded. No open licence assumed.'
  ]
  for(const line of text.filter(Boolean)){
    const p=document.createElement('p')
    p.textContent=line
    $('assessment').append(p)
  }
  table('evidence','Rough fits at common nominal cameras. Unused angles are on the same generated sheet. The profile and outer arm band belong to the fit.',
    ['Fit','Unused outlines','Unused depth ≤30 mm','Unused angle ≤25°','Profile error','Outer missed','Outer extra','Pieces'],
    Object.entries({'4-both':'Four','rear6-both':'Six with rear','rear6-fit':'Six, allow one miss','8-both':'Eight','8-fit':'Eight, allow one miss'}).map(([k,label])=>{
      const v=r.models[k]
      return [label,...(v.unusedFront?.map(pct)||['—','—','—']),v.inputLeftMAEmm+' mm',pct(v.missingOuter),pct(v.extraOuter),v.components]
    }))
  table('directions','Eight-view fit. Camera search can absorb errors in posture and shape. A dash means no search.',
    ['Camera','Requested yaw','Fitted yaw','Fitted pitch','Zoom','Depth offset'],
    report.views.body.map(v=>{
      const c=r.cameras[v.name],q=c.search
      return [v.name,c.angle[0]+'°',q?q.angle[0]+'°':'—',q?q.angle[1]+'°':'—',q?q.zoom.toFixed(3):'—',Math.round(c.bias*1000)+' mm']
    }))
  $('report').open=!!s.evidence
  $('report').ontoggle=()=>{s.evidence=$('report').open?'1':null;save()}
}
const sheetViews={
  turn:['Front',1,'Front','colour','turn'],
  side:['Profile',1,'Left','colour','turn'],
  back:['Rear',1,'Rear','colour','turn'],
  face:['Body face',1,'Front','colour','face','Face'],
  leftface:['L 45°',1,'L 45','colour','face','Face'],
  rightface:['R 45°',1,'R 45','colour','face','Face'],
  head:['Head guide',0,'Front','colour','face','Face'],
  hand:['Right palm',3,'Palm','colour','hands'],
  foot:['Sole',3,'Sole','colour','feet'],
  transfer:['Colour mask',1,'Front','transfer','transfer'],
  depth:['Depth',2,'Front','depth','depth'],
  slopes:['Normals',2,'Front','normal','slopes'],
  surface:['Surface coverage','survey-approved','Front','eight','selected'],
  shift:['±1% shift','colour-tolerance','Front','one','tolerance']
}
function orbitStudy(set){
  return ['orbitSelected','orbitReserve','orbitTen','orbitPitch','orbitPose','orbitGuides','orbitLevel','orbitStart'].map(k=>set?.['h3-'+k]).find(r=>r?.views.includes('L 45'))
}
function menu(current){
  const library=$('studyLibrary')
  $('openLibrary').onclick=()=>library.showModal()
  library.onclick=e=>{
    if(e.target!==library)return
    const r=library.getBoundingClientRect()
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)library.close()
  }
  function studyLink(group,label,view,selected){
    const link=document.createElement('a')
    link.href=url(view)
    link.textContent=label
    if(selected)link.setAttribute('aria-current','page')
    $(group+'Links').append(link)
  }
  if(catalog.orla?.['h3-orbitSelected']||s.geometry===photoMenu)studyLink('work','Orla · Front maps',{fields:photoMenu},s.geometry===photoMenu)
  const entry=catalog.orla?.['h3-orbitSelected']
  const study=entry?.locks||entry?.ground||entry?.results
  if(study)studyLink('work','Orla · View count',{orbit:study},s.orbit===study)
  const h3=orbitStudy(catalog.orla)||catalog.orla?.['h3-final']||catalog.orla?.['h3-pilot']||catalog.orla?.['h3-mixed']||catalog.orla?.['h3-sweep']||catalog.orla?.['h3-active16']||
    catalog.orla?.['h3-primary']||catalog.orla?.['h3-photo16']
  if(h3)studyLink('work','H3 Image',h3.views.includes('Left')||h3.views.includes('Right')?
    {person:'orla',a:h3.key,b:h3.key,u:'Front',v:h3===orbitStudy(catalog.orla)?'L 45':h3.views.includes('Right')?'Right':'Left',free:1,region:'Fit'}:
    {person:'orla',a:catalog.orla['h3-guide'].key,b:h3.key,region:'Fit'},s.b===h3.key)
  const signed=catalog.orla?.['signed-design']?.lineup
  if(signed)studyLink('sets','Signed designs',{looks:signed},s.looks===signed)
  const looks=catalog.orla?.fieldlook2?.revised||catalog.orla?.fieldlook2?.lineup
  if(looks)studyLink('earlier','Wardrobe history',{looks},s.looks===looks)
  const sameCast=groups.approved&&current.split('.').sort().join('.')===groups.approved.split('.').sort().join('.')
  if(current&&!sameCast)studyLink('sets','All sets',{batch:current},s.batch===current)
  for(const [k,v] of Object.entries(groups)){
    if(!hasGroup(k))continue
    studyLink(k==='first'?'earlier':'sets',({development:'Development',first:'First attempts',approved:'Reviewed cast'})[k],{batch:v},s.batch===v||k==='approved'&&sameCast&&s.batch===current)
  }
  if(!s.batch&&!s.looks&&current&&!(s.a&&s.a===s.b&&catalog[s.person]?.['signed-design']?.key===s.a))studyLink('sets','Why this recipe?',{batch:sameCast?groups.approved:current,guide:'1'})
}
function hasGroup(k){
  const people={development:['orla','arun','mara','ivar','ren'],first:['sanaa','lev']}
  return (people[k]||[...people.development,...people.first]).every(n=>catalog[n]?.contour?.review)
}
function canOpen(href,rough){
  const q=new URL(href,location.href)
  const get=k=>q.searchParams.get(k)
  if(q.pathname==='/sculpt/')return [get('a'),get('b')].every(k=>rough.has(k))
  if(get('batch'))return hasGroup(get('batch'))
  if(get('set'))return Object.values(catalog).some(r=>r.contour?.review===get('set'))
  const role=catalog[get('person')||'orla'],study=studies[get('study')]
  return role&&study&&role[study[1]]&&role[study[2]]
}
async function findings(){
  const [orla,,mara,ivar,ren]=groups.development.split('.')
  const rough=new Set((await json('/sculpt/catalog.json')).map(row=>row.key))
  const rows=[
    ['start budget holdouts','Test the frozen recipe','Both first attempts passed the checks within six requests each. Sanaa supplied separate normals. Google blocked Lev’s body normal and the script estimated slopes from depth.','?batch=first&tab=slopes','Inspect both first attempts'],
    ['clothing','Clear the outer hips','The hip sides do not need a connecting band. A and B have the same rough fit. Each uses its own eight colour angles.','?study=hiparea&opening=hip&drop=44','Measure the opening'],
    ['clothing texture','Test an uninterrupted finish','A text-only illustration keeps painted colour over the entire mannequin. Look for the two triangles of dots at three angles. This tests painted motifs, without establishing pore correspondence.','?study=shell','Compare the finishes'],
    ['clothing texture','Generate the four masks in one draw','Giving the front triangle a specific width clears the hips. Asking for matte pigment keeps light and shadow across the blue. Compare the earlier edit with the new text-only sheet.','?study=pigmentedit','Inspect the text-only result'],
    ['clothing fields','Check the shading','Compare flat overlay and shaded pigment. Only colour is available on these two draws.','?study=pigment','Compare the shape cues'],
    ['clothing','Remove the hip bands in a second pass','A is the preferred text-only colour sheet. B uses A as its only image input. It clears both sides. Inspect the skin in the other regions for redraws.','?study=sides&region=Hips&u=L+45&v=L+45','Compare original and edit'],
    ['clothing','Check the side gap','Only the lower mask paragraph changes. Asking for disconnected front and rear shapes still leaves a blue band over the hip.','?study=gap&region=Hips&u=L+45&v=L+45','Inspect both hips'],
    ['clothing','Inspect the preferred colour study','Round upper masks remove the upward points. Leaving the shape unspecified brings back a band across the back. Both are text-only draws.','?study=minimal','Compare the shapes'],
    ['clothing','Check a second text-only prompt','Describing the clear hip in profile keeps the upper panels separate but still gives broad blue sides at the hips. Both prompts start without images.','?study=regions&region=Hips&u=L+45&v=L+45','Compare both prompts'],
    ['clothing identity','Start without a body image','Compare the hip edit with a fresh text-only turn. Look for side bands, changes in the face and the gap between the upper panels.','?study=fresh','Inspect both starts'],
    ['clothing fields','Check the material boundary','A material ID should have zero thickness. Check depth and the change in normal direction across the painted edge on the same grid.','?study=paintedge','Inspect the measurement'],
    ['clothing','Test a painted mask','Compare two edits of the same colour sheet. One uses physical swimwear and one uses opaque blue material IDs. Inspect each on the original fit.','?study=outfits','See both edits'],
    ['clothing texture','Count the remaining gaps','Add only repeated colour from the alternate cut where the first sheet saw blue. Select Either sheet to see an optimistic upper bound.','?study=editgain&opening=v&region=Neckline&drop=31','Measure the V'],
    ['clothing','See the cuts in colour','A is the edited swimsuit with straps and a back band. B is the V colour mask with a clear back. Use Front and Rear to compare.','?study=back&u=Front&v=Front','Compare Orla’s two cuts'],
    ['clothing','Remove the men’s upper panel','Arun’s first request explicitly covered the chest. The revised request specifies only standard men’s swim briefs. The briefs also change at the hips.','?study=men&person=arun','Compare Arun’s two turns'],
    ['clothing','Keep the open back','On Orla, the V masks leave about 70% of the rough body eligible for colour. Edited swimwear reaches 61% and exposes more of the central neckline.','?study=cutsurface','Compare coverage'],
    ['start clothing','Test a deeper V','The short opening on Orla has almost continuous coverage. Move the tip from 26% to 31% down her projected height and the last third loses all usable colour.','?study=selected&person=orla&l=eight&r=eight&region=Neckline&opening=v&drop=26&dropB=31','Adjust both openings'],
    ['clothing','Raise the hip opening','Switching from broad to V masks reduces the gap on Orla’s rear projection from 95% to 54%. The very top of the proposed opening still lacks colour.','?study=broadsurface&region=Hips&opening=hip&drop=44','Try a higher cut'],
    ['identity texture','Trust the head for marks','All 21 front and oblique faces scored highest with their own guide among seven. The crossing lines on Ivar’s cheek still disappear on his body sheet.','?set='+ivar+'&tab=skin','Inspect the scar'],
    ['clothing holdouts','Check the weaker transfer','Only 58% of Sanaa’s rough body is eligible for colour. Just 11% of the hip sides qualify. Use the marked conflicts to compare the original pixels.','?study=selected&person=sanaa','Inspect Sanaa’s coverage'],
    ['clothing fields holdouts','Look for residual seams','The middle neckline is usually smooth. On Sanaa the normal turns 36° across the lower edge of the top and 94° at the front leg opening. Keep these areas uncertain.','?study=edges&person=sanaa&region=Hips','Check the edge in the field'],
    ['identity cameras holdouts','Read the actual turn','Lev’s front obliques fit nearer 28° than 45°. His left view scores only 0.011 higher against his guide than against Ivar’s.','?study=guidematch&person=lev','Compare Lev to his guide'],
    ['identity','Compare the two sides','All seven selected turns pair with themselves in both directions. The original one-guide and eight-guide trials each miss one comparison. This test can favour similarity in lighting or pose.','?study=contourmatch&person=ren&u=R+45&v=R+45','Inspect the narrowest match'],
    ['cameras texture','Keep eight colour angles','A second usable angle covers 45% of Orla’s rough body with eight views, 27% with six. Rough fits still cut through wrists.','?study=selected&person=orla&l=six&r=eight','Inspect repeat coverage'],
    ['cameras','Try a different six','The camera set used to check shape gives two usable colours over 26% of the average development body. Keeping front, rear and the four diagonals gives 34%.','?study=angles&person=orla&chooseA=125&chooseB=187','Toggle each source'],
    ['cameras texture','Allow for registration error','Orla’s 70% eligible share falls to 47% when samples have to stay eligible within a shift of 1% of height in either direction. Visibility stays fixed.','?study=tolerance&person=orla','Test smaller shifts'],
    ['cameras','Check camera centres','Moving the camera 19 pixels removes much of Ivar’s outline error. The same rule hurts Mara’s right oblique.','?study=offset&person=ivar','Hold the mesh fixed'],
    ['fields budget','Spend pixels on colour','On four extra cameras, raising the body fields from 4K to 8K changes mean outline overlap from 87.29 to 87.32%. The fit uses a 9 mm grid.','/sculpt/?a=06e11f99e4b2716d50e26a49b31c74a6fe6cc4c541ee5e2b335527166510576f&b=cbc53201092d1ecf32aafd7878737b31f58c1c20784ac991fd6659debb491e18&v=3&mode=errors&source=mask','Compare reloaded sculpts'],
    ['fields','Separate shape from pigment','Mara’s horizontal component needs reversing. Smoothing a clothing edge can still invent concealed shape.','?set='+mara+'&tab=slopes','Check decoded slopes'],
    ['fields holdouts','Label derived normals','One of Orla’s six requests failed. Local slopes from depth can guide broad shape. They contain no independent measurement.','?set='+orla+'&tab=slopes','Review the fallback'],
    ['texture','Keep the close views','The far foot appears above Ren’s near foot in profile. The single foot helps read that outline. Individual toe positions and scale remain uncertain.','?set='+ren+'&tab=feet','Compare both scales'],
    ['start texture','Separate marks from pores','Fine cheek structures show some agreement across head views. The smallest variations in quieter areas give nearly zero correspondence. A one-pixel error also hurts the control.','?study=cheekturn&person=ivar','Compare registered patches'],
    ['texture','Check a body overlap','A small median colour gap can hide completely different fine patterns. Use the same triangle to find both source pixels. The forearm search often lacks a wide enough window.','?study=bodyskin&person=orla','Check projected skin'],
    ['fields','Inspect rejected pixels','A first visible surface must face its camera. Exclude backwards directions, and downweight discontinuities and covered areas.','?study=headtrust','Inspect exclusions'],
    ['start cameras holdouts','Inspect the wrist tradeoff','Lev’s strict six-view fit loses 17% of the outer arm region. Allowing one miss preserves more wrist and adds excess volume. The front oblique shown here stayed outside both fits.','/sculpt/?a=acfc8641df5f8845093400da8b6765cfcf565d2205170d643177c439a5db8c53&b=6230cff57a3802b57d3b4369ecd5a21f68f2d3112d5a85f43861614ab4fad8bf&v=1&mode=errors&source=mask','Compare Lev’s rough meshes'],
    ['identity','Test one or eight guides','One head tile gave the closest matching guide in 12 of 15 development comparisons. Eight tiles gave 15 of 15. The score depends on pose, illumination and the alternatives.','?study=anchors&person=ivar&u=R+45&v=R+45','Compare Ivar’s right oblique'],
    ['identity','Check the text pilot','Without a supplied image, the original face was never verified. A reviewed head turn gives the generated views a shared guide. The requirement here is consistency across those views.','?study=likeness','Compare text and image inputs'],
    ['clothing identity','Question the redraw','A change of cut preserves Orla’s outline at 99.5% overlap. Only 0.11% of the shared warm pixels remain identical in every channel. Treat the edit as another observation.','?study=revised&areas=1','Inspect the changed pixels'],
    ['fields clothing','Inspect a smooth measurement pass','On the same swimwear image the median rear normal change at blue boundaries falls from 17.2° to 1.8°. An apparently clean field still cannot establish concealed shape.','?study=maps&u=Rear&v=Rear&l=normal&r=normal','Look for the clasp'],
    ['cameras','Start with known cameras','On two dressed controls, four to eight views adds 14–15 percentage points of overlap on unused outlines. Two elevated views add about two more. The synthetic observations still have uncertain cameras.','/sculpt/?a=dd50a6319ca09d9ce61f9160b9b6b14e51d38812433cd50e5612cf60cad4fd18&b=fd6c4e19e4eb6765257439fa0d758e58f2ecba088178f373a07f7e5d460dc1e9&v=10&mode=errors&source=mask','Compare four and eight views'],
    ['cameras','Leave room for the palms','Raising the shoulders from a requested 26° to 45° gives the arms more clearance but leaves fewer pixels down the body. Hands still turn inward.','?study=stance','Compare the stances'],
    ['budget','Account for the whole investigation','The seven chosen sets used 42 requests, no retries and $8.75 in priced responses. All experiments together used 132 API submissions including two retries. The estimate is $27.60 plus five responses without usage. Earlier head work is separate.','?batch=approved','Compare prices by character'],
    ['budget','Test subscription generation','One Antigravity request with extra credits off returned a 1,344 × 756 image. The mouth spans 22 pixels versus 75 in the API text trial. The framing differs and this single example cannot establish a resolution ceiling.','?study=budget','Compare the two pilots'],
    ['holdouts','Keep unobserved colour out','Sanaa’s hip windows on the rear projection have over 99% gaps at both opening heights. The same script and checks accepted her body for visible evidence and rough shape.','?study=selected&person=sanaa&u=Rear&v=Rear&l=eight&r=eight&region=Hips&opening=hip&drop=49&dropB=44','Inspect the missing colour']
  ]
  for(const [topics,heading,body,href,label] of rows){
    const available=canOpen(href,rough)
    const link=document.createElement(available?'a':'section'),strong=document.createElement('strong'),p=document.createElement('p')
    link.dataset.topics=topics
    if(available)link.href=href
    strong.textContent=heading
    p.textContent=body
    link.append(strong,p,available?label+' ↗':'Requires the local study archive')
    $('findings').append(link)
  }
  const filter=chapter=>{
    for(const node of $('findings').children)node.hidden=chapter!=='all'&&!node.dataset.topics.split(' ').includes(chapter)
    for(const b of $('chapters').children)b.setAttribute('aria-pressed',String(b.dataset.chapter===chapter))
  }
  for(const [key,label] of Object.entries(chapters)){
    const b=button($('chapters'),label,()=>{
      s.chapter=key
      filter(key)
      save()
    })
    b.dataset.chapter=key
  }
  filter(s.chapter||'start')
  $('guide').open=!!s.guide
  $('guide').ontoggle=()=>{s.guide=$('guide').open?'1':null;save()}
}
async function showBatch(current){
  if(s.batch==='current')s.batch=current
  if(!s.batch)throw Error('Missing local evaluations')
  const keys=s.batch.split('.')
  const id=s.tab||'turn'
  if(!Object.hasOwn(sheetViews,id))throw Error('Unknown batch section')
  const [,part,angle,channel,tab,region]=sheetViews[id]
  const mapped=typeof part==='string'
  const stamps=s.maps?.split('.')
  if(stamps&&stamps.length!==keys.length)throw Error('The gallery lacks a coverage map')
  const sheets=await Promise.all(keys.map(async (key,i)=>{
    const wrap=await json('data/'+key+'.json')
    if(!/^[a-f0-9]{64}$/.test(wrap.report))throw Error('Wrong batch item')
    const data=await json('data/'+wrap.report+'.json')
    if(data.name!==wrap.name||wrap.review&&wrap.review.report!==wrap.report)throw Error('Wrong assessment')
    const role=mapped?part:data.roles[part]
    const source=mapped?stamps?.[i]||dataIndex(data)[role]?.key:data.keys[role]
    if(!source)throw Error('Missing local '+role+' for '+data.name)
    const record=await json('data/'+source+'.json')
    if(record.name!==data.name||record.role!==role)throw Error('Wrong observation')
    if(mapped&&(record.survey||record.tolerance)?.report!==wrap.report)throw Error('Coverage belongs to a different approval')
    return {key,wrap,data,record,source}
  }))
  if(mapped)s.maps=sheets.map(v=>v.source).join('.')
  if(new Set(sheets.map(v=>v.data.name)).size!==sheets.length)throw Error('Repeated subject')
  menu(current)
  await findings()
  $('batch').hidden=false
  $('copy').onclick=copy
  const totals=k=>sheets.reduce((sum,v)=>sum+v.data.cost[k],0)
  const archive=s.batch===groups.first
  $('batch').querySelector('h1').textContent=archive?'First attempts':s.batch===groups.approved?
    'Phase 2 · Reviewed cast':s.batch===groups.development?'Phase 2 · Development':'Reference sets'
  const status=archive
    ?'First attempts · '+sheets.filter(v=>!v.data.reasons.length).length+' of '+sheets.length+' passed technical checks · before visual review'
    :sheets.filter(v=>v.wrap.review).length+' of '+sheets.length+' approved'
  $('totals').textContent=status+' · '+totals('images')+' of '+totals('requests')+' images · $'+totals('usd').toFixed(2)+' estimated'+(totals('unpriced')?' + '+totals('unpriced')+' unpriced':'')
  for(const [k,[label,role]] of Object.entries(sheetViews)){
    if(typeof role==='string'&&k!==id&&!sheets.every(({data,wrap})=>dataIndex(data)[role]?.report===wrap.report))continue
    button($('browse'),label,()=>navigate({batch:s.batch,tab:k,guide:s.guide,chapter:s.chapter}),k===id)
  }
  if(mapped){
    const key=$('mapKey')
    key.hidden=false
    key.textContent=(archive?'Additional check of the original reports. ':'')+'Eight colour views on each relaxed six-view fit. '+(id==='shift'?
      'Each source must stay usable within ±1% of height in both axes. This is a sensitivity test.':
      'The upper 14% of height is reserved for the head. Select a character to compare fewer views.')
    const legend=$('legend')
    key.append(legend)
    legend.hidden=false
    if(id==='shift')legend.children[2].textContent='Blue risk only'
  }
  const results=[]
  const jobs=[]
  for(const {key,wrap,data,record,source} of sheets){
    const name=title(data.name),m=data.metrics,rough=data.rough.models
    const assessment=wrap.review?'Approved':data.reasons.length?'Flagged':archive?'Technical pass':'Under review'
    const node=document.createElement('a'),caption=document.createElement('strong')
    const extra=tab==='turn'?{u:angle,v:angle==='Rear'?'Front':'Rear'}:tab==='feet'?{v:angle}:tab==='face'?{u:angle,v:angle}:['slopes','depth'].includes(tab)?{u:angle,v:angle,region:'Fit'}:{}
    node.href=mapped?url({a:source,b:source,person:data.name,edition:isBriefs(data)?'briefs':null,study:tab,l:studies[tab][7],r:channel}):url({set:key,...preset(tab,data),...extra})
    caption.textContent=name+(['sanaa','lev'].includes(data.name)?' · Holdout':'')+' ↗'
    const canvas=document.createElement('canvas'),status=document.createElement('span'),stamp=document.createElement('small')
    canvas.setAttribute('aria-label',name+' · '+sheetViews[id][0])
    canvas.width=440
    canvas.height=part===3||region?500:700
    const frame=record.frames[angle]
    const file=channel==='transfer'?data.transfer?.[angle]?.mask:channel==='normal'&&frame.images.canonical?frame.images.canonical:frame.images[channel]
    if(!file)throw Error('Missing '+name+' '+channel)
    if(channel!=='colour')canvas.style.setProperty('--bg',mapped?'#0e1518':'black')
    const im=new Image()
    im.src='data/'+file
    jobs.push(im.decode().then(()=>{
      const ctx=canvas.getContext('2d')
      const [x,y,w]=focus(frame,region||'Fit',record.kind)
      const scale=region?canvas.width/w:Math.min(canvas.height/(frame.box[3]*1.07),canvas.width/(frame.box[2]*1.04))
      ctx.fillStyle=channel==='colour'?'white':mapped?'#0e1518':'black'
      ctx.fillRect(0,0,canvas.width,canvas.height)
      ctx.imageSmoothingQuality='high'
      ctx.drawImage(mapped?coverageCanvas(im):im,canvas.width/2-x*scale,canvas.height/2-y*scale,im.width*scale,im.height*scale)
    }).catch(()=>{throw Error('Missing image '+file)}))
    status.dataset.approved=String(!!wrap.review)
    status.textContent=assessment+' · '+(data.limitations?'Derived slopes':'Separate slopes')
    stamp.textContent=key.slice(0,9)+' · '+data.version
    if(mapped){
      const {eight,bands}=record.survey?.probes.relaxed||{}
      const areas=bands||record.tolerance.regions.one
      const score=eight||areas.body
      status.textContent=pct(score.supported)+' eligible'
      stamp.textContent=pct(score.repeated)+' repeated'
      results.push([name,...[score.supported,score.repeated,score.conflict,
        ...['centreFront','upperBack','sidesAtHip','outerWristBand','ankleAndFoot'].map(k=>areas[k].supported)].map(pct)])
    }
    node.append(caption,canvas,status,stamp)
    $('gallery').append(node)
    const note=document.createElement('p'),open=document.createElement('a')
    open.href=url({set:key,evidence:'1'})
    open.textContent=name+' ↗'
    const original=archive?(data.limitations||'All six responses delivered. Separate body normals.')+' No retries.':null
    note.append(open,'   '+(wrap.review?.decision||data.reasons.join(', ')||original||'Awaiting visual review.'))
    $('decisions').append(note)
    const smallest=Math.min(...Object.values(m.maps).map(v=>v.minIoU))
    if(!mapped)results.push([name,Math.round(m.mouth)+' px',m.faces.Front?.toFixed(2)??'—',pct(m.body.sides),pct(smallest),
      pct(m.parts.palm.iou),pct(m.parts.footIoU),pct(rough['rear6-both'].unusedFront[0]),pct(rough['rear6-both'].missingOuter),pct(rough['rear6-fit'].missingOuter),
      '$'+data.cost.usd.toFixed(2)+(data.cost.unpriced?' + ?':'')])
  }
  if(mapped)table('numbers','Share of rough area below the head. Repeated means at least two eligible samples. The last five columns give eligibility within each region. Pose, lighting and an inaccurate fit can still invalidate a colour.',
    ['Subject','Eligible','Repeated','Conflict','Centre front','Upper back','Hip sides','Wrist band','Ankle and foot'],results)
  else table('numbers','Same measurements for each set. Outline overlap in two unused front obliques tests the six-view fit. Arm losses compare strict and relaxed fits on the front input. Map overlap checks boundaries only. Cost excludes the earlier head sheets and unpriced submissions.',
    ['Subject','Mouth','Face score','Profiles','Worst map','Palm','Foot','Unused outline','Arm lost','Relaxed','Estimate'],results)
  await Promise.all(jobs)
  save()
  document.body.dataset.ready='true'
}
async function showLooks(current){
  const items=await json('data/'+s.looks+'.json')
  if(items.map(v=>v.name).join()!=='orla,arun,mara,ivar,ren')throw Error('Wrong development group')
  menu(current)
  $('copy').onclick=copy
  const batch=$('batch'),faces=s.tab==='faces'
  const signed=items.every(item=>item.slot==='signed-design')
  const revisions=items.filter(v=>v.history?.length)
  const neck=s.tab==='neck',changes=s.tab==='changes'||neck
  if(changes&&!revisions.length)throw Error('This lineup has no earlier renders')
  batch.classList.add('looks')
  batch.classList.toggle('changes',changes)
  batch.querySelector('h1').textContent=signed?'Signed designs':'Wardrobe proposals'
  batch.querySelectorAll('details,.table').forEach(el=>el.hidden=true)
  const attempts=items.flatMap(item=>[...(item.history||[]),item])
  const total=attempts.every(item=>item.usd!=null)?' · $'+attempts.reduce((sum,item)=>sum+item.usd,0).toFixed(2)+' estimated':''
  $('totals').textContent=signed?'Step 1 · Five complete designs · User approved':'5 portraits · '+attempts.length+' renders including revisions · 2K'+total
  const tabs=[[undefined,'Design heights'],['fit','Equal heights'],['faces',signed?'Face crops':'Compare faces']]
  if(revisions.length)tabs.push(['changes','Before and after'],['neck','Face and neck'])
  for(const [tab,label] of tabs){
    button($('browse'),label,()=>navigate({looks:s.looks,tab}),s.tab===tab)
  }
  $('mapKey').hidden=false
  $('mapKey').textContent=neck?'First full-body crop on the left, selected revision on the right. Match eye spacing and inspect the cheeks, jaw and neck together.':changes?'First proposal on the left, selected revision on the right. Matched hair-to-sole height. Select a pair for closer inspection.':faces?'Original above, full-body crop below. Select a face to compare native detail.':
    (s.tab==='fit'?'Figures shown at equal height. ':'Scaled from hair to soles using proposed heights. Hair and footwear affect the comparison. ')+
    'Select a character to inspect the full render beside the original portrait.'
  if(signed)$('mapKey').textContent=(faces?'Face crops use the signed images only. ':s.tab==='fit'?'Figures shown at equal height. ':'Scaled to proposed heights from hair to soles. ')+'Select a design to examine the original and mark a detail.'
  const cards=await Promise.all((changes?revisions:items).map(async item=>{
    const {name,a,b,cm,outfit}=item
    const node=document.createElement('a'),caption=document.createElement('strong'),label=document.createElement('span')
    node.href=signed?url({person:name,a:b,b,region:'Face',native:1,free:1}):url({person:name,a:changes?item.history[0].b:a,b,region:faces||neck?'Face':'Fit'})
    caption.textContent=title(name)+'   ·   '+cm+' cm ↗'
    label.textContent=outfit
    node.append(caption)
    const frames=faces&&!signed?[{b:a,slot:'portrait'},item]:changes?[item.history[0],item]:[item]
    for(const {b:key,slot='fieldlook2',top,sole} of frames){
      if(!/^[a-f0-9]{64}$/.test(key))throw Error('Invalid asset key')
      const row=await json('data/'+key+'.json'),frame=row.frames.Front
      if(row.name!==name||row.role!==slot)throw Error('Wrong wardrobe source')
      const image=new Image()
      image.src='data/'+frame.images.colour
      await image.decode()
      const canvas=document.createElement('canvas')
      canvas.width=480
      canvas.height=neck?665:faces?480:980
      canvas.setAttribute('aria-label',title(name)+(key===a?' original':key===b?' proposal':' first proposal'))
      const ctx=canvas.getContext('2d')
      ctx.imageSmoothingQuality='high'
      if(neck){
        const {eyes:[x,y],pupil}=frame.face
        const scale=480/(pupil*4.4)
        ctx.drawImage(image,240-x*scale,192-y*scale,image.width*scale,image.height*scale)
      }else if(faces){
        const [cx,cy,w]=focus(frame,'Face',row.kind)
        ctx.drawImage(image,cx-w/2,cy-w/2,w,w,0,0,480,480)
      }else{
        const scale=(changes||s.tab==='fit'?184:cm)*5/(sole-top)
        ctx.drawImage(image,(480-image.width*scale)/2,960-sole*scale,image.width*scale,image.height*scale)
      }
      node.append(canvas)
    }
    node.append(label)
    return node
  }))
  $('gallery').append(...cards)
  batch.hidden=false
  document.body.dataset.ready='true'
}

async function start(){
  archive=await json('catalog.json')
  let query=location.search
  const menuKey=new URLSearchParams(query).get('fields')
  if(menuKey!==null){
    if(!/^[a-f0-9]{64}$/.test(menuKey))throw Error('Invalid front map index')
    query=photoQuery(query,await json('data/'+menuKey+'.json'))
  }
  s=parse(query)
  setEdition(s.edition)
  const requested=new URLSearchParams(query)
  const defaultsForLink=values=>{
    for(const [k,v] of Object.entries(values))if(!requested.has(k))s[k]=v
  }
  const current=Object.values(catalog).map(v=>v.contour?.review).filter(Boolean).join('.')
  if(s.orbit)return showOrbit(current)
  if(!requested.size&&current.split('.').sort().join('.')===groups.approved.split('.').sort().join('.'))s.batch=groups.approved
  if(s.looks)return showLooks(current)
  if(s.batch)return showBatch(current)
  menu(current)
  if(s.set){
    wrapper=await json('data/'+s.set+'.json')
    s.person??=wrapper.name
  }
  s.person??=catalog.orla?'orla':Object.keys(catalog)[0]
  if(!Object.hasOwn(catalog,s.person))throw Error('Missing local character '+s.person)
  if(s.set){
    report=await json('data/'+wrapper.report+'.json')
    if(isBriefs(report)!==Boolean(s.edition)){
      s.edition=isBriefs(report)?'briefs':null
      setEdition(s.edition)
    }
  }
  if(s.edition&&!archive[s.person]['v2-contour'])throw Error('Missing men’s revision for '+s.person)
  const set=catalog[s.person]
  const active=set.contour?.review
  if(!s.a&&!s.study&&!s.set&&active)s.set=active
  if(s.set){
    wrapper??=await json('data/'+s.set+'.json')
    if(!/^[a-f0-9]{64}$/.test(wrapper.report)||wrapper.name!==s.person)throw Error('Wrong set')
    report??=await json('data/'+wrapper.report+'.json')
    if(report.name!==s.person||wrapper.review&&wrapper.review.report!==wrapper.report)throw Error('Unmatched review')
    renderReport()
  }else if(active){
    $('set').hidden=false
    $('verdict').textContent=title(s.person)+' · Experiments'
    button($('tabs'),'Open selected set',()=>navigate({set:active,person:s.person}))
  }
  if(set['v1-contour']&&set['v2-contour']){
    if(s.study!=='men')button($('tabs'),'Compare swimwear',()=>openStudy('men'))
    if(s.study!=='mensurface'&&set['v1-survey-approved']&&set['v2-survey-approved'])button($('tabs'),'Compare coverage',()=>openStudy('mensurface'))
    const other=archive[s.person][s.edition?'contour':'v2-contour']?.review
    if(other)button($('tabs'),s.edition?'Original set':'Swim briefs set',()=>navigate({set:other,tab:s.tab}))
  }
  if(s.person==='orla'&&cutLabels[s.study]){
    const choices=[['fresh','Text only']]
    const photographic=['photo','photoface','pigment','pigmentedit','pigmentface'].includes(s.study)
    const masks=['regions','round','minimal','gap','sides'].includes(s.study)
    if(photographic){
      choices.push(['sides','Earlier edit'],['photo','Flat overlay'],['photoface','Flat overlay faces'],['pigment','Shading'],['pigmentedit','Edit vs text'],['pigmentface','Skin detail'])
    }else if(masks||s.study==='fresh'){
      choices.push(['regions','Local blue'],['round','Round masks'],['minimal','Short prompt'],['gap','Hip gap'],['sides','Edit sides'],['photo','Photo'],['pigmentedit','Shaded pigment'])
    }
    if(!masks&&!photographic)choices.push(['shell','Mannequin'],['painted','Original vs paint'],['hipcolour','Hip edit'])
    if(['shell','dots'].includes(s.study))for(const [label,region,x,y,X,Y] of [['Sternum 1∶1','Neckline',0,-.16,-.035,-.16],['Hip 1∶1','Hips',.22,-.15,.14,-.15]]){
      button($('tabs'),label,()=>navigate({person:'orla',study:'dots',region,u:'Front',v:'L 45',native:1,free:1,x,y,X,Y}))
    }
    if(s.study.startsWith('hip'))choices.push(['hiparea','Hip coverage'],['hipgain','Add hips'],['hipdepth','Hip depth'],['hipnormal','Hip normals'],['hipedge','Hip edges'],['hipfit','Hip refit'])
    if(/^(paint|edit|outfits|halter)/.test(s.study))choices.push(['outfits','Halter vs paint'],['editarea','Same fit'],['editgain','Add paint'],['haltergain','Add halter'],['paintdepth','Depth'],['paintnormal','Normals'],['paintedge','Test edges'],['paintfit','Refit'])
    for(const [k,label] of choices){
      if(studies[k].slice(1,3).every(role=>set[role]))button($('tabs'),label,()=>navigate({person:s.person,study:k,u:s.u,v:s.v,region:k.endsWith('face')?'Face':s.region,...(k.endsWith('gain')||k.endsWith('area')||k.endsWith('fit')?{opening:s.opening,drop:s.drop,dropB:s.dropB}:{})}),k===s.study)
    }
  }
  if(cutLabels[s.study])for(const angle of ['Front','Rear'])button($('tabs'),angle,()=>{
    clear()
    s.u=s.v=angle
    reset(s.region)
    update().catch(fail)
  })
  if(s.study==='bodyskin'||s.study==='bodycontrol'){
    for(const [label,k] of [['Across cameras','bodyskin'],['Reduction control','bodycontrol']])button($('tabs'),label,()=>openStudy(k),s.study===k)
  }
  if(Object.hasOwn(turnStudies,s.study)){
    const side=s.study.endsWith('peer')?'peer':'match'
    for(const [k,label] of Object.entries(turns))if(set['turn-'+k+'-sample'])button($('tabs'),label,()=>openStudy(k+side),s.study===k+side)
    const check=s.study.slice(0,-side.length)
    button($('tabs'),side==='peer'?'Same person':'Closest other',()=>openStudy(check+(side==='peer'?'match':'peer')))
  }
  if(s.study==='cheekturn'||s.study==='cheektest'){
    for(const [label,k] of [['Across cameras','cheekturn'],['Resampling control','cheektest']])button($('tabs'),label,()=>openStudy(k),s.study===k)
  }
  if(supportLinks.some(([,,k])=>k===s.study)){
    for(const [label,group,k] of supportLinks)if(set['confidence-'+group])button($('tabs'),label,()=>openStudy(k),s.study===k)
  }
  const available=Object.keys(studies).filter(k=>(k!=='half'||s.person==='orla')&&(!Object.hasOwn(turnStudies,k)||k==='contourmatch'||s.study===k)&&set[studies[k][1]]&&set[studies[k][2]])
  if(!s.a&&report)defaultsForLink(preset(s.tab||'turn'))
  if(!s.a){
    const first=s.study||(available.includes('contour')?'contour':available.includes('cast')?'cast':available[0])
    if(first){
      if(!available.includes(first))throw Error('Unavailable comparison '+first)
      const [,a,b,u,region,,,l='colour',r='colour',v=u]=studies[first]
      const auto=['bodyskin','bodycontrol'].includes(first)&&!set[a].views.includes(u)?set[a].views[0]:null
      defaultsForLink({study:first,a:set[a].key,b:set[b].key,u:auto||u,v:auto||v,region,l,r})
    }else{
      const k=Object.values(set)[0]
      Object.assign(s,{a:k.key,b:k.key,u:k.views[0],v:k.views[0]})
    }
  }
  rows=await Promise.all(names.map(k=>json('data/'+s[k]+'.json')))
  if(rows.some(r=>r.geometryStudy)||s.geometry){
    geometryChoices={}
    const source=rows[0].geometryStudy?.colour
    const index=s.geometry?await json('data/'+s.geometry+'.json'):null
    const keys=geometryKeys(index,source,s.a,s.b)
    for(const id of keys){
      const r=id===s.a?rows[0]:id===s.b?rows[1]:await json('data/'+id+'.json')
      if(!source||r.geometryStudy?.colour!==source||r.name!=='orla'||r.frames.Front?.source!==source)
        throw Error('Geometry comparison requires the same Orla front')
      geometryChoices[id]=r.h3Study
    }
  }
  if(s.faces)faceStudy=faceComparison(await json('data/'+s.faces+'.json'),rows,[s.a,s.b])
  if(s.poses){
    const index=await json('data/'+s.poses+'.json')
    if(!index.poses||!Object.entries(index.poses).every(([k,label])=>/^[a-f0-9]{64}$/.test(k)&&typeof label==='string')||
      !rows.every((r,i)=>r.scanPose&&r.h3Study===index.poses[s[names[i]]]))throw Error('Pose comparison does not match these guides')
    poseChoices=index.poses
  }
  const sources=new Set(rows.flatMap(r=>Object.values(r.frames).map(f=>f.sample?.display).filter(Boolean)))
  for(const key of sources){
    if(!/^[a-f0-9]{64}$/.test(key))throw Error('Invalid photograph reference')
    if(!nativeReports.has(key))nativeReports.set(key,await json('data/'+key+'.json'))
  }
  if(report?.transfer)for(const [i,row] of rows.entries()){
    if(s[names[i]]===report.keys[report.roles[1]])for(const [angle,item] of Object.entries(report.transfer))row.frames[angle].images.transfer=item.mask
  }
  if(rows.some(r=>r.name!==s.person))throw Error('Wrong subject for requested build')
  for(const name of Object.keys(catalog)){
    if(rows.some(r=>r.h3Study&&!catalog[name][r.role]))continue
    if(s.a===s.b&&rows[0].role==='signed-design'&&!catalog[name]['signed-design'])continue
    const tab=button($('people'),title(name),()=>changePerson(name).catch(fail),name===s.person)
    const carry=s.study?rows.every(r=>catalog[name][r.role]):s.tab&&catalog[name].contour?.review
    tab.title=carry?'Same comparison on '+title(name):'Open '+title(name)
  }
  const design=s.a===s.b&&rows[0].role==='signed-design'
  const study=studies[s.study]
  if(study&&(sourceRole(study[1])!==rows[0].role||sourceRole(study[2])!==rows[1].role))throw Error('Wrong study for selected builds')
  if(study&&study.slice(1,3).some((role,i)=>role!==sourceRole(role)&&s[names[i]]!==set[role]?.key))throw Error('Wrong edition for selected builds')
  options($('finding'),[['','Choose a comparison'],...available.map(k=>[k,studies[k][0]])],s.study,k=>{if(k)openStudy(k)})
  $('topic').textContent=study?.[5]||'Inspect the source pixels'
  $('reason').textContent=study?.[6]||'Pick any two references. Selecting an angle changes both panels when available. Choose different channels to check registration. All map values are predictions.'
  if(rows.some(r=>r.faceSheet)){
    document.body.classList.add('h3')
    $('finding').hidden=$('areas').hidden=true
    $('people').replaceChildren()
    $('set').hidden=false
    $('set').dataset.approved='false'
    $('verdict').textContent=title(s.person)+' · Facial reference'
  }else if(rows.some(row=>row.h3Study)){
    document.body.classList.add('h3')
    const turn=catalog.orla?.['h3-orbitSelected']
    if(turn?.locks&&names.some(key=>s[key]===turn.key)){
      const report=await json('data/'+turn.locks+'.json').catch(()=>null)
      const steps=report?.locks?.cases?.ten?.scores
      if(report?.studies?.orbitSelected===turn.key&&Array.isArray(steps))
        bodyReview={report:turn.locks,native:turn.key,steps}
    }
    $('finding').hidden=true
    $('areas').hidden=!faceStudy
    if(faceStudy){
      $('areas').textContent='Samples'
      $('areas').title='Mark the colour samples on both frontal photographs'
    }
    $('pixels').title='One RGB pixel per display pixel. Maps stay registered to the photograph.'
    $('set').hidden=false
    $('set').dataset.approved='false'
    $('verdict').textContent=geometryChoices?'Orla · Depth and normals':rows.every(r=>r.scanPose)?'MakeHuman · capture pose':rows.some(r=>r.form)?'Orla · shape study':'Orla · H3 Image study'
    for(let i=0;i<2;i++)if(!requested.has(angles[i]))s[angles[i]]=rows[i].views[0]
  }else if(rows.some(row=>row.h3)){
    $('set').hidden=false
    $('set').dataset.approved='false'
    $('verdict').textContent='Orla · H3 Image · candidates'
    $('tabs').replaceChildren()
    const key=role=>{
      const i=rows.findIndex(r=>r.role===role)
      return i<0?set[role]?.key:s[names[i]]
    }
    for(const [text,a,b,region,native] of [
      ['Full figures','h3-description','h3-portrait','Fit'],
      ['Faces','h3-description','h3-portrait','Face'],
      ['1∶1 detail','h3-description','h3-portrait','Face',true],
      ['Guide vs A','h3-guide','h3-description','Face'],
      ['Guide vs B','h3-guide','h3-portrait','Face'],
      ['Hands','h3-description','h3-portrait','Hand'],
      ['Signed vs B','signed-design','h3-portrait','Fit']
    ]){
      if(!key(a)||!key(b))continue
      const link=document.createElement('a')
      const q=new URLSearchParams({person:s.person,a:key(a),b:key(b),region})
      if(native)q.set('native','1')
      link.href='?'+q
      link.textContent=text
      $('tabs').append(link)
    }
    $('topic').textContent='What changes when the portrait is added?'
    $('reason').textContent='Both use the signed body panel and the same seed. A describes the face in words. B adds the portrait and its instructions. B comes closer on eye colour and freckles, but both have sharply arched brows and unusually even skin. Compare the eyelids and smile against the guide. Eyes marked by hand. Colour only, no geometry checks yet.'
  }else if(design){
    $('set').hidden=false
    $('verdict').textContent=title(s.person)+' · Signed design'
    $('tabs').replaceChildren()
    const original=document.createElement('a')
    const sheet=rows[0].views.length===4
    original.href='data/'+(sheet?rows[0].inputs.files.colour+'.png':rows[0].frames.Front.images.colour)
    original.textContent=sheet?'Original sheet ↗':'Full resolution ↗'
    $('tabs').append(original)
    $('topic').textContent=sheet?'Four approved views':'One approved image'
    $('reason').textContent=sheet?'Both panels show the signed sheet. Choose an angle on each side. Check proportions in profile and use 1∶1 to see the detail available for the face.':'A shows the complete subject. B shows pixels from that same image. Select a region or use Shift while zooming one side. Hidden surfaces and finer detail remain unknown.'
  }else if(report){
    if(s.tab)showTab()
    if(names.some(k=>!Object.values(report.keys).includes(s[k]))){
      $('set').dataset.approved='false'
      $('verdict').textContent=title(s.person)+' · Mixed comparison'
    }
  }else if(!cutLabels[s.study]&&s.person==='orla'&&catalog.orla['fine-check']&&!rows.some(r=>coverageMap(r)||r.projection||r.patch||r.bodySamples||r.edges||r.ranking||r.role.startsWith('confidence-'))){
    for(const [text,href] of [
      ['Filtered slopes','/sculpt/?a=a316f22c3ea79eac02c61c665071fc105ea5db5c13d3f7ef40d9fa2277162dec&b=7162f35137a8fe1b4668343dbf042112e4d25797daffe9bca51ee9bcd6ccaf92&v=1&mode=errors&source=mask'],
      ['Known directions','/sculpt/?a=831717675b307525476b143938bd6a360328c9c0927db50fbbdd6ba1a2c6dc9c&b=bdc3350146b60c9aeef801447f5541dcc4e0088614db3d9e7aacbf510aa3f570&v=11&mode=normal&source=normal'],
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
  showSurvey()
  setupOpening()
  if(rows.some(coverageMap))$('legend').hidden=false
  if(rows.some(r=>r.tolerance))$('legend').children[2].textContent='Blue risk only'
  if(s.study==='angles'&&s.a!==s.b)throw Error('Select the same rough surface on both sides')
  showEdges()
  $('support').hidden=!rows.some(r=>r.role.startsWith('confidence-'))
  $('sync').setAttribute('aria-pressed',String(!s.free))
  $('sync').onclick=()=>{
    s.free=s.free?null:'1'
    $('sync').setAttribute('aria-pressed',String(!s.free))
    save()
  }
  const windows=rows.some(row=>row.faceSheet)?['Fit','Face','Cheek']:regions
  for(const r of windows)button($('regions'),regionName(r),()=>{
    reset(r)
    if(rows.some(row=>row.h3Study)){
      const active=channels.map((ch,i)=>regionChannel(frame(i),s.region,s[ch]))
      if(s.l!==active[0]||s.r!==active[1]){
        ;[s.l,s.r]=active
        update().catch(fail)
        return
      }
      showH3()
    }
    draw()
  })
  for(const row of rows){
    const p=document.createElement('p'),t=row.stats
    if(row.scanPose){
      p.textContent=row.h3Study+' · '+row.finding+' Standard HM08. Each camera fits independently at 92.5% height or 92% width. The diagram is for composition alone.'
      $('metrics').append(p)
      continue
    }
    if(row.form){
      p.textContent=row.h3Study+' · '+row.finding+' '
      const link=document.createElement('a')
      link.href='/sculpt/data/'+row.inputs.asset
      link.download='orla-'+row.role+'.glb'
      link.textContent='Download rough GLB'
      p.append(link)
      $('metrics').append(p)
      continue
    }
    if(row.h3Detail){
      p.textContent=row.h3Study+' · '+row.finding+' Windows without full support are omitted. Available widths in pixels · '+Object.entries(row.capacity).map(([k,n])=>k+' '+n).join(' · ')
      $('metrics').append(p)
      continue
    }
    if(row.geometryStudy?.maps){
      const f=row.frames.Front
      const detail=document.createElement('details'), summary=document.createElement('summary')
      summary.textContent=row.h3Study+' · '+f.size.join(' × ')+' photo grid'
      detail.append(summary)
      for(const [key,r] of Object.entries(row.stats)){
        const line=document.createElement('p')
        line.textContent=(key==='normal'?'Normals':'Depth')+' · '+r.visible.toLocaleString()+
          ' visible pixels · '+r.extended.toLocaleString()+' need extension at the boundary.'
        detail.append(line)
      }
      p.textContent=f.study.prompt
      detail.append(p)
      $('metrics').append(detail)
      continue
    }
    if(row.geometryStudy){
      const f=row.frames.Front, grid=row.geometryStudy.triangleGrid
      const score=grid?row.stats.triangle:row.stats.common.clear.centred
      const size=grid||row.stats.common.size
      const detail=document.createElement('details'), summary=document.createElement('summary')
      summary.textContent=row.h3Study+' · '+(100*score.within5/score.count).toFixed(1)+'% within 5° at '+size.join(' × ')
      p.textContent=score.within5.toLocaleString()+' of '+score.count.toLocaleString()+
        (grid?' interior directions agree with adjacent depth triangles.':' clear interior directions agree with depth slopes.')+
        ' These are predictions from one photograph.'
      const fields=document.createElement('p')
      fields.textContent=f.study.prompt+' Source '+f.source+' · Maps '+f.maps
      detail.append(summary,p,fields)
      $('metrics').append(detail)
      continue
    }
    if(row.h3Study){
      const div=document.createElement('div')
      p.textContent=row.h3Study+' · Seed '+row.inputs.seed+' · '+row.finding
      div.append(p)
      for(const v of row.views){
        const f=row.frames[v],details=document.createElement('details'),summary=document.createElement('summary')
        summary.textContent=f.probe?v+' · controlled inputs and provenance':
          v+' · '+f.study.sampler+' · '+f.size.join(' × ')+' · seed '+(f.study.seed??12345)+' · '+f.seconds+(f.origin?' s for sheet':' s')+' · prompt and provenance'
        details.append(summary,document.createTextNode(f.study.prompt))
        const info=document.createElement('p')
        info.textContent='Original '+f.source+' · Graph '+f.graph+' · '+(f.study.guides||Object.keys(f.guides)).join(' → ')+(f.maps?' · Fields '+f.maps:'')+
          (f.origin?' · Source '+f.origin.sheet+' · Window '+f.origin.box.join(', ')+' · '+f.origin.pixels:'')
        if(f.probe)info.textContent+=' · Probe arrays '+f.probe.fieldHash+' · Input pixels '+f.probe.inputs.join(' → ')
        details.append(info)
        div.append(details)
      }
      $('metrics').append(div)
      continue
    }
    if(row.h3){
      const div=document.createElement('div'),{prompt,seconds,seed,files}=row.inputs
      p.textContent=row.size.join(' × ')+' · '+(prompt?'Seed '+seed+' · '+seconds+' s · AI-generated':'User-supplied face guide')+' · SHA-256 '+files.colour
      div.append(p)
      if(prompt){
        const details=document.createElement('details'),summary=document.createElement('summary')
        summary.textContent='Read the '+(row.h3==='description'?'A':'B')+' prompt'
        details.append(summary,document.createTextNode(prompt))
        div.append(details)
      }
      $('metrics').append(div)
      continue
    }
    if(row.cut){
      p.textContent='Alternate colour projected on the unchanged six-view fit. A repeat requires two angles from one sheet. Gaps are estimates and new colour is generated. No pixels were blended. Colour record '+row.cut.source
      $('metrics').append(p)
      continue
    }
    if(row.tolerance){
      p.textContent='Offsets are in native pixels, rounded from projected height per camera. The ordinary 0.5% mask margin still applies. Direction and visibility remain fixed. A shift can cross the silhouette, hit another limb or pick up clothing. This test checks eligibility only. It cannot certify pigment alignment. Source '+row.tolerance.source
      $('metrics').append(p)
      continue
    }
    if(row.combinations){
      p.textContent='Visibility on the relaxed six-view fit, using all eight fitted colour cameras. Change the included colour sources to see area and redundancy. Geometry and camera errors can move a sample onto a different body part. Marked locations belong to this diagnostic grid. Surface record '+row.inputs.source
      $('metrics').append(p)
      continue
    }
    if(row.ranking){
      p.textContent='Registered by pupil line for the score. Images displayed at matched eye spacing without warping. Correlation uses filtered luminance in a central ellipse. Compare similar yaw and lighting. Each original is named in the record. Other characters are controls only. Query '+row.inputs.query
      $('metrics').append(p)
      continue
    }
    if(row.bodySamples){
      p.textContent='Supplementary measurement on the approved rough fit. Samples are selected geometrically in two views. The 64 px square requires an additional 16 px border on every side. Scores use the original registration. RGB gap is the median mean absolute channel difference. Fixed geometry, camera and lighting errors all contribute. Mesh '+row.bodySamples.mesh
      $('metrics').append(p)
      continue
    }
    if(row.patch){
      p.textContent='Each 184 × 184 comparison window is sampled at 512 pixels between pupils. Band views show amplified grey differences, clipped for display. Finest residual subtracts a 0.8 px Gaussian blur. Its score uses the 60% of the front window with the least middle-band energy. Full head key '+row.patch.head
      $('metrics').append(p)
      continue
    }
    if(row.projection){
      p.textContent='The original and reprojected masks share a 600 px grid. The median head centre comes from rows 3–8% down the reference. Keep yaw and scale fixed. Begin scoring at 16%. The same image supplies framing, so this is a partial holdback. Report '+row.projection.report
      $('metrics').append(p)
      continue
    }
    if(row.survey){
      p.textContent=(['survey-inlay','survey-hip'].includes(row.role)?'Painted trial · new field predictions. ':row.survey.report?'Selected fields · '+row.survey.normals+'. ':'Depth-derived slopes. ')+'Diagnostic projected from the reloaded six-view fit. Exclude the upper 14% of height, blue material and borders. Check one centroid per triangle, reject occluded or grazing samples beyond 70°. Geometry and registration are approximate. Original colour SHA-256 '+row.inputs.files.colour
      $('metrics').append(p)
      continue
    }
    const a=Object.hasOwn(t,'spread')?'Height spread '+pct(t.spread)+' · Front / reflected rear '+pct(t.facing)+' · Mirrored profiles '+pct(t.sides)+'. *Projection is the maximum forward extent between 24 and 33.5% down the body measured from the front contour at 38%, scaled by design height. Pose, perspective and abdomen shape all affect it.':'Face comparisons centre on detected pupils where available. Poses and scale can drift.'
    const source=row.inputs.normalSource?' Normal map calculated from depth · '+row.inputs.normalSource+'.':''
    p.textContent=row.size.join(' × ')+' original · '+a+source+' Source SHA-256 '+row.inputs.files.colour
    $('metrics').append(p)
  }
  document.querySelector('main').hidden=false
  panels=[0,1].map(setup)
  $('areas').onclick=()=>{s.areas=s.areas?null:'1';draw()}
  $('pixels').onclick=()=>{s.native=s.native?null:1;s.z=s.Z=1;draw()}
  $('follow').onclick=()=>{s.follow=s.follow?null:1;reset(s.region);draw()}
  $('reset').onclick=()=>{reset();clear();draw()}
  $('mark').onclick=()=>markMode(!mark)
  $('clear').onclick=()=>{clear();draw()}
  $('annotation').hidden=!s.on
  for(const k of ['note','cause']){
    $(k).value=s[k]||''
    $(k).oninput=()=>{s[k]=$(k).value;save()}
  }
  $('copy').onclick=copy
  window.addEventListener('resize',draw)
  await update()
  document.body.dataset.ready='true'
}
start().catch(fail)

// A report ID fixes every photograph, camera, mesh and score on this page.
// Following a comparison opens the existing native or sculpt inspector.
async function showOrbit(current){
  menu(current)
  $('copy').onclick=copy
  const report=await json('data/'+s.orbit+'.json')
  if(report.schema!==1||report.subject!=='orla'||report.status!=='development')throw Error('Unknown view study')
  const {studies,contract,cameras,order,alternative,aliases}=report
  const [native,choices,checks]=await Promise.all(['orbitSelected','orbitSubset','orbitChecks']
    .map(k=>json('data/'+studies[k]+'.json')))
  const details=report.ground?await json('data/'+studies.orbitSelectedDetail+'.json'):null
  const n=contract.selected,selected=order.detail[n],all=order.detail[10],source=choices.selection
  if(cameras.length!==10||cameras.some((v,i)=>native.frames[v.name]?.job!==v.job||
     source.names[i]!==v.name||order.locked[i]?.view!==v.name)||source.build!==selected.build)
    throw Error('This review contains mismatched captures')
  const root=$('orbit')
  root.hidden=false
  const put=(parent,tag,content,cls)=>{
    const node=document.createElement(tag)
    if(content!=null)node.textContent=content
    if(cls)node.className=cls
    parent.append(node)
    return node
  }
  const link=(box,label,href)=>{
    const a=put(box,'a',label)
    a.href=href
    return a
  }
  const sculpt=(a,b,v=0,more={})=>'/sculpt/?'+new URLSearchParams({a:a.build||a,b:b.build||b,v,...more})
  const compare=(k,u,v=u,l='colour',r='colour',extra={})=>url({
    person:'orla',a:studies[k],b:studies[k],u,v,l,r,free:u!==v?1:null,...extra
  })
  const num=q=>q.toLocaleString('en-US')
  const rates=contract.spend
  const minutes=items=>items.reduce((sum,c)=>sum+c.seconds[0]+c.seconds[1],0)/60
  const span=items=>{const m=minutes(items);return m.toFixed(1)+' min · $'+(m*rates.hourlyUsd/60).toFixed(2)}
  const subsets=(a,b)=>compare('orbitSubset','Front','Front','eligible','eligible',{keepA:a,keepB:b})
  const header=put(root,'div',null,'orbit-title')
  const intro=put(header,'div')
  put(intro,'p','ORLA   /   H3 IMAGE   /   DEVELOPMENT STUDY','eyebrow')
  put(intro,'h1','How many views does the body need?')
  const shortlist=report.shortlist
  if(!shortlist&&(s.window||s.fitCount))throw Error('Choose a study with regional scores')
  put(intro,'p',report.locks?
    'Three photos can close the body. The locked fit preserves an inaccurate side of the head. Compare it with the five-view joint fit before choosing.':
    shortlist?
    'Five is the smallest promising rough fit. Six improves normal agreement. All ten help assess colour. Feet and hidden surfaces remain uncertain.':
    'Use six for the first shape fit. Keep ten for visibility and colour checks. A closed fit still moves the front, and the wrist and toe shapes need work.')
  const action=put(header,'nav')
  if(s.lock&&!report.locks)throw Error('This report predates connected locks')
  if(report.locks){
    const {locks}=report
    const direct=link(action,'Review sculpt steps ↗','#')
    const panel=put(root,'div',null,'orbit-split lock-study')
    const left=put(panel,'div',null,'orbit-panel')
    const table=put(left,'table')
    put(table,'caption','Four unused photos · final surfaces')
    const title=put(put(table,'thead'),'tr')
    for(const text of ['Fit order','Outline','Depth','Normals'])put(title,'th',text)
    const rows=put(table,'tbody')
    const buttons=[]
    for(const id of Object.keys(lockCounts)){
      const trial=locks.cases[id]
      const {final}=lockStep(locks,id,lockCounts[id])
      const row=put(rows,'tr')
      const select=button(put(row,'td'),trial.trial.title,()=>{
        s.lock=id;s.shot=lockCounts[id];save();draw()
      })
      buttons.push({id,row,select})
      for(const q of final.average)put(row,'td',pct(q))
    }
    const joint=put(rows,'tr',null,'joint')
    put(joint,'td','Five · joint')
    for(const q of locks.joint.score.average)put(joint,'td',pct(q))
    put(left,'p','The first six runs start with a single front. Landmark runs set head depth before the first lock. The joint fit can change earlier views.')
    put(left,'p','Outline overlap, then depth within 20 mm and normals within 25°. All four checks share the generator. Their depths are predictions.')
    const right=put(panel,'div',null,'orbit-panel')
    right.setAttribute('aria-live','polite')
    function draw(){
      const id=s.lock||'five',count=lockCounts[id],step=s.shot||Math.min(3,count)
      const trial=locks.cases[id]
      const {here,earlier,proof,share,final}=lockStep(locks,id,step)
      const target=cameras.find(c=>c.name===here.view)
      if(!target||target.job!==trial.trial.order[step-1])throw Error('Wrong photograph for lock')
      for(const item of buttons){
        item.select.setAttribute('aria-pressed',String(item.id===id))
        item.row.classList.toggle('picked',item.id===id)
      }
      right.replaceChildren()
      const pick=put(right,'div',null,'lock-pick')
      const img=put(pick,'img')
      img.src='data/'+native.frames[here.view].thumb
      img.alt=here.view+' capture'
      const focus=put(pick,'div')
      put(focus,'p',trial.trial.title.toUpperCase()+'   /   '+span(trial.scores.map(v=>cameras.find(c=>c.name===v.view)))+' for accepted images','eyebrow')
      put(focus,'h2',step+' of '+count+' · '+here.view+' · '+(step===count?'Closed shell':step===1?'Hollow front':'Open surface'))
      const steps=put(focus,'div',null,'lock-buttons')
      trial.scores.forEach((v,i)=>button(steps,v.view,()=>{
        s.lock=id;s.shot=i+1;save();draw()
        right.querySelector('.lock-buttons button[aria-pressed=true]').focus({preventScroll:true})
      },i+1===step))
      const roles=trial.trial.calibrate.map(i=>trial.scores[i].view)
      put(focus,'p',roles.length?'Before the first lock, '+roles.join(', ')+' supply nose and eye positions. Head shift '+(trial.scores[0].shift*1000).toFixed(1)+' mm.':'The first surface uses only Front. The next camera can change the unseen surface.')
      const stats=put(right,'section')
      put(stats,'h2',pct(share)+' of final area committed')
      put(stats,'p','Current image · '+pct(here.incoming[0])+' outline'+(step>1?' (limit '+pct(here.ceiling)+')':'')+' · '+pct(here.incoming[1])+' depth · '+pct(here.incoming[2])+' normals')
      put(stats,'p',step>1?num(proof.stable)+' earlier visible vertex normals unchanged. All earlier ray hits, depths and misses match on both grids.':'An open sheet with one connected surface. Change the viewing angle to look inside.','high')
      put(stats,'p','Area includes inferred patches. It does not measure observed skin or reconstruction accuracy.')
      const links=put(stats,'nav')
      direct.href='/sculpt/?'+new URLSearchParams({walk:s.orbit,run:id,step,v:step-1})
      $('backToSculpt').href=direct.href
      link(links,step>1?'Before & after ↗':'Inspect the front ↗',direct.href+(step>1?'&before=1':''))
      link(links,'First vs last ↗',sculpt(trial.scores[0],final,0))
      link(links,'Depth & normals ↗',compare('orbitSelected',here.view,here.view,'depth','normal'))
      const detail=put(right,'section')
      put(detail,'h2','Check the closed shape against the joint fit')
      const reg=trial.regions.regions
      put(detail,'p','Normal agreement in unused photos · face '+pct(reg.face.average[2])+' · hands '+pct(reg.hands.average[2])+' · feet '+pct(reg.feet.average[2]))
      const matched=put(detail,'nav')
      for(const [name,v,zoom] of [['Body',0,{}],['Head',2,{z:5.1,y:-.39}],['Hands',0,{z:3,x:.2,y:.04}],['Feet',3,{z:5,y:.41}]])
        link(matched,name+' ↗',sculpt(locks.joint.alias,trial.alias,v,zoom))
      const other=id==='three'?'seven':'three'
      link(matched,'vs '+other+' locked ↗',sculpt(locks.cases[other].alias,trial.alias,2))
    }
    draw()
    put(root,'h2','Joint surface controls')
    put(root,'p','These fits recompute the shape from several views together. Use them to see where locking an early prediction costs detail.')
  }
  const openSculpt=link(action,'Open the sculpt ↗',sculpt(order.closed[n],selected))
  link(action,'Original photos ↗',compare('orbitSelected','Front','L 45'))
  if(shortlist){
    const {trials,held,focus}=shortlist
    const options=[4,5,6,10]
    const windows={body:'Whole body',face:'Face',hands:'Hands',feet:'Feet'}
    const alias=count=>shortlist.aliases[count+' views · Guarded']
    if(options.some(count=>!trials[count]?.fits?.head||!held[count]?.regions||!alias(count)))
      throw Error('Incomplete camera comparison')
    const experiment=put(root,'div',null,'orbit-split shortlist')
    const panel=put(experiment,'div',null,'orbit-panel')
    const heading=put(panel,'div',null,'orbit-switch')
    const scoreTable=put(panel,'table')
    const caption=put(scoreTable,'caption')
    const columns=put(put(scoreTable,'thead'),'tr')
    for(const name of ['Views','Outline','Depth','Normals','Check'])put(columns,'th',name)
    const body=put(scoreTable,'tbody')
    const description=put(panel,'p')
    const footScores=put(panel,'section')
    footScores.hidden=true
    const inspect=put(experiment,'div',null,'orbit-panel')
    inspect.setAttribute('aria-live','polite')
    const section=(title,body)=>{
      const box=put(inspect,'section')
      put(box,'h2',title)
      put(box,'p',body)
      return put(box,'nav')
    }
    const explain={
      body:'All four extra photos were left out of fitting. Scores show silhouette overlap, then agreement within 20 mm and 25°. These are predictions on the same fictional person.',
      face:'The central face uses the front photo at a finer scale. A clearer eyelid in front can still disagree with another plane of the face.',
      hands:'The front controls finger gaps. Reverse normals come from a registered crop. Hands can overlap the thigh. Thickness and the wrist join are estimated.',
      feet:'Each window covers the ankle, heel and toes. One foot can hide the other. The toes and the underside have the weakest support.'
    }
    const controls=[]
    for(const [key,name] of Object.entries(windows)){
      const b=button(heading,name,()=>{s.window=key;save();drawFinalists()})
      controls.push([key,b])
    }
    function drawFinalists(){
      const count=s.fitCount||focus,region=s.window||'body'
      const local=region==='feet'?footStudy(report,count):null
      footScores.hidden=!local
      footScores.replaceChildren()
      const {fits,health}=trials[count]
      const branch=count<6?shortlist.short:order
      const names=branch.locked.slice(0,count).map(o=>o.view)
      const active=names.map(name=>cameras.find(v=>v.name===name))
      const mask=names.reduce((acc,name)=>acc|(1<<source.names.indexOf(name)),0)
      const near={face:{z:6,x:.003,y:-.393},hands:{z:6,x:.33,y:.03},feet:{z:4,y:.374},body:{}}
      const v=region==='hands'?2:0
      openSculpt.href=sculpt(fits.guarded,fits.head,v,near[region])
      openSculpt.textContent='Inspect '+count+' views ↗'
      for(const [k,b] of controls)b.setAttribute('aria-pressed',String(region===k))
      caption.textContent=windows[region]+' on four unused photographs'
      const values=options.map(k=>region==='body'?trials[k].fits.head.average:held[k].regions[region].average)
      const best=[0,1,2].map(j=>Math.max(...values.map(r=>r[j])))
      body.replaceChildren()
      options.forEach((value,i)=>{
        const row=put(body,'tr',null,value===count?'picked':'')
        const b=button(put(row,'td'),value,()=>{s.fitCount=value;save();drawFinalists()},value===count)
        b.title='Inspect '+value+' views'
        values[i].forEach((q,j)=>put(row,'td',pct(q),q===best[j]?'high':''))
        const other=value===count?(count===5?6:5):count
        const zoom={body:{},hands:{z:3,x:.2,y:.04},feet:{z:4,y:.38},face:{z:5,y:-.393}}
        link(put(row,'td'),'vs '+other+' ↗',sculpt(alias(value),alias(other),0,zoom[region]))
      })
      description.textContent=explain[region]
      inspect.replaceChildren()
      const pick=section(count+' views  ·  '+span(active)+' on successful captures',names.join(' → '))
      link(pick,'Hollow vs closed ↗',sculpt(branch.locked[count-1],fits.head,v,near[region]))
      link(pick,'Compare colour coverage ↗',subsets(mask,1023))
      link(pick,'Support ↗',sculpt(fits.guarded,fits.head,v,{...near[region],mode:'support'}))
      if(report.ground&&region!=='feet')link(pick,'Foot cameras ↗',
        url({orbit:s.orbit,fitCount:count===6?6:5,window:'feet',step:s.step}))
      if(report.ground&&region==='feet'&&!local){
        const zoom=section('Foot camera experiment','Five and six reached the local camera comparison.')
        for(const n of [5,6])link(zoom,n+' views ↗',url({orbit:s.orbit,fitCount:n,window:'feet',step:s.step}))
      }
      if(local){
        const {steps,trials,failed,scores,parallel,lens}=local
        const titles={original:'Original',fine:'New lens',toes:'Toe normals',tips:'Edge only'}
        const comparison=put(footScores,'table',null,'foot-scores')
        put(comparison,'caption',count+' views · Same perspective cameras on four unused photos')
        const line=put(put(comparison,'thead'),'tr')
        for(const head of ['Fit','Outline','Depth','Local¹','Normals'])put(line,'th',head)
        const items=put(comparison,'tbody')
        const footLink=(a,b,index,detail)=>sculpt(trials[a].alias,trials[b].alias,index,detail)
        const front={z:8,x:.065,y:.443},sole={z:4,y:.341,pitch:54}
        const left=branch.locked.findIndex(t=>t.view==='Left')
        scores.forEach(({name,rates,adjusted},i)=>{
          const item=put(items,'tr',null,name==='toes'?'picked':'')
          link(put(item,'td'),titles[name]+' ↗',footLink(scores[Math.max(0,i-1)].name,name,0,front))
          for(const value of [rates[0],rates[1],adjusted,rates[2]])put(item,'td',pct(value))
        })
        put(footScores,'p','¹ Local depth uses one offset per photo measured on the original shins. Toe pixels are excluded. The viewer shows raw depth.')
        put(footScores,'p','Median foot landmark error fell from '+parallel.toFixed(1)+' to '+lens.toFixed(1)+' mm. The toe edges still merge. The edge-only pass makes square toes underneath.')
        description.textContent='The first table uses the original body cameras. Compare the rows below within the new camera setting.'
        openSculpt.href=footLink('original','toes',left,{z:4,y:.385})
        openSculpt.textContent='Compare feet ↗'
        const nav=section('Which detail survives?','Colour shows nail edges. The local normals recover broad toe shapes. This is a separate closed estimate and the hollow front has moved.')
        link(nav,'Photo at 1:1 ↗',compare('orbitSelectedDetail','Front foot A','Front foot A','colour','nearNormal',{z:4.5,Z:4.5,y:.287,Y:.287}))
        link(nav,'Toe relief ↗',footLink('fine','toes',0,front))
        link(nav,'Profile ↗',openSculpt.href)
        link(nav,'Rejected edge ↗',footLink('toes','tips',0,sole))
        const photos=put(nav.parentNode,'div',null,'foot-samples')
        for(const [name,channel,label] of [['Front foot A','colour','Front colour'],['Front foot A','nearNormal','Predicted normals'],['Low foot A','colour','Low angle']]){
          const low=name.startsWith('Low')
          const frame=details.frames[name]
          if(!frame||frame.job!==native.frames[low?'Low':'Front'].job)throw Error('Different foot exposure')
          const sample=link(photos,'',compare('orbitSelectedDetail',name,name,'colour','nearNormal',
            low?{}:{z:4.5,Z:4.5,y:.287,Y:.287}))
          const img=put(sample,'img')
          img.src='data/'+frame.images[channel]
          img.alt=''
          put(sample,'span',label+' ↗')
        }
        const lock=section('Add the low photo?','The ankle pose changed. On the same '+count+'-view mesh, the fit moved '+num(steps[2].moved)+' vertices with two cameras locked and '+num(steps[count].moved)+' with all '+count+' locked. Every protected hit survived. The extra view had little effect on the four independent checks.')
        link(lock,'Low source ↗',compare('orbitSelectedDetail','Low foot A','Low foot A','colour','nearNormal'))
        link(lock,'Two vs all locks ↗',sculpt(steps[2].alias,steps[count].alias,0,sole))
        if(failed)link(lock,'Ridges fixed ↗',sculpt(failed[count].alias,steps[count].alias,0,sole))
        link(lock,'Original study ↗',url({orbit:report.ground.parent,window:'feet',fitCount:count}))
        return
      }
      const reverse=Object.values(health.head.reverse).reduce((a,b)=>a+b,0)
      const warnings=reverse?' Review '+num(reverse)+' reverse-facing pixels.':''
      const fixes=section('What changed during fitting?',
        'Intersecting triangle pairs fell from '+num(health.standard.pairs)+' to '+num(health.head.pairs)+'.'+warnings+
        ' Closing the surface loses '+num(fits.head.lost)+' front pixels. Median depth change is '+fits.head.medianMm.toFixed(1)+' mm.')
      link(fixes,'Intersections ↗',sculpt(fits.standard,fits.guarded,0,{z:4,y:.374}))
      link(fixes,'Rear hand ↗',sculpt(fits.guarded,fits.hand,2,near.hands))
      link(fixes,'Eyelids ↗',sculpt(fits.hand,fits.head,0,near.face))
      if(fits.smooth)link(fixes,'Smoothing alone ↗',sculpt(fits.smooth,fits.hand,2,near.hands))
      const choice=section('Why these cameras?',
        'We screened '+num(shortlist.survey.count)+' combinations on a 12 mm grid. The three-view mesh had extra holes. A second front oblique helped the feet. Five drops the right profile. Six and ten use the original order.')
      link(choice,'3 vs 5 ↗',sculpt(shortlist.short.closed[3],shortlist.short.closed[5],1))
      link(choice,'First two steps ↗',sculpt(shortlist.short.locked[0],shortlist.short.locked[1],1))
      link(choice,'Original study ↗',url({orbit:shortlist.parent}))
    }
    drawFinalists()
    put(root,'h2','Original ten-step sequence')
    put(root,'p','Select a camera to inspect its contribution and verify the earlier views. These steps precede the local corrections above.')
  }
  const strip=put(root,'div',null,'orbit-strip')
  const visit=step=>{s.step=step;save();updateStep()}
  const buttons=cameras.map((c,i)=>{
    const b=button(strip,'',()=>visit(i+1))
    b.title='Step '+(i+1)+' · '+c.name+' · '+(c.warnings.join(' · ')||'Inspect original')
    const img=put(b,'img')
    img.alt=''
    img.src='data/'+native.frames[c.name].thumb
    put(b,'span',(i+1)+' '+c.name)
    b.dataset.role=i<n?'fit':'extra'
    return b
  })
  const overview=put(root,'div',null,'orbit-focus')
  overview.setAttribute('aria-live','polite')
  const parts=put(root,'div',null,'orbit-split')
  const cost=put(parts,'div',null,'orbit-panel')
  const picked=put(parts,'div',null,'orbit-panel')
  const table=put(cost,'table',null,'original-scores')
  put(table,'caption','Four unused photographs')
  const heading=put(put(table,'thead'),'tr')
  for(const name of ['Views','Outline','Depth','Normals','Fit'])put(heading,'th',name)
  const rows=put(table,'tbody')
  const best=[0,1,2].map(j=>Math.max(...Object.values(order.closed).map(c=>c.average[j])))
  const selectors=[]
  for(const [number,item] of Object.entries(order.closed)){
    const row=put(rows,'tr')
    const b=button(put(row,'td'),number,()=>visit(+number))
    selectors.push([+number,b,row])
    item.average.forEach((v,j)=>put(row,'td',pct(v),v===best[j]?'high':''))
    const other=+number===n?10:n
    link(put(row,'td'),'vs '+other+' ↗',sculpt(item,order.closed[other],10,{mode:'errors',source:'mask'}))
  }
  put(cost,'p','Each row closes the same 6 mm grid after the indicated step. Columns show mean silhouette overlap and agreement within 20 mm or 25°. All four checks share the generator and character. They cannot establish real-world accuracy.')
  function updateStep(){
    const step=s.step||n,i=step-1,c=cameras[i],item=order.locked[i]
    buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(j===i)))
    for(const [value,b,row] of selectors){
      b.setAttribute('aria-pressed',String(value===step))
      row.classList.toggle('picked',value===step)
    }
    overview.replaceChildren()
    const info=put(overview,'div')
    put(info,'h2','Step '+step+' · '+c.name+'   /   '+(step<=n?'Shape fit':'Additional observation'))
    const angle=p=>p.map(x=>+x.toFixed(1)+'°').join(' / ')
    put(info,'p','Yaw and pitch   ·   requested '+angle(c.target)+'   ·   fitted '+angle(c.angle))
    put(info,'p',c.warnings.join('  ·  ')||'Check the original at native resolution.','warn')
    const stat=put(overview,'div')
    put(stat,'h2',pct(item.incoming[0])+' incoming outline')
    put(stat,'p',i?num(item.added)+' new hits · '+num(item.components)+' open pieces':
      num(order.verified.occupied)+' samples · one hollow sheet')
    put(stat,'p',i?'Earlier cameras unchanged at 1× and 2×':'Verified on reloaded geometry','high')
    const menu=put(overview,'nav')
    link(menu,'Depth & normals ↗',compare('orbitSelected',c.name,c.name,'depth','normal'))
    link(menu,'Blue edges ↗',compare('orbitSelected',c.name,c.name,'nearDepth','nearNormal',{region:'Torso'}))
    if(i)link(menu,'Incoming view ↗',sculpt(order.locked[i-1],item,i))
    const lock=Math.min(i,8)
    link(menu,i===9?'Prior lock ↗':'Inspect lock ↗',sculpt(order.locked[lock],order.locked[9],lock,{mode:'errors',source:'mask'}))
    link(menu,'Colour ↗',compare('orbitSelected','Front',c.name))
    if(order.closed[step])link(menu,'Open vs closed ↗',sculpt(item,order.closed[step],i))
  }
  updateStep()
  const group=(title,body,items)=>{
    const part=put(picked,'section')
    put(part,'h2',title)
    put(part,'p',body)
    const nav=put(part,'nav')
    for(const [name,target] of items)link(nav,name+' ↗',target)
  }
  const metrics=item=>item.average.map(pct).join(' / ')
  const v=order.verified
  group('What stayed locked?',num(v.rays)+' rays were checked across ten exported stages. The hollow sequence preserves the first hit and every empty ray. Its final stage has '+num(order.locked[9].components)+' separate pieces. The detailed six-view closure loses '+num(selected.lost)+' front hits and shifts shared depths by a median '+selected.medianMm.toFixed(1)+' mm.',[
    ['Hollow front',sculpt(order.locked[0],order.locked[9])],
    ['L 45 second',sculpt(alternative.locked[0],alternative.locked[1],1)],
    ['Conflicts',compare('orbitConflicts','Front','Front','conflict6','conflict10')]])
  group('Does more detail help?','With local hands, face and feet, six views score '+metrics(selected)+' for outline, depth and normals. Ten score '+metrics(all)+'. The front controls finger separation. Back thickness and wrist joins are estimates.',[
    ['6 vs 10',sculpt(selected,all,10,{mode:'errors',source:'mask'})],
    ['Face',sculpt(order.closed[n],selected,0,{z:6,x:.003,y:-.393})],
    ['Fingers',sculpt(order.closed[n],selected,0,{z:7,x:-.343,y:.039})],
    ['Feet',sculpt(order.closed[n],selected,4,{z:4,x:.03,y:.4})],
    ['Support',sculpt(selected,all,2,{mode:'support'})],
    ['Order',sculpt(aliases['Obliques first'],aliases['Profiles first'])]])
  const k=(1<<n)-1,coverage=source.area.Body,site=checks.views.includes('Waist')?'Waist':checks.views[0]
  group('Which views contribute colour?','The first six cover up to '+pct(coverage[k][2])+' of this surface. All ten reach '+pct(coverage[1023][2])+' and repeat '+pct(coverage[1023][3])+' in multiple cameras. Blue areas are excluded across all views. Fine marks can move between photos.',[
    ['First six vs ten',subsets(k,1023)],['Best six for colour',subsets(k,source.best[n].colour.mask)],
    ['Skin on unused views',compare('orbitChecks',site,site,'fine','obliqueFine')],
    ['Hand fields',compare('orbitSelectedDetail','Front hand','Rear hand','nearNormal','nearNormal')],
    ['Follow hand',compare('orbitSelected','Front','Rear','colour','colour',{region:'Hand',follow:1})]])
  const time=put(root,'div',null,'orbit-cost')
  put(time,'strong','GPU time on saved successes')
  put(time,'span','Six · '+span(cameras.slice(0,n)))
  put(time,'span','Ten · '+span(cameras))
  put(time,'span','All rentals · $'+rates.totalUsd.toFixed(2)+' of $'+rates.limitUsd)
  put(time,'p','Estimates at $'+rates.hourlyUsd+'/hour cover generation and first map predictions for each selected photo. Setup, rejected views, review time and supplementary predictions are included only in the rental total. Offline replay makes zero AI calls.')
  document.title='Orla · View count — Thrum'
  document.body.dataset.ready='true'
  save()
}
