import {cameraRole,clamp,viewport} from './state.js'
import {scene,legends} from './scene.js'
import {diagnostic,originalMap,comparison,paintNormal,pairedReading,jointWindow,probe,sampleIndex,nativePoint,inputPoint,bodyOrigin,changeAt,fingerSample,bankAt,sectionGrid,sectionSamples,sectionRelief} from './overlay.js'
import {pages,pageLabel,digest,workflow,checkRecord,contourCuts,nativeFrame,qualityRecord,detailScore,parseWalk,walkURL,prediction,crops,cropRecord,cropPlacement,
  fitView,pickStep,pickCamera,changePage,zoomAt,focusTargets,followRegion,frontRegions,frameRegion,referenceView,inputLayer,firstStep,traceCamera,selectedMap,probeView,coverView,studyView,frontStops,shownStop} from './walk.js'

const $=id=>document.getElementById(id)
const data=file=>'data/'+file
const originals=file=>'/references/data/'+file
const cleanName=s=>s[0].toUpperCase()+s.slice(1)
const number=n=>n.toLocaleString('en')
const percent=n=>(100*n).toFixed(1)+'%'
const pending=new Map()
async function manifest(path){
  if(!pending.has(path))pending.set(path,(async()=>{
    const r=await fetch(path)
    if(!r.ok)throw Error('Missing or changed review record '+path)
    return r.json()
  })())
  return pending.get(path)
}
const paths={
  link:'M9 15l6-6 M10 6l1-1 2-2a5.65 5.65 0 0 1 8 8l-3 3 M14 18l-3 3a5.65 5.65 0 0 1-8-8l3-3',
  pin:'M19 10c0 5-7 12-7 12S5 15 5 10a7 7 0 1 1 14 0 M15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  left:'M15 5l-7 7 7 7',right:'M9 5l7 7-7 7',down:'M6 9l6 6 6-6',close:'M6 6l12 12M6 18L18 6',
  plus:'M5 12h14M12 5v14',minus:'M5 12h14',more:'M5 12h.2M12 12h.2M19 12h.2',
  camera:'M3 7h4l2-3h6l2 3h4v13H3z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
  focus:'M9 3H3v6m12-6h6v6M3 15v6h6m12-6v6h-6 M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  expand:'M10 5H5v5M14 5h5v5M5 14v5h5M19 14v5h-5M9 12h6',
  info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 16v-5M12 7.5h.01',
  light:'M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12l1 1M5 19l1-1M18 6l1-1',
  changes:'M12 3l9 5-9 5-9-5z M3 12l9 5 9-5M3 16l9 5 9-5',
  help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 4.6 2.5c-1 .6-1.6 1-1.6 2.2M12 17h.01',
  tick:'M5 12l5 5L20 6',
}
function el(parent,tag,value,cls){
  const element=document.createElement(tag)
  if(value!=null)element.textContent=value
  if(cls)element.className=cls
  parent.append(element)
  return element
}
function icon(node,name){
  const ns='http://www.w3.org/2000/svg'
  const svg=document.createElementNS(ns,'svg')
  svg.setAttribute('viewBox','0 0 24 24')
  svg.setAttribute('aria-hidden','true')
  const path=document.createElementNS(ns,'path')
  path.setAttribute('d',paths[name])
  if(name==='more')path.setAttribute('stroke-width','4')
  svg.append(path)
  node.prepend(svg)
}
function button(parent,label,click){
  const b=el(parent,'button',label)
  b.onclick=click
  return b
}
function link(parent,label,url){
  const a=el(parent,'a',label)
  a.href=url
  return a
}
function active(b,value){b.setAttribute('aria-pressed',String(value))}
function caption(b,label){
  b.replaceChildren()
  if(b.dataset.icon)icon(b,b.dataset.icon)
  if(label)el(b,'span',label)
}
function initIcons(root){
  for(const node of root.querySelectorAll('[data-icon]'))caption(node,node.textContent)
}
function thumbnail(b,src,label){
  const img=el(b,'img')
  img.src=src
  img.alt=''
  img.draggable=false
  el(b,'span',label)
}
function dismiss(dialog){
  dialog.onclick=e=>{
    if(e.target===dialog){
      const o=dialog.getBoundingClientRect()
      if(e.clientX<o.left||e.clientX>o.right||e.clientY<o.top||e.clientY>o.bottom)dialog.close()
    }
  }
}

export function header(projects,loadArchive){
  initIcons(document.querySelector('header'))
  initIcons($('library'))
  dismiss($('library'))
  $('project').onclick=()=>$('library').showModal()
  $('projects').hidden=!projects.length
  for(const {name,report,front} of projects){
    if(!digest(report))throw Error('Invalid project pin')
    if(front){
      if(!digest(front.report)||!/^[a-z][a-z0-9-]*$/.test(front.run))throw Error('Invalid front pin')
      const row=el($('projects'),'section')
      el(row,'strong',cleanName(name)+' · Front study')
      const links=el(row,'nav'),base='?walk='+front.report+'&run='+front.run
      link(links,'References',base+'&page=inputs')
      link(links,'Sculpt',base)
      const versus=front.compare||'previous'
      if(!/^[a-z][a-z0-9-]*$/.test(versus)||versus===front.run)throw Error('Invalid front control')
      link(links,'Compare',base+'&before=1&versus='+versus)
    }
    const row=el($('projects'),'section')
    el(row,'strong',cleanName(name)+' · Full body')
    const links=el(row,'nav')
    for(const page of pages)link(links,pageLabel[page],'?walk='+report+'&page='+page)
  }
  $('archive').ontoggle=()=>{
    if($('archive').open&&!$('subjects').children.length){
      $('subjects').textContent='Loading the archive…'
      loadArchive()
    }
  }
  clipboard($('copy'))
}
function clipboard(b){
  let timer
  b.onclick=async()=>{
    const url=location.href
    try{
      await navigator.clipboard.writeText(url)
      b.dataset.icon='tick'
      caption(b,'Copied')
      clearTimeout(timer)
      timer=setTimeout(()=>{b.dataset.icon='link';caption(b,'Copy link')},1500)
    }catch{window.prompt('Copy this link',url)}
  }
}
export function archiveChoices(catalog,subject,findings){
  const root=$('subjects')
  root.replaceChildren()
  const labels={direct:'First fit',blend:'Colour test',sequence:'View locks',checks:'Unused photos',
    sweep:'Level views',final:'Full turn',volume:'Depth test'}
  const subjects=new Map()
  for(const row of catalog){
    if(!subjects.has(row.subject))subjects.set(row.subject,row)
  }
  const sorted=[...subjects.values()].sort((a,b)=>
    a.task.localeCompare(b.task,undefined,{numeric:true})||a.title.localeCompare(b.title))
  const sections=new Map()
  const duplicates=new Set()
  const seen=new Set()
  for(const row of sorted){
    if(seen.has(row.title))duplicates.add(row.title)
    seen.add(row.title)
  }
  for(const row of sorted){
    const group=row.task.split('.')[0]
    if(!sections.has(group)){
      const box=el(root,'section')
      el(box,'strong',({1:'Sculpt studies',2:'Reference studies',3:'Body experiments'})[group]||'Phase '+group)
      sections.set(group,box)
    }
    const study=row.subject.replace(/^orla-h3-/,'')
    const label=study===row.subject?row.title:labels[study]||cleanName(study)
    const suffix=study===row.subject&&duplicates.has(row.title)?' · '+row.subject.split('-').slice(1).join(' '):''
    const tab=link(sections.get(group),label+suffix,'?subject='+encodeURIComponent(row.subject))
    tab.dataset.search=(row.task+' '+row.subject+' '+row.title+' '+label).toLowerCase()
    if(row.subject===subject)tab.setAttribute('aria-current','page')
  }
  const empty=el(root,'p','No studies match this filter.')
  const search=$('searchStudies')
  search.oninput=()=>{
    const words=search.value.toLowerCase().trim().split(/\s+/)
    for(const box of sections.values()){
      for(const row of box.querySelectorAll('a'))row.hidden=!words.every(w=>row.dataset.search.includes(w))
      box.hidden=!box.querySelector('a:not([hidden])')
    }
    empty.hidden=[...sections.values()].some(e=>!e.hidden)
  }
  search.oninput()
  if(findings){
    const a=$('library').querySelector('[href="?guide=1"]')
    a.onclick=e=>{e.preventDefault();$('library').close();findings()}
  }
}

// Old comparison links still open on the original camera and crop.
// If a check camera is part of the working sequence, offer a way back.
export async function connectLegacy(projects,record,view){
  const project=projects.find(p=>record.subject.startsWith(p.name+'-h3-'))
  if(!project)return
  const a=$('backToWork')
  a.href='?walk='+project.report
  a.hidden=false
  const report=await manifest(originals(project.report+'.json'))
  const flow=workflow(report)
  const i=flow.stages.findIndex(x=>x.build===view.b)
  const stage=flow.stages[i<0?flow.count-1:i]
  const ref=await manifest(data(stage.build+'.json'))
  const source=record.frames[view.v]
  const v=ref.frames.findIndex(f=>f.job&&f.job===source.job&&record.inputs?.[f.job]===ref.inputs[f.job])
  if(v<0)return
  const page=v>=flow.count?'checks':'sculpt'
  const next={...view,walk:project.report,run:flow.run,step:stage.index,v,page,
    pin:page==='sculpt'&&v!==stage.index-1,field:'depth'}
  for(const k of ['a','b','guide'])delete next[k]
  if(i<0)for(const k of ['mx','my','cause','note'])delete next[k]
  a.href=walkURL(next)
}

export async function workspace(query,fail,qualityPin,projects=[]){
  const key=query.get('walk')
  if(!digest(key))throw Error('Missing published review')
  const report=await manifest(originals(key+'.json'))
  let flow=workflow(report,query.get('run')||report.front?.choice||'ten')
  const front=flow.front
  const studies=projects.find(p=>p.name===report.subject&&p.front?.studies?.some(o=>o.report===key))?.front.studies
  const topic=studies?.find(o=>o.report===key)
  const trial=()=>front?.methods[flow.run]
  let packageKey=front?trial().quality:qualityPin?.report===key&&qualityPin?.run===flow.run?qualityPin.quality:''
  const detailBank=report.studies.orbitSelectedDetail
  const {count}=flow
  let stages=flow.stages
  const get=async index=>manifest(data(stages[index-1].build+'.json'))
  const [first,turn,audit]=await Promise.all([get(1),manifest(originals(flow.native+'.json')),
    digest(flow.checks)?manifest(originals(flow.checks+'.json')):null])
  checkRecord(flow,1,first)
  const angles=name=>{
    const target=first.frames.find(f=>f.name===name)?.target
    const short=name.replace(/^Check \d+ · /,'').replace(/^([LR]) (45|135)$/,'$1 $2°')
    if(!['High','Low'].includes(short)||!target)return short
    return short+(Math.abs(target[0])>90?' rear':Math.abs(target[0])<90?' front':' side')
  }
  const longName=name=>angles(name).replace(/^L /,'Left ').replace(/^R /,'Right ')
  const checks=first.sequence.control.length
  const read=p=>parseWalk(p,flow,checks)
  let s=read(query),current,previous,ready=false,marking=false,serial=0
  let original='',pendingPhoto='',unavailable='',targetZoom=0,paintId=0
  const pane=$('workspace').content.cloneNode(true)
  initIcons(pane)
  document.body.append(pane)
  document.body.classList.add('working')
  const subject=cleanName(flow.subject)
  $('project').textContent=subject+(front?' · Front':flow.run==='ten'?'':' · Archive')
  if(front)$('desk').classList.add('singleFront')
  $('project').setAttribute('aria-label',subject+' · Review library')
  $('destinations').hidden=false
  $('markHere').hidden=false
  const figures=[...$('pair').querySelectorAll('figure')]
  const ref=$('photo'),field=$('otherImage')
  const modelDisplay=$('modelDisplay')
  const [left,right]=figures.map(f=>f.querySelector('canvas'))
  let now,prior,windowMap,quality,priorQuality,sectionLine,errors=[]
  const guides=figures.map(fig=>el(fig,'div',null,'sectionGuide'))
  for(const g of guides)g.hidden=true
  const frame=()=>first.frames[s.v]
  const source=(view=s.v)=>nativeFrame(turn,first,view,audit)
  const stage=()=>stages[s.step-1]
  const inputs=()=>s.page==='inputs'
  const sensors=front?.sensors
  const sensor=()=>inputs()&&s.sensor?selectedMap(sensors,s.sensor,s.region):null
  const leftSensor=()=>s.against?selectedMap(sensors,s.against,s.region):sensor()
  const windows=out=>[out.sensor,out.against].map(k=>sensors?.items[k]?.windows).filter(Boolean)
  const available=(out,id)=>windows(out).every(items=>Object.hasOwn(items,id))
  const options=key=>sensors.items[key]?.windows?.head.images||sensors.items[key]?.images
  const comparing=()=>sensor()&&s.peer
  const deck=()=>inputs()&&sensors
  const stops=front?.pairs?.fans?.scalp?.shift?frontStops(front):null
  const inspect=()=>stops&&!inputs()&&flow.run===front.choice
  let allTrials=false
  const priorFit=front?.sections?.prior?.choice
  const coupled=front?.choice==='hinges'
  const joint=front?.choice==='joint'
  const banks=front?.choice==='banks'&&!!front.banks
  const contacts=front?.choice==='sides'&&!!front.refinement?.contacts
  const refined=contacts||front?.choice==='bends'&&!!front.refinement
  const tracks=front?.tracks
  const focused=tracks?tracks.controls:contacts?[priorFit,front.methods.longsides?'longsides':'seams',front.choice]:refined?[priorFit,'localbend',front.choice]:banks?[priorFit,'boundedbanks',front.choice]:joint?[priorFit,'loose','fine',front.choice]:coupled?['guardedshift',priorFit,'firmspan',front.choice]:priorFit?[priorFit,'shortspan','allspan','multispan','headguard',front.choice]:
    stops?['scalp','directpull','framepull','firmer','guardedshift']:front?.overlap?['protect','continuous','separate']:
    front?.pairs?.fans?.opening?.scalp?['opening','capplanes','captaut','capturn','scalp']:
    front?.pairs?.fans?.headrange?.opening?['headrange','rimfree','rimtight','rimdepth','rimforce','opening']:
    front?.pairs?.fans?.arcs?.patch?['arcs','heights','frameguard','windows','headrange']:
    front?.pairs?.fans?.perimeter?.arcs?['perimeter','capped','shortarc','twoway','arcs']:
    front?.pairs?.fans?.web?.outline?['web','border','direct','resist','perimeter']:
    front?.pairs?.fans?.shared?.fingers?['shared','anchored','excess','force','web']:
    front?.pairs?.fans?.guarded?.broad?['inset','shorter','longer','shared','guarded']:
    front?.pairs?.fans?.inset?.broad?['inset','shorter','longer','room','broad']:
    front?.pairs?.fans?.adaptive?.chin?['adaptive','divided','unsplit','chin','inset']:
    front?.pairs?.fans?.protect?.neck?['protect','loose','firm','neck','adaptive']:
    front?.pairs?.fans?.tangent?.underarms?['tangent','shared','planes','grazing','protect']:
    front?.pairs?.fans?.tangent?.rim?['tangent','chord','radial']:
    front?.pairs?.fans?.tangent?.blend?['body','corner','linear','tangent']:null
  function frontKeys(){
    if(deck())return ['',...sensors.order]
    if(!focused||allTrials)return front.order
    return front.order.filter(name=>focused.includes(name)||name===flow.run||s.before&&name===s.versus)
  }
  const neighbour=d=>{
    if(inspect())return stops[stops.indexOf(shownStop(stops,s))+d]?.id
    const names=frontKeys()
    return names[names.indexOf(deck()?s.sensor||'':flow.run)+d]
  }
  const views={source:'Photo',depth:'Depth',normal:'Normals',slope:'Slopes',target:'Target'}
  const channel=()=>inputs()?s.field:s.before?'':s.source
  const mapVisible=()=>['depth','normal','slope'].includes(channel())
  const sourceBrowser=()=>!!sourceStages&&!!front.nativeMaps.outline&&flow.run===front.choice
  const references=()=>inputs()&&sourceBrowser()&&!sensor()
  const originalsAvailable=()=>front?.nativeMaps&&(inspect()||!!s.ref)&&mapVisible()
  const unmasked=()=>s.backdrop||s.ref==='original'
  const outline=new Image(),scoreImage=new Image()
  const blockers=[0,1].map(()=>{
    const layer=el(figures[0],'div',null,'excluded')
    layer.hidden=true
    layer.setAttribute('aria-hidden','true')
    return layer
  })
  const check=front?.nativeMaps?.inspection
  const comparingContour=()=>s.before&&s.versus==='contour'
  const contourRegion=()=>s.region==='head'?'face':check.regions[s.region]?s.region:'frame'
  const trialLabel='Photo contour trial'
  const simple=()=>!!front?.nativeMaps&&inspect()&&s.page==='sculpt'
  const canTrace=()=>!!check&&inspect()&&!s.before&&s.page==='sculpt'&&['source','depth','normal'].includes(s.source)
  const reveal=comparison(figures[0],value=>{
    if(s.split!=null){s.split=value;save()}
  })
  const traceOverlay=el(figures[0],'canvas')
  traceOverlay.hidden=true
  traceOverlay.id='edgeTrace'
  traceOverlay.setAttribute('aria-hidden','true')
  let contours
  const nativeMap=()=>originalsAvailable()&&!s.masked&&!s.feed?front.nativeMaps.items[s.crop?s.region:'frame']:null
  const raw=()=>mapVisible()&&(inputs()&&s.raw||s.crop||!!sensor()||!!nativeMap()||!!feed())
  const matchNormals=()=>raw()&&channel()==='normal'&&!s.conflict&&!sensor()&&s.feed!=='coverage'
  const checking=()=>s.page==='checks'
  const srcType=()=>inputs()?s.peer||'source':s.source
  const mode=()=>inputs()?s.field:s.mode
  const pinned=()=>s.mx!=null
  const roomForInspector=matchMedia('(min-width:1000px)')
  const docked=()=>$('inspector').matches('[open].reading')
  let readTimer,readId=0
  const orbit=()=>s.yaw||s.pitch
  const metricNames={depth:'Depth errors',normal:'Normal errors'}
  const limits={depth:['1 mm','5 mm','20 mm'],normal:['5°','10°','25°']}
  if(front?.balance){
    metricNames.both='Combined errors'
    limits.both=limits.depth.map((depth,i)=>depth+' / '+limits.normal[i])
  }
  if(front?.pairs){
    metricNames.pair='Two depths'
    limits.pair=limits.depth
    metricNames.allThree='Depths and normal'
    limits.allThree=limits.both
  }
  if(front?.pairs?.fans){
    metricNames.fan='Adjacent triangles'
    limits.fan=limits.normal
  }
  const auditFrame=()=>qualityRecord(quality,s.walk,flow,stage(),current,s.v)
  const detailSample=()=>detailScore(quality,stages[s.v],s.region)
  const alignedCrop=(view=s)=>front?.pairs?.fans?.[view.run]?.crops?.[view.region]
  function localScore(t=stage()){
    const table=front&&s.before&&t.method===(s.versus||'previous')?priorQuality:quality
    const r=table?.windows?.[t.build]?.[frame().name]?.[s.region]
    if(!r?.valid)return null
    if(s.err==='allThree'){
      const joint=errors[t.build===stage().build?1:0]?.window
      return joint?.box===r.box?joint:null
    }
    return r
  }
  const tag=view=>view===1?'Hollow front':view===count?'Closed shell':'Open surface'
  const usage=()=>front?'Trial':({Locked:'Locked',Withheld:'Check photo','Later step':'Later step',Landmarks:'Landmarks','Shape guide':'Shape guide'})[cameraRole(current,s.v)]
  const baseline=()=>!front?stages[s.step-2]:s.versus?workflow(report,s.versus).stages[0]:flow.baseline
  const baselineLabel=()=>comparingContour()?trialLabel:front?front.methods[s.versus||'previous'].label:'Step '+(s.step-1)
  function save(push=false){
    const href=walkURL(s)
    if(href!==location.search)history[push?'pushState':'replaceState'](null,'',href)
  }
  function change(out,push=true,track=true){
    if(docked()&&!out.panel)$('inspector').close()
    if(out.v!==s.v||out.page==='inputs'||!(out.yaw||out.pitch)||out.yaw!==s.yaw||out.pitch!==s.pitch)delete out.pivot
    if(out.versus==='contour'&&(out.mode==='errors'||out.run!==front?.choice))out.before=false
    if(!out.before||out.page!=='sculpt'||out.versus===out.run)delete out.versus
    if(out.panel!=='details'||out.before||out.yaw||out.pitch||out.page!=='sculpt'||out.run!==front?.choice){
      delete out.weights
      delete out.surface
    }
    if(out.mx==null)delete out.surface
    if(out.panel!=='section')delete out.cut
    else if(!out.err)Object.assign(out,{qa:'',band:2})
    if(out.page!=='inputs'||out.raw||out.sensor||out.conflict||out.run!==front?.choice)delete out.ref
    if(out.ref&&out.field==='mask')out.ref='photo'
    if(out.page!=='inputs'||out.raw||out.crop||out.field==='mask'||!out.sensor){
      delete out.sensor
      delete out.peer
      if(out.field==='slope')out.field='depth'
    }
    if(!out.peer)delete out.peer
    if(!out.against||!out.peer||out.peer==='target')delete out.against
    if(!available(out,out.region))out=followRegion(out,'head',source())
    if(out.mode!=='errors'||out.page==='inputs')out.err=''
    if(track&&out.v!==s.v&&s.region){
      out=followRegion(out,s.region,source(out.v))
      out.crop=s.crop&&out.page!=='checks'&&!!out.region
    }
    if(out.page!=='inputs'||out.field!=='normal'||!out.crop||out.region==='torso')out.conflict=false
    if(out.before||out.page!=='sculpt'||!front?.nativeMaps||out.run!==front.choice||
       !['normal','depth'].includes(out.source)){
      delete out.masked
      delete out.backdrop
    }
    if(!out.feed||out.before||out.page!=='sculpt'||!sourceStages||out.run!==front.choice||
       !['normal','depth'].includes(out.source)||out.masked||out.backdrop||out.scored||out.edge&&!sourceStages||out.aligned)
      delete out.feed
    if(out.feed&&!inputLayer(front.nativeMaps,out)){
      out.feed=defaultInput(out)
      out.crop=closeInput(out.feed)
    }
    if(out.masked)delete out.backdrop
    if(!out.scored||out.masked||out.backdrop||out.edge&&!sourceStages||out.before||out.page!=='sculpt'||
       !['normal','depth'].includes(out.source)||out.run!==front?.choice||
       !front?.nativeMaps?.items[out.crop?out.region:'frame']?.scoreMask)delete out.scored
    if(!check||out.before||out.page!=='sculpt'||out.run!==front.choice||
       !['source','depth','normal'].includes(out.source)||!sourceStages&&(out.masked||out.backdrop))delete out.edge
    if(!out.aligned||!out.crop||out.before||out.page!=='sculpt'||out.source!=='normal'||!alignedCrop(out))delete out.aligned
    if(out.split==null||out.run!==front?.choice||!originalMap(front?.nativeMaps,out))delete out.split
    if(!out.err&&out.panel!=='quality')out.band=2
    if(!out.err&&!out.panel&&!out.conflict)out.qa=''
    s=out
    save(push)
    refresh().catch(fail)
  }
  function commit(changes){change({...s,...changes})}
  function chooseMap(key){
    if(!deck()||key===undefined)return
    const images=options(key)
    commit({sensor:key,field:images?.[s.field]?s.field:key?'depth':s.field==='slope'?'depth':s.field,
      peer:images?.[s.peer]||s.against||s.peer==='target'?s.peer:'',raw:false,crop:false,conflict:false,panel:''})
  }
  function advance(key){
    if(deck())chooseMap(key)
    else if(inspect()){
      const stop=stops.find(t=>t.id===key)
      if(stop)chooseMethod(front.choice,stop.view)
    }else chooseMethod(key)
  }
  function chooseMethod(run,extra={}){
    if(!front||!front.order.includes(run))return
    flow=workflow(report,run)
    stages=flow.stages
    packageKey=trial().quality
    lastRay=null
    const out={...s,...extra,run}
    out.qa=out.err||out.panel||out.conflict?packageKey:''
    if(run==='previous')out.before=false
    else if(out.before&&out.versus===run)out.versus=s.run
    change(out)
  }
  function step(index){
    if(index>=1&&index<=count&&index!==s.step)change(pickStep(s,index))
  }
  function setCamera(v,follow=false){change(pickCamera(s,v,follow))}
  function fieldMode(k,err=''){
    if(inputs()){
      if(sensor()&&!sensor().images[k])return
      if(references()){
        if(k===s.field&&s.ref)return
        const scope=s.ref&&!s.crop?'frame':'auto'
        change(referenceView(s,front.nativeMaps.items,k,scope))
      }else commit({field:k})
      return
    }
    const updates={mode:k,changes:false,err,qa:err?s.qa||packageKey:'',panel:docked()?'details':''}
    if(k==='errors')Object.assign(updates,{yaw:0,pitch:0})
    commit(updates)
  }
  function mark(on){
    marking=on
    active($('markHere'),on)
    document.body.classList.toggle('marking',on)
    if(current&&ready)captionLine()
  }
  function target(x,local=s.crop){
    const out=fitView(s)
    if(references()&&!x){change(referenceView(out,front.nativeMaps.items,s.field));return}
    if(!x&&windows(s).length){
      change(followRegion(out,s.region,source()))
      return
    }
    if(!x){change(out);return}
    const zoomToPart=channel()==='normal'&&!inputs()&&!s.region&&!local&&alignedCrop({...out,region:x.id})
    out.crop=!!(local||zoomToPart)&&Object.hasOwn(crops,x.id)
    if(zoomToPart)out.aligned=true
    if(out.crop)out.raw=false
    change(followRegion(out,x.id,source()))
  }
  function centre(z){
    const fig=figures[0],w=fig.clientWidth,h=fig.clientHeight
    const r=viewport(s,frame(),w,h)
    change(zoomAt(s,r,w,h,w/2,h/2,z))
  }
  function pixelScale(){
    const f=figures[0],r=viewport({...s,z:1},frame(),f.clientWidth,f.clientHeight)
    return r.width
  }
  function fullWidth(image,item){
    return item?.box?image.naturalWidth*source().size[0]/item.box[2]:image.naturalWidth
  }
  function actualSize(){
    const photo=srcType()==='source'&&!s.before
    const w=comparing()?fullWidth(ref,s.peer==='target'?null:leftSensor()):photo?(source().size?.[0]||targetZoom):windowMap?
      field.naturalWidth*source().size[0]/windowMap.box[2]:feed()?.size[0]||nativeMap()?.size[0]||frame().shape[1]
    if(w>0)centre(w/pixelScale())
    else fullPhoto(true)
  }
  function fullPhoto(zoom=false){
    const sha=source().source
    if(original===sha||unavailable===sha)return
    if(pendingPhoto===sha&&!zoom)return
    pendingPhoto=sha
    const item=new Image()
    const src=originals(sha+'.png')
    $('imageInfo').textContent='Loading full photo…'
    item.onload=()=>{
      if(s.before||srcType()!=='source'||sha!==source().source||pendingPhoto!==sha)return
      if(item.naturalWidth*frame().shape[0]!==item.naturalHeight*frame().shape[1]||
          source().size&&item.naturalWidth!==source().size[0]){
        fail(Error('The original photograph has a different crop'));return
      }
      pendingPhoto=''
      original=sha
      ref.src=src
      targetZoom=item.naturalWidth
      if(zoom)centre(targetZoom/pixelScale())
      else captionLine()
    }
    item.onerror=()=>{
      if(pendingPhoto!==sha)return
      unavailable=sha
      pendingPhoto=''
      captionLine()
      $('actual').disabled=true
    }
    item.src=src
  }
  function captionLine(){
    const f=frame()
    const native=original===source().source
    const name=longName(f.name)
    const w=native?targetZoom:f.shape[1],h=native?Math.round(targetZoom*f.shape[0]/f.shape[1]):f.shape[0]
    const dim=number(w)+' × '+number(h)
    const role=usage()
    $('imageInfo').textContent=comparingContour()?trialLabel:s.before?baselineLabel()+' · '+longName(baseline().name):
      !inputs()&&mapVisible()&&!checking()?name:
      pendingPhoto?'Loading full photo…':unavailable?'Original unavailable · preview only':
      name+' · '+(native?'Original':inputs()?'Photo':role)
    $('imageInfo').title=s.before?baselineLabel()+' export':(!inputs()&&windowMap?field.naturalWidth+' × '+field.naturalHeight:dim)+' px · '+role
    $('actual').title='One image pixel per screen pixel · '+(srcType()==='source'?'original photo':'left map')
    if(front&&!inputs()&&mapVisible()){
      const box=quality?.windows?.[stage().build]?.[f.name]?.[s.region]?.box
      const native=nativeMap()
      const size=native?(!s.crop&&front.nativeMaps.items[s.region]?.body?.size||native.size):
        windowMap?[field.naturalWidth,field.naturalHeight]:box?[box[2]-box[0],box[3]-box[1]]:[f.shape[1],f.shape[0]]
      $('imageInfo').textContent=size.map(number).join(' × ')+' px'
      $('imageInfo').title=windowMap?'Model output for this close-up':native?
        (size===native.size?'Full prediction':'This region on the original body grid'):box?'This area on the whole-body scoring grid':'Whole-body scoring grid'
    }
    if(comparing()){
      $('imageInfo').textContent=number(ref.naturalWidth)+' × '+number(ref.naturalHeight)+' px'
      $('imageInfo').title=s.peer==='target'?'Registered field used for scoring':leftSensor().label+' · '+views[s.peer]
    }
    const n=current.stats.views[f.name]
    $('resultInfo').textContent=inputs()?number(field.naturalWidth)+' × '+number(field.naturalHeight)+' px':
      s.changes?'+'+number(stage().here.triangles-stage().previous)+' triangles':
      orbit()?'Free orbit':percent(n.iou)+' overlap'
    $('resultInfo').title=inputs()?(windowMap||sensor()?.box?'Crop of this same image':raw()?'Full-frame model output':'Registered field'):
      s.changes?'New triangles at this step':orbit()?'Camera has moved away from the reference':'Silhouette overlap at the registered camera'
    if(s.mode==='errors'&&!inputs()&&!s.err){
      $('resultInfo').textContent=areaText(n.iou)+' overlap'
      if(s.before)$('imageInfo').textContent=baselineLabel()+' · '+areaText(previous.stats.views[f.name].iou)+' overlap'
    }
    if(!inputs()&&!orbit()&&quality&&Object.hasOwn(limits,s.mode)){
      const local=localScore(),m=local||auditFrame()
      $('resultInfo').textContent=(front?local?'Body area':'Whole body':windowMap?'vs target':local?'Window':'Frame')+' · '+areaText(m[s.mode][0]/m.valid)+' within '+limits[s.mode][0]
      $('resultInfo').title='Compared with the registered '+s.mode+' target. Select More sculpt views to see errors.'
      if(front&&s.before&&!comparingContour()){
        const t=baseline()
        const p=localScore(t)||qualityRecord(priorQuality,s.walk,flow,t,previous,s.v)
        $('imageInfo').textContent=baselineLabel()+' · '+areaText(p[s.mode][0]/p.valid)+' within '+limits[s.mode][0]
      }
      const sample=detailSample()
      if(windowMap&&s.mode==='normal'&&channel()==='normal'&&sample&&s.v===s.step-1){
        const fit=alignedCrop()
        $('resultInfo').textContent=(s.aligned?'Rotated':fit?'Close-up':'Crop')+' · '+
          areaText((s.aligned?fit.alignedHits:sample.crop)/sample.valid)+' within 5°'
        $('resultInfo').title='Visible triangle directions at '+number(sample.valid)+' shared close-up points. Read maps compares these same points.'
      }
    }
    if(s.conflict){
      const sample=detailSample()
      $('resultInfo').textContent=areaText(sample.conflict/sample.valid)+' conflict'
      $('resultInfo').title=number(sample.conflict)+' of '+number(sample.valid)+' shared pixels differ by over 10°. Open Details for both scores.'
    }
    if(s.err){
      const local=localScore(),m=local||auditFrame(),agree=m[s.err][s.band]
      const scope=local?focusTargets(source()).find(t=>t.id===s.region)?.label.split(' on ')[0]||'Crop':'Frame'
      $('resultInfo').textContent=(windowMap?'Body grid':scope)+' · '+areaText(agree/m.valid)
      $('resultInfo').title=number(agree)+' of '+number(m.valid)+' valid rays within '+limits[s.err][s.band]+
        (local?' in the fixed '+scope.toLowerCase()+' window.':' in the entire frame.')+' Missing rays count as failures.'
      if(s.before){
        const t=baseline()
        const p=localScore(t)||qualityRecord(front?priorQuality:quality,s.walk,flow,t,previous,s.v)
        $('imageInfo').textContent=baselineLabel()+' · '+scope+' · '+areaText(p[s.err][s.band]/p.valid)
      }
    }
    $('sectionOpen').hidden=!front?.sections||flow.run!==front.choice||inputs()||!!orbit()
    $('fit').textContent=s.z===1&&!orbit()?'Fit':s.z.toFixed(s.z<10?1:0)+'×'
    $('zoomIn').disabled=s.z>=40
    $('zoomOut').disabled=s.z<=.25
    const hint=marking?'Click the issue in either panel. Press Esc to cancel.':
      orbit()?(s.pivot?'Orbit around selection':'Free orbit')+' · double-click sculpt to restore angle':
      inputs()||mode()==='errors'?'Drag to pan · scroll to zoom':s.before?'Drag to orbit · Shift-drag to pan · scroll to zoom':
      s.z>=2?'Drag a feature to orbit around it · Shift-drag to pan':'Drag photo to pan · drag sculpt to orbit · scroll to zoom'
    $('guideLine').textContent=s.err&&pinned()&&ready&&!marking?'Mark · '+probe(errors[1].codes,f.shape,s.mx,s.my,errors[1].repeated,s.band,s.err):hint
    $('fieldLegend').textContent=s.conflict?'Gold >10° apart · Teal ≤10° · Dark unscored':
      sensor()&&sensors.residual?'Depth · red closer, violet farther    /    Angle · gold    /    Brighter means larger error':
      sensor()&&(s.field==='slope'||s.peer==='slope')?'Slopes from adjacent native depth samples':
      sensor()&&s.field==='normal'?'Camera normals · red faces left':
      s.err==='fan'?'Teal all pass · Gold mixed · Red none pass · Blue missing':
      s.err==='pair'?'Red incompatible · Gold miss · Teal both pass · Blue missing':
      s.err==='allThree'?'Red incompatible · Gold depth · Violet normal · White both · Blue missing · Teal pass':
      s.err==='both'?'Red depth · Gold normal · Purple both · Blue missing · Teal pass':
      s.err==='depth'?'Red closer · Purple farther · Blue missing · Orange outside':
      s.err==='normal'&&front?.pairs?.fans?.[flow.run]?.directions?'Violet miss passes both crops · Gold other miss · Blue missing':
      s.err==='normal'?'Gold outside tolerance · Blue missing · Orange outside outline':
      windowMap&&channel()==='depth'?'Crop depth · relative range':
      raw()&&channel()==='depth'?'Relative depth · contrast scaled per image':
      s.changes?'Amber marks added surface':mode()==='clay'?
      (s.before?'Same camera and light':s.pin?'Camera pinned to '+name:s.step===1?'Orbit to look inside':tag(s.step)):legends[mode()]
    if(simple())frameCaptions(hint)
    if(references())referenceCaptions(native)
    const inside=s.mx>=0&&s.my>=0&&s.mx<1&&s.my<1
    const pixel=(w,h)=>sampleIndex(s.mx,w)+', '+sampleIndex(s.my,h)
    const registered=name+' · '+pixel(f.shape[1],f.shape[0])
    const photo=(simple()||references())&&source().size?'Photo · '+pixel(...source().size):''
    $('where').textContent=pinned()?(orbit()?'Orbit view':inside?photo||registered:'Outside image'):''
    $('where').title=pinned()&&!orbit()&&inside?'Registered map pixel · '+registered+
      (source().size?' · Original pixel '+pixel(...source().size):''):''
  }
  let lastRay,rayTimer
  function trace(){
    const button=$('trace')
    if(!pinned()||inputs()){
      clearTimeout(rayTimer)
      lastRay=null
      button.hidden=true
      return
    }
    // Panning and zooming keep the same ray. Orbiting changes it.
    const key=[s.step,s.v,s.mx,s.my,s.yaw,s.pitch].join('/')
    if(key===lastRay)return
    lastRay=key
    clearTimeout(rayTimer)
    button.hidden=false
    button.disabled=true
    button.textContent='Checking…'
    rayTimer=setTimeout(()=>{
      if(!ready||key!==lastRay){lastRay=null;return}
      const {clientWidth:w,clientHeight:h}=figures[1]
      const r=viewport(s,frame(),w,h)
      const face=now.triangle((r.left+s.mx*r.width)/w,(r.top+s.my*r.height)/h)
      const found=firstStep(stages,s.step,face)
      button.disabled=!found||found.index===s.step
      button.textContent=found?'Added in step '+found.index+(!button.disabled?' ↗':''):'No surface'
      button.title=found?'First export with this triangle on the current sculpt · '+longName(found.name):
        'The current sculpt has no triangle under this mark'
      button.onclick=found?()=>change(traceCamera(s,found.index)):null
    },90)
  }
  function paint(){
    if(!ready)return
    // Text may wrap or expose the mark row, changing the available height.
    // Measure both panels only after the control layout has settled.
    captionLine()
    const f=frame()
    const from=s.changes?stage().previous:null
    for(const [i,fig] of figures.entries()){
      const w=fig.clientWidth,h=fig.clientHeight
      if(!w||!h)continue
      const r=viewport(s,f,w,h)
      const style={left:r.left+'px',top:r.top+'px',width:r.width+'px',height:r.height+'px'}
      const part=i===Number(inputs())?sensor()?.box||windowMap?.box:
        comparing()&&s.peer!=='target'?leftSensor()?.box:null
      if(part){
        const box=cropPlacement(r,part,source().size)
        for(const k of Object.keys(style))style[k]=box[k]+'px'
      }
      if(i===Number(inputs())&&raw()){
        Object.assign((matchNormals()?modelDisplay:field).style,style)
        if(i===0)reveal.place(style,marking)
        for(const layer of blockers)if(!layer.hidden){
          // Extend the blackout past the rounded crop edge. Keep its mask
          // anchored to the same camera as the original field.
          const left=parseFloat(style.left)-2,top=parseFloat(style.top)-2
          const width=parseFloat(style.width)+4,height=parseFloat(style.height)+4
          const at=layer.dataset.local==='yes'?{left:left+2,top:top+2,width:width-4,height:height-4}:r
          Object.assign(layer.style,{left:left+'px',top:top+'px',width:width+'px',height:height+'px',
            maskSize:'100% 100%,'+at.width+'px '+at.height+'px',
            maskPosition:'0 0,'+(at.left-left)+'px '+(at.top-top)+'px'})
        }
      }else if(i===0&&!s.before){
        // Beyond 2× native size a smoothed photo hides individual gap pixels.
        // Keep this independent of the outline and inspector state.
        ref.style.imageRendering=(simple()||references())&&srcType()==='source'&&r.width>=2*source().size[0]?'pixelated':''
        Object.assign(ref.style,style)
        if(srcType()==='source'&&r.width>1.02*f.shape[1])fullPhoto()
      }else if(inputs())Object.assign(field.style,style)
      else (i?now:prior).draw(s,f,w,h,r,style,i?from:null,errors[i])
      if(i===0)paintEdges(r,w,h)
      const bar=guides[i]
      bar.hidden=!sectionLine||s.panel!=='section'
      if(!bar.hidden){
        const {positions,vertical}=sectionLine,a=positions[0].point,b=positions.at(-1).point
        Object.assign(bar.style,{left:(r.left+r.width*a[0]-.75)+'px',top:(r.top+r.height*a[1]-.75)+'px',
          width:(vertical?1.5:r.width*(b[0]-a[0])+1.5)+'px',height:(vertical?r.height*(b[1]-a[1])+1.5:1.5)+'px'})
      }
      const pin=fig.querySelector('i')
      Object.assign(pin.style,{display:pinned()?'block':'none',
        left:r.left+r.width*s.mx+'px',top:r.top+r.height*s.my+'px'})
    }
    trace()
  }
  function move(out){
    const reread=docked()&&(!!orbit()!==!!(out.yaw||out.pitch)||!pinned()&&!orbit()&&(s.x!==out.x||s.y!==out.y))
    s=out
    if(reread){
      clearTimeout(readTimer)
      readTimer=setTimeout(()=>{if(docked()&&ready)inspectFront(serial).catch(fail)},100)
    }
    if(!paintId)paintId=requestAnimationFrame(()=>{paintId=0;save();paint()})
  }
  function gestures(fig,i){
    let drag
    fig.onpointerdown=e=>{
      if(!ready||e.button!==0)return
      const b=fig.getBoundingClientRect(),r=viewport(s,frame(),b.width,b.height)
      if(marking){
        const mx=clamp((e.clientX-b.left-r.left)/r.width,-20,20)
        const my=clamp((e.clientY-b.top-r.top)/r.height,-20,20)
        mark(false)
        commit({mx,my,pin:!front&&(s.page==='sculpt'||s.pin)})
        $('observation').focus({preventScroll:true})
        return
      }
      fig.setPointerCapture(e.pointerId)
      drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||!i&&!s.before||inputs()||s.mode==='errors',r,start:{...s},
        u:(e.clientX-b.left)/b.width,v:(e.clientY-b.top)/b.height}
    }
    fig.onpointermove=e=>{
      if(!drag||!ready)return
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y,{start,r}=drag
      if(drag.pan)move({...s,x:clamp(start.x-dx/r.width,-1,1),y:clamp(start.y-dy/r.height,-1,1)})
      else{
        // A ray test can be expensive on the full mesh. Do it only on
        // the first actual drag in a close-up, never on a click or pan.
        if(!drag.picked){
          if(!dx&&!dy)return
          drag.picked=true
          if(start.z>=2&&!start.yaw&&!start.pitch){
            const surface=i?now:prior
            start.pivot=surface.point(drag.u,drag.v)||surface.point(.5,.5)
          }
        }
        const next={...s,yaw:(start.yaw-dx*.45)%360,pitch:clamp(start.pitch-dy*.45,-180,180)}
        if(start.pivot&&(next.yaw||next.pitch))next.pivot=start.pivot
        else delete next.pivot
        move(next)
      }
    }
    fig.onlostpointercapture=()=>{drag=undefined}
    fig.ondblclick=()=>{
      if(ready&&!inputs()&&orbit()&&(i||s.before)&&!marking)
        commit({yaw:0,pitch:0,mx:null,my:null,note:'',cause:''})
    }
    fig.onwheel=e=>{
      e.preventDefault()
      if(!ready)return
      const b=fig.getBoundingClientRect()
      const r=viewport(s,frame(),b.width,b.height)
      move(zoomAt(s,r,b.width,b.height,e.clientX-b.left,e.clientY-b.top,s.z*Math.exp(-e.deltaY*.002)))
    }
  }


  const leftChoices={source:'Photo',depth:'Depth',normal:'Normals',
    ...(sensors?{slope:'Slopes',target:'Target'}:{}),before:front?'Compare':'Before'}
  const rightChoices={clay:'Clay',depth:'Depth',normal:'Normals',...(sensors?{slope:'Slopes'}:{}),mask:'Mask'}
  const modes={support:'Support',facets:'Triangles',mask:'Mask',errors:'Outline errors'}
  const sourceStages=front?.nativeMaps?.inputs
  const feed=()=>inputLayer(front?.nativeMaps,s)
  const processing=()=>s.feed?'fit':s.backdrop?'model':'preview'
  const closeInput=key=>key==='rotation'||key==='localchart'||key==='contacts'
  const defaultInput=view=>view.source==='normal'&&view.crop&&sourceStages?.local[view.region]?'rotation':'body'
  const stageDescriptions={
    body:['Body measurements','Valid body samples on the 2× grid. Black marks excluded points. See Sample coverage to locate infill.'],
    coverage:['Sample coverage','Teal · measured    /    Gold · inferred    /    Red · cut from front    /    Black · no sample or surface'],
    repeat:['Mean depth','Four passes on the same photo, averaged and registered to the first depth. Black marks excluded points.'],
    chart:['Camera conversion','Perspective correction for the initial height solve. Steep directions are limited here.'],
    bias:['Depth correction','Registration bias split between the first and repeated depth on the height grid.'],
    support:['Filled gaps','The initial solve copies the nearest usable values into gaps inside the outline. Mark a pixel to check its origin.'],
    integrated:['First depth solve','Initial shape after integrating directions with both depths. Missing rim values were inferred.'],
    paired:['Main depth solve','Depth solved with the camera and local planes before edge extension.'],
    bounded:['Second depth solve','Alternate depth solve with bounded corrections. The sculpt takes some interior points from this pass.'],
    rim:['Main hollow depth','Heights supplied to the main hollow after the floor cut and edge extension. Mark a point to check for infill.'],
    secondrim:['Alternate hollow depth','Heights used for the second fit. The rim includes inferred samples.'],
    fingers:['Finger directions','Close-up and body directions combined within the hand checks, then converted for the height solve.'],
    normal1024:['Body · 1,024 high','Separate prediction used to check openings. The input field includes background.'],
    normal1536:['Body · 1,536 high','Separate full-body estimate used to check fine facial bends. Background is present in the field.'],
    detail:['Detail directions','The larger body prediction converted for the initial perspective solve.'],
    rotation:['Close-up rotation','One rotation brings the close-up into the body camera. The fitter samples this field locally.'],
    contacts:['Finger contacts','Only the final contact fit is shown. Dark areas keep the previous shape. Mark a pixel to trace the normal to its source.'],
    localchart:['Close-up slopes','The rotated directions converted for the height solve. Steep angles are limited here.']
  }
  for(let i=0;i<4;i++)stageDescriptions['offset'+i]=['Depth pass '+(i+1),
    'One of four inputs to the mean. Offset '+i+' px. The displayed greys use the common depth scale.']
  // Keep the last chosen fit for each prediction while comparing stages.
  // Never reuse a body pass for a close-up or switch depth and directions.
  const recentInputs=new Map()
  const predictionKey=()=>s.source+'-'+(s.crop?s.region:'frame')
  function changeStage(stage,key){
    const patch={feed:'',aligned:false,scored:false,edge:'',masked:false,backdrop:stage==='model',raw:false}
    if(stage==='fit'){
      patch.feed=key||recentInputs.get(predictionKey())||defaultInput(s)
      patch.crop=closeInput(patch.feed)
    }else if(key){
      const [scope,choice]=key.split('-')
      patch.crop=scope==='crop'
      patch.aligned=choice==='rotated'
      patch.scored=choice==='score'
      patch.masked=choice==='legacy'
    }
    commit(patch)
  }
  function stageLabels(){
    const nav=$('processing'),select=$('mapChoice')
    const visible=simple()&&mapVisible()
    nav.hidden=select.hidden=!visible
    $('mapLine').hidden=!simple()
    $('imageInfo').hidden=$('labelLeft').hidden=!!visible
    $('mapSize').hidden=!visible
    const compare=$('compareMap')
    compare.hidden=!visible||!sourceStages?.comparison||!!s.edge||!!s.masked
    if(!compare.hidden){
      const on=s.split!=null
      active(compare,on)
      compare.textContent=on?'End comparison':s.backdrop?'Compare mask':'Compare original'
      compare.title=on?'Return to the selected map':'Drag a divider between the original prediction and the selected display'
      compare.onclick=()=>commit({backdrop:false,split:on?null:50})
    }
    if(!visible){
      $('mapNote').textContent=s.before?'Both sculpts share the same camera and light. Choose Photo to see the reference.':
        s.edge?edgeHint():'Select Depth or Normals on the left to inspect the model output and the inputs used for this sculpt.'
      return
    }
    const stage=processing()
    const crop=front.nativeMaps.items[s.region]
    const normal=channel()==='normal'
    for(const b of nav.children){
      b.hidden=b.dataset.layer==='fit'&&!sourceStages
      active(b,b.dataset.layer===stage)
      b.onclick=()=>{if(stage!==b.dataset.layer)changeStage(b.dataset.layer)}
    }
    select.replaceChildren()
    const add=(parent,key,label)=>parent.append(new Option(label,key))
    const group=label=>{const target=el(select,'optgroup');target.label=label;return target}
    const note=$('mapNote')
    if(stage==='fit'){
      const list=(name,keys)=>{
        const parent=group(name)
        for(const key of keys)add(parent,key,stageDescriptions[key][0])
      }
      if(sourceStages.coverage)add(select,'coverage','Sample coverage')
      if(normal){
        if(sourceStages.local[s.region])list('Close-up',sourceStages.local[s.region].contacts?['rotation','contacts','localchart']:['rotation','localchart'])
        list('Body',['body','chart','support','fingers'])
        list('Additional predictions',['normal1024','normal1536','detail'])
      }else{
        list('Body measurements',['body','repeat'])
        list('Height solve',['chart','bias','support','integrated','paired','bounded'])
        list('Hollow inputs',['rim','secondrim'])
        list('Inputs to the mean',['offset0','offset1','offset2','offset3'])
      }
      select.value=s.feed
      recentInputs.set(predictionKey(),s.feed)
      note.textContent=s.feed==='rotation'?Math.hypot(...alignedCrop().rotation).toFixed(2)+'° rotation into the body camera. The fitter samples this field locally.':
        s.feed==='chart'&&!normal?'The body depth converted to logarithmic height for the first solve. Shown in the same grey scale.':
        stageDescriptions[s.feed][1]
    }else{
      const names=[['frame','Full body']]
      if(crop)names.push(['crop','Close-up'])
      for(const [key,name] of names){
        add(select,key,name+(stage==='preview'?' · photo mask':''))
      }
      if(stage==='preview'){
        if(normal&&crop?.aligned)add(select,'crop-rotated','Close-up · rotated')
        if(front.nativeMaps.items.frame.scoreMask)add(select,'frame-score','Body · scored only')
        if(crop?.scoreMask)add(select,'crop-score','Close-up · scored only')
        if(s.masked||!check)add(select,(s.crop?'crop':'frame')+'-legacy','Earlier filtered preview')
      }
      select.value=(s.crop?'crop':'frame')+(s.masked?'-legacy':s.scored?'-score':s.aligned?'-rotated':'')
      note.textContent=s.edge?edgeHint():s.scored||s.masked||s.aligned?mapHint():
        stage==='preview'?'Display only. The photo outline hides the background. Select Sculpt input to see what the fitter reads.':
        s.crop&&!normal?'Close-up depth helps check local samples. The shape uses the two body depths.':
        s.crop&&s.region==='torso'?'This torso close-up is a diagnostic only. The sculpt uses the body fields.':
        'Original prediction, including the background. Mark a spot and open Inspect to read its saved values.'
      if(stage==='preview'&&!sourceStages&&!s.masked&&!s.edge&&!s.scored&&!s.aligned)
        note.textContent='Display only. The photo outline hides background predictions. This archived study predates the solver input views.'
    }
    select.title=select.selectedOptions[0]?.textContent||''
    select.onchange=()=>changeStage(stage,select.value)
    const grid=feed()||nativeMap()
    $('mapSize').textContent=grid?grid.size.map(number).join(' × ')+' px':'Earlier preview'
    if(s.split!=null){
      const source=originalMap(front.nativeMaps,s)
      const sameGrid=grid.size.every((v,i)=>v===source.size[i])
      const basis=!normal&&s.feed&&s.feed!=='coverage'?' Shared depth scale.':
        normal&&feed()?.units==='chart'?' The solver uses different axes.':''
      note.textContent='Drag the divider. '+source.label+' on the left'+
        (sameGrid?'':' ('+source.size.map(number).join(' × ')+')')+' · '+select.selectedOptions[0].textContent+' on the right.'+basis
    }
  }
  function focusRegion(area){
    const framed=frameRegion(s,area)
    change(references()?referenceView(framed,front.nativeMaps.items,s.field):framed)
  }
  function switchPage(page,fit=false){
    if(page===s.page)return
    if(tracks&&page==='inputs'){
      const items=tracks.errors[flow.run].parts
      const next=referenceView(s,items,flow.run==='rangeonly'||flow.run==='onereading'?'depth':'normal')
      next.walk=tracks.original
      next.run=front.choice
      delete next.versus
      return location.assign(walkURL(next))
    }
    if(sourceBrowser()&&page==='inputs')return change(referenceView(s,front.nativeMaps.items))
    const out=changePage(s,page,count)
    if(references()){
      out.panel=''
      out.qa=''
      out.raw=false
      out.source=s.field==='mask'?'source':s.field
      out.mode=s.field==='mask'?'mask':fit?'clay':s.field
      if(fit){
        if(s.field==='mask')out.edge='photo'
        else{
          out.feed=defaultInput(out)
          out.crop=closeInput(out.feed)
        }
      }else if(s.ref==='original')out.backdrop=true
    }
    change(out)
  }
  function chooseReference(key){
    if(key.startsWith('sensor-'))return chooseMap(key.slice(7))
    if(key==='score')return commit({ref:'',raw:false,crop:false,conflict:false,panel:'',qa:''})
    if(key==='conflict')return showConflict()
    if(key==='legacy')return
    change(referenceView(s,front.nativeMaps.items,s.field,key))
  }
  function referenceLabels(){
    const select=$('refMap'),tools=$('refControls')
    select.hidden=!references()
    $('labelRight').hidden=references()
    tools.hidden=!s.ref||!mapVisible()
    if(!references())return
    const local=front.nativeMaps.items[s.region]
    const name=frontRegions(source()).find(t=>t.id===s.region)?.label
    const mask=s.field==='mask'
    const choices=[]
    if(mask)choices.push(['auto','Photo outline'])
    else{
      if(local)choices.push(['local',name+' close-up'])
      choices.push(['frame','Full body'])
    }
    choices.push(['score',mask?'Scoring outline':'Body scoring grid'])
    if(!s.ref&&!s.conflict&&(s.raw||s.crop))choices.push(['legacy',s.crop?'Earlier crop preview':'Earlier body preview'])
    if(!mask&&s.field==='normal'&&local&&sourceStages.local[s.region])choices.push(['conflict','Normal differences'])
    for(const key of sensors?.order||[])choices.push(['sensor-'+key,sensors.items[key].label])
    select.replaceChildren(...choices.map(([v,label])=>new Option(label,v)))
    select.value=s.ref?mask?'auto':s.crop?'local':'frame':s.conflict?'conflict':s.raw||s.crop?'legacy':'score'
    if(!select.value)select.add(new Option('Saved measurement','saved',true,true))
    active($('refPhoto'),s.ref==='photo')
    active($('refOriginal'),s.ref==='original')
    $('mapLine').hidden=false
    $('mapSize').hidden=true
    const action=$('compareMap')
    action.hidden=false
    const shortcut=local&&(!s.ref||!s.crop)&&!mask
    action.textContent=shortcut?'Show '+name.toLowerCase()+' close-up':!s.ref?'Show photo '+(mask?'outline':'prediction'):'View sculpt input'
    action.title=shortcut?'Same photo, predicted separately at higher detail':s.ref?'Keep this camera and see the values used in the fit':'Inspect native data'
    action.onclick=()=>s.ref&&!shortcut?switchPage('sculpt',true):chooseReference('auto')
    $('mapNote').textContent=s.conflict?'Gold marks directions that differ by more than 10°.':
      !s.ref?s.raw||s.crop?'Earlier filtered display. Open the saved prediction to check its edges.':
        'This grid scores the whole body. It loses close-up detail.':
      mask?'White follows the original photo. The fitter uses a separate grid.':
      (s.crop?'Predicted from this part of the photo. ':'Predicted from the whole photo. ')+
      (s.ref==='photo'?'The photo outline hides the background.':'Includes background estimates.')+
      (s.field==='depth'?' Bright is near. Depth is relative.':'')
    document.title=subject+' · '+(name||'Front')+' · '+(views[s.field]||'Mask')+' · Thrum'
  }
  function referenceCaptions(native){
    if(native)$('imageInfo').textContent='Photo · '+source().size.map(number).join(' × ')
    if(!s.ref)return
    const r=$('resultInfo')
    r.textContent=[field.naturalWidth,field.naturalHeight].map(number).join(' × ')+' px'
    r.title=s.field==='mask'?'Original photo outline':s.crop?'Close-up prediction':'Full body prediction'
  }
  function frameControls(){
    const links=$('regionLinks'),select=$('regionChoice')
    const areas=frontRegions(source())
    for(const area of areas){
      const b=button(links,area.label,()=>focusRegion(area))
      b.dataset.region=area.id
      b.title=area.title||'Fit the whole front'
      select.add(new Option(area.label,area.id))
    }
    select.onchange=()=>focusRegion(areas[select.selectedIndex])
    $('refMap').onchange=()=>chooseReference($('refMap').value)
    $('refOriginal').onclick=()=>commit({ref:'original'})
    $('refPhoto').onclick=()=>commit({ref:'photo'})
    $('refActual').onclick=()=>centre(fullWidth(field,windowMap)/pixelScale())
    $('clearLayer').onclick=()=>commit({edge:''})
    for(const [label,panel,control] of [['View','details','detailsOpen'],['Section','section','sectionOpen'],['Quality','quality','area']]){
      const b=button($('inspectTabs'),label,()=>$(control).click())
      b.dataset.panel=panel
    }
  }
  function frameLabels(){
    const on=simple()||references()
    $('desk').classList.toggle('cleanFront',on)
    $('desk').classList.toggle('references',references())
    $('regionLinks').hidden=$('regionChoice').hidden=!on
    const inspectButton=$('detailsOpen')
    caption(inspectButton,on?'Inspect':'Details')
    inspectButton.setAttribute('aria-label',on?'Inspect':'View details')
    inspectButton.title=on?'Map settings, section and quality':'Evidence and measurements'
    $('clearLayer').hidden=true
    if(!on)return
    for(const b of $('regionLinks').children)active(b,b.dataset.region===s.region)
    $('regionChoice').value=s.region
    if(references())return
    $('labelLeft').textContent=comparingContour()?'Trial':s.before?'Earlier sculpt':'Reference'
    if(!s.err&&mode()!=='errors')$('labelRight').textContent='Sculpt'
    const tag=s.edge?({photo:'Photo edge',sculpt:'Sculpt edge',previous:'Old edge',contour:'Trial edge',difference:'Changes'})[s.edge]:''
    if(tag){
      const clear=$('clearLayer')
      clear.hidden=false
      clear.textContent=tag+' ×'
      clear.title=s.edge?edgeHint():mapHint()
      clear.setAttribute('aria-label','Clear '+tag.toLowerCase())
    }
    const label=frontRegions(source()).find(t=>t.id===s.region)?.label||'Front'
    document.title=subject+' · First hollow · '+label+' · Thrum'
  }
  function frameCaptions(hint){
    const l=$('imageInfo'),r=$('resultInfo')
    if(!s.before){
      if(mapVisible()){
        const name=!s.crop?'Full body':s.aligned?'Rotated close-up':'Close-up'
        l.textContent=name+' · '+l.textContent
        l.title=mapHint()
      }else if(!pendingPhoto&&!unavailable){
        l.textContent=original===source().source?'Original · '+source().size.map(number).join(' × '):
          'Full body · preview'
        l.title='Scroll to zoom · drag to pan'
      }
    }
    if(comparingContour()){
      const q=check.trial.regions[contourRegion()]
      l.textContent=number(q.now)+' edge misses'
      l.title=number(q.now)+' of '+number(q.count)+' crossings miss the colour edge by over two photo pixels'
      $('mapNote').textContent='Over two pixels from the photo edge · trial '+number(q.now)+' · current '+number(q.prior)+' · '+number(q.count)+' checked'
    }
    if(s.edge==='difference')$('mapNote').textContent=edgeHint()
    if(s.mode==='errors')$('mapNote').textContent=$('fieldLegend').textContent
    if(!s.err){
      r.title=r.textContent+' · '+hint
      r.textContent=marking?'Click a spot to mark it':orbit()?'Double-click to return to front':
        mode()==='errors'?r.textContent:'First hollow · '+(s.before?trial().label:'Drag to orbit')
    }
  }
  function controls(){
    if(front?.nativeMaps)frameControls()
    $('destinations').replaceChildren()
    for(const page of pages){
      if(front&&page==='checks')continue
      const b=button($('destinations'),pageLabel[page],()=>switchPage(page))
      b.disabled=page==='checks'&&!checks
      b.dataset.page=page
    }
    for(const [k,v] of Object.entries(leftChoices)){
      const b=button($('leftModes'),v,()=>{
        if(sensor())return commit({peer:k==='source'?'':k})
        // Honour saved URLs and explicit map choices. Start a new normal
        // inspection on the crop used by the fitter where one exists.
        if(!simple()&&k==='normal'&&channel()!=='normal'&&alignedCrop())
          return commit({before:false,source:k,crop:true,aligned:true,raw:false})
        if(k==='before'&&tracks&&!s.before)
          return commit({before:true,crop:false,versus:flow.run==='rangeonly'?'tightonly':'rangeonly'})
        commit(k==='before'?{before:true,crop:false}:{source:k,before:false})
      })
      b.dataset.kind=k
      if(k==='before')b.title=front?'Compare two sculpts in this camera':'Compare the previous sculpt with this step'
    }
    for(const [k,v] of Object.entries(rightChoices)){
      const b=button($('rightModes'),v,()=>fieldMode(k))
      b.dataset.kind=k
    }
    $('fit').onclick=()=>target()
    $('zoomIn').onclick=()=>centre(s.z*1.5)
    $('zoomOut').onclick=()=>centre(s.z/1.5)
    $('actual').onclick=actualSize
    if(front){
      const chooser=$('leftTrial')
      if(check?.trial)chooser.add(new Option(trialLabel,'contour'))
      for(const name of front.order)chooser.add(new Option(front.methods[name].label,name))
      chooser.onchange=()=>commit({versus:chooser.value})
    }
    if(sensors){
      const chooser=$('leftMap')
      chooser.add(new Option('Photo',''))
      chooser.add(new Option('Target','target'))
      chooser.add(new Option(sensors.residual?'Same comparison':'Same model','same'))
      for(const key of sensors.order)chooser.add(new Option(sensors.items[key].label,'map-'+key))
      chooser.onchange=()=>{
        const key=chooser.value
        if(!key||key==='target')return commit({peer:key})
        const against=key==='same'?'':key.slice(4)
        const images=options(against||s.sensor)
        commit({against,peer:images[s.peer]?s.peer:images[s.field]?s.field:'depth'})
      }
      const b=button($('mapStage'),'1:1',()=>centre(fullWidth(field,sensor())/pixelScale()))
      b.title='Show one map pixel per screen pixel'
      b.id='mapPixels'
    }
    $('prediction').onclick=()=>commit({raw:true,crop:false})
    $('localMap').onclick=()=>Object.hasOwn(crops,s.region)?commit({raw:false,crop:true,conflict:false,aligned:false}):focusMenu(true)
    $('alignedMap').onclick=()=>commit({raw:false,crop:true,conflict:false,aligned:true})
    $('conflict').onclick=showConflict
    $('fitInput').onclick=()=>commit({raw:false,crop:false})
    $('maskMap').onclick=()=>commit({masked:!s.masked})
    $('edgeCheck').onclick=()=>commit({edge:s.edge?'':'photo',masked:false,backdrop:false})
    $('edgeChoice').onchange=()=>commit({edge:$('edgeChoice').value})
    $('displayMask').onchange=()=>{
      const v=$('displayMask').value
      commit({edge:'',masked:false,backdrop:v==='all',scored:v==='score'})
    }
    $('added').onclick=()=>commit({changes:!s.changes,mode:'clay'})
    $('markHere').onclick=()=>mark(!marking)
    $('removeNote').onclick=()=>{
      const clean={...s}
      for(const k of ['mx','my','note','cause'])delete clean[k]
      change(clean)
    }
    for(const [id,k] of [['observation','note'],['hypothesis','cause']]){
      $(id).oninput=e=>{s[k]=e.target.value;e.target.title=s[k];save()}
    }
    for(const id of ['inspector','picker']){
      const box=$(id)
      box.querySelector('.dialogBar button.icon').onclick=()=>box.close()
      dismiss(box)
    }
    $('focusPicker').onclick=()=>focusMenu(false)
    $('cameraPicker').onclick=cameraMenu
    $('otherModes').onclick=displayMenu
    $('lighting').onclick=lightingMenu
    $('help').onclick=shortcuts
    clipboard($('drawerCopy'))
    $('sectionOpen').onclick=()=>commit({panel:'section'})
    $('detailsOpen').onclick=()=>docked()?$('inspector').close():commit({panel:'details',qa:s.qa||(detailSample()?packageKey:'')})
    roomForInspector.addEventListener('change',()=>{
      if($('inspector').open&&simple()&&s.panel==='details')placeDrawer()
    })
    $('mapHelp').onclick=$('detailsOpen').onclick
    $('area').onclick=()=>commit({panel:'quality',qa:s.qa||packageKey,band:s.err||!quality?s.band:0})
    $('inspector').addEventListener('close',()=>{
      if(!$('inspector').open){
        $('inspector').classList.remove('reading')
        $('detailsOpen').removeAttribute('aria-pressed')
      }
      if(s.panel&&!$('inspector').open){
        s.panel=''
        delete s.cut
        delete s.weights
        delete s.surface
        sectionLine=null
        for(const bar of guides)bar.hidden=true
        if(!s.err&&!s.conflict)Object.assign(s,{qa:'',band:2})
        save()
      }
    })
    window.addEventListener('keydown',e=>{
      if(document.querySelector('dialog:modal'))return
      if(e.key==='Escape'&&docked()){
        if(marking)mark(false)
        else $('inspector').close()
        return
      }
      if(e.altKey||e.ctrlKey||e.metaKey||e.target.matches('input,textarea,select'))return
      if(e.key==='Escape'){mark(false);return}
      if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
        const d=e.key==='ArrowRight'?1:-1
        e.preventDefault()
        if(simple()||references()){
          const areas=frontRegions(source())
          const next=areas[areas.findIndex(r=>r.id===s.region)+d]
          if(next)focusRegion(next)
        }else if(front)advance(neighbour(d))
        else if(e.shiftKey&&checking()){
          const next=s.v+d
          if(next>=count&&next<count+checks)setCamera(next)
        }else step((inputs()?s.v+1:s.step)+d)
      }
      if(e.repeat)return
      if(e.key==='d'||e.key==='n'){
        const k=e.key==='d'?'depth':'normal'
        if(inputs())fieldMode(k)
        else commit({mode:k,source:k,before:false,changes:false,yaw:0,pitch:0,
          ...(!simple()&&k==='normal'&&channel()!=='normal'&&alignedCrop()?{crop:true,aligned:true,raw:false}:{})})
      }
      if(e.key==='c'&&!inputs())commit({mode:'clay',source:'source',before:false,changes:false})
      if(e.key==='e'&&!inputs())fieldMode('errors')
      if(e.key==='f')target()
      if(e.key==='+'||e.key==='=')centre(s.z*1.5)
      if(e.key==='-')centre(s.z/1.5)
      if(e.key==='m')mark(!marking)
      if(e.key==='a'&&!inputs()&&s.step>1)$('added').click()
      if(e.key==='b'&&!inputs()&&(s.step>1||front&&flow.run!=='previous'))commit({before:!s.before,crop:false})
      if(e.key==='?')shortcuts()
    })
    figures.forEach(gestures)
    const resize=new ResizeObserver(()=>{
      if(front&&ready)strip()
      paint()
    })
    for(const f of figures)resize.observe(f)
    window.addEventListener('resize',paint)
    window.addEventListener('popstate',()=>{
      try{
        const p=new URLSearchParams(location.search)
        for(const el of document.querySelectorAll('dialog[open]'))el.close()
        if(p.get('walk')!==s.walk||(p.get('run')||'ten')!==flow.run){location.reload();return}
        s=read(p)
        refresh().catch(fail)
      }catch(e){fail(e)}
    })
  }
  function inspectionStrip(film){
    if(film.dataset.page!=='inspection'){
      film.dataset.page='inspection'
      film.replaceChildren()
      film.setAttribute('aria-label','Inspect the working front')
      film.style.setProperty('--count',stops.length)
      for(const stop of stops){
        const b=button(film,null,()=>advance(stop.id))
        el(b,'strong',stop.label)
        el(b,'span',stop.short,'scoreLine')
        b.title=stop.note
        b.dataset.stop=stop.id
      }
    }
    const selected=shownStop(stops,s)
    $('stripLabel').textContent='Inspect'
    const side=selected.id==='head'&&!(s.before&&s.versus==='body')
    $('stepInfo').textContent=s.edge?edgeHint():mapVisible()?mapHint():side?'Inspect the eyes, nostrils and lip seam':
      selected.id==='error'&&s.err!=='pair'?'Inspect the depth disagreement near the scalp':selected.note
    for(const b of film.children)active(b,b.dataset.stop===selected.id)
    const b=film.querySelector('[aria-pressed=true]')
    if(b.offsetLeft<film.scrollLeft||b.offsetLeft+b.offsetWidth>film.scrollLeft+film.clientWidth)
      film.scrollLeft=b.offsetLeft-(film.clientWidth-b.offsetWidth)/2
  }
  function strip(){
    const film=$('film')
    if(inspect())return inspectionStrip(film)
    if(front){
      const maps=deck()
      const keys=frontKeys()
      const compact=!maps&&focused&&!tracks
      const section=maps?'fields':'trials-'+keys.join('-')
      if(film.dataset.page!==section){
        film.replaceChildren()
        film.dataset.page=section
      }
      $('stripLabel').textContent=maps?sensors.residual?'Sampling check':'Input maps':topic?.label||(front.consistency||front.wider?'Same photo · vs original fields':'Front trials')
      if(tracks&&!maps)$('stripLabel').textContent='Right sculpt · median difference from body maps'
      film.setAttribute('aria-label',maps?'Compare input maps':'Compare front trials')
      film.style.setProperty('--count',keys.length+(compact?1:0))
      const choice=run=>maps?run?sensors.items[run]:{label:'Original',short:'Scored fields',note:'Registered target and same-photo crops'}:front.methods[run]
      if(!film.childElementCount)for(const run of keys){
        const r=choice(run)
        const b=button(film,null,()=>advance(run))
        el(b,'strong',r.label)
        b.title=r.note
        b.dataset.run=run
        el(b,'span',null,'scoreLine')
      }
      if(compact&&!film.querySelector('.moreTrials')){
        const more=button(film,null,()=>{
          allTrials=!allTrials
          labels()
          film.querySelector('.moreTrials').focus()
        })
        more.className='moreTrials'
        el(more,'strong',allTrials?'Focus comparison':'All '+front.order.length+' trials')
        el(more,'span',allTrials?'Return to this test':'Include earlier controls','scoreLine')
      }
      for(const b of film.children){
        if(b.classList.contains('moreTrials'))continue
        const name=b.dataset.run,r=choice(name)
        if(maps){
          b.lastChild.textContent=r.short
          active(b,name===(s.sensor||''))
          continue
        }
        const m=s.err||(s.mode==='depth'?'depth':'normal')
        const i=s.err?s.band:0
        const matches=m==='allThree'?front.balance[name].allThree:r[m]
        b.lastChild.textContent=areaText(matches[i]/r.valid)+' ≤ '+limits[m][i]
        b.lastChild.title='Whole front · '+m+' agreement'
        // A whole-body percentage can be identical to two decimals while
        // a small feature changes substantially. Use the local test in the
        // focused clay view and the normal comparison at the hand outline.
        if(tracks?.errors[name]&&!s.err){
          const regions=tracks.errors[name].parts,m=regions[s.region]||regions.all
          b.lastChild.textContent=m.originalMm[0].toFixed(2)+' mm · '+m.normalDeg[0].toFixed(1)+'°'
          b.lastChild.title='Median depth and normal differences in '+(m===regions.all?'the whole front':'this window')
        }
        const sample=front.pairs?.fans?.[name]
        const local=s.mode==='clay'||s.mode==='normal'&&(sample?.outline||sample?.arcs||sample?.patch||sample?.opening||sample?.scalp)
        if(!allTrials&&!s.err&&local&&focused?.includes(name)){
          const jaw=sample?.chin?.held,folds=sample?.neck?.repeated
          if(sample?.scalp){
            const r=sample.scalp
            b.lastChild.textContent=number(r.sharp)+' edge · '+number(r.faces.large)+' inside'
            b.lastChild.title='Sharp turns on the rim and excess ridges on nearby triangles · lower is better'
          }else if(sample?.opening){
            const r=sample.opening
            b.lastChild.textContent=number(r.sharp)+' edge · '+number(r.flank.faces.large)+' inside'
            b.lastChild.title='Sharp turns on the rim and excess ridges on nearby triangles · lower is better'
          }else if(sample?.patch){
            b.lastChild.textContent=number(sample.patch.windows.head.joint)+' · all three'
            b.lastChild.title='Head samples matching both depths at 1 mm and the original normal at 5°'
          }else if(sample?.arcs){
            const r=arcTotals(sample.arcs)
            b.lastChild.textContent=number(r.ridge)+' ridges · '+number(r.clay)+' clay'
            b.lastChild.title='Sharp changes in the surface and its shading at the two upper covers · lower is better'
          }else if(sample?.outline){
            const r=outlineTotals(sample.outline)
            b.lastChild.textContent=number(r.steps)+' steps · '+number(r.clay)+' clay'
            b.lastChild.title='Excess turns on triangles and in clay at the hand outline · lower is better'
          }else if(sample?.fingers){
            const r=sample.fingers
            b.lastChild.textContent=number(r.planes.large)+' steps · '+number(r.clay.large)+' clay'
            b.lastChild.title='Excess turns on triangles and in clay along finger edges · lower is better'
          }else if(sample?.broad){
            const r=sample.broad
            b.lastChild.textContent=number(r.all.joint)+' · '+r.band.bandUm.toFixed(2)+' µm'
            b.lastChild.title='Both depths and every triangle agree · Eight-sample ripple'
          }else if(jaw||folds){
            const r=jaw??folds
            b.lastChild.textContent=number(jaw?r.within:r.within2)+' / '+number(r.count)+(jaw?' normals':' bends')
            b.lastChild.title=jaw?'Directions near the jaw within 5° of the wider crop':'Repeated bends below the jaw within 2°'
          }
        }
        active(b,name===flow.run)
      }
      const item=film.querySelector('[aria-pressed=true]')
      if(item.offsetLeft<film.scrollLeft||item.offsetLeft+item.offsetWidth>film.scrollLeft+film.clientWidth)
        film.scrollLeft=item.offsetLeft-(film.clientWidth-item.offsetWidth)/2
      return
    }
    const n=checking()?checks:count
    const base=checking()?count:0
    const idx=checking()?s.v-count:inputs()?s.v:s.step-1
    if(film.dataset.page!==s.page){
      film.dataset.page=s.page
      film.replaceChildren()
      film.style.setProperty('--count',n)
      for(let i=0;i<n;i++){
        const f=first.frames[base+i]
        const b=button(film,null,()=>{
          if(checking())setCamera(base+i)
          else if(inputs())setCamera(i)
          else step(i+1)
        })
        const label=(checking()?'Check ':inputs()?'Reference ':'Step ')+(i+1)+' · '+longName(f.name)
        b.setAttribute('aria-label',label)
        b.title=label
        const photo=nativeFrame(turn,first,base+i,audit)
        const thumb=photo.thumb?originals(photo.thumb):data(f.images.source)
        thumbnail(b,thumb,angles(f.name))
        const num=el(b,'small',i+1)
        num.setAttribute('aria-hidden','true')
      }
    }
    const label=checking()?'Check photos':inputs()?'Reference photos':'Build steps'
    $('stripLabel').textContent=label
    film.setAttribute('aria-label',label)
    for(const [i,b] of [...film.children].entries()){
      active(b,i===idx)
      b.classList.toggle('done',!checking()&&!inputs()&&i<idx)
      b.classList.toggle('held',!checking()&&!inputs()&&s.pin&&i===s.v&&i!==idx)
      b.title=b.getAttribute('aria-label')+(inputs()?'':' · '+cameraRole(current,i+base))
    }
    const item=film.children[idx]
    const left=item.offsetLeft-film.offsetLeft
    if(left<film.scrollLeft||left+item.offsetWidth>film.scrollLeft+film.clientWidth)
      film.scrollLeft=left-(film.clientWidth-item.offsetWidth)/2
  }
  function labels(){
    const f=frame(),view=longName(f.name)
    document.body.dataset.page=s.page
    document.body.dataset.mode=inputs()?'images':s.mode
    document.body.dataset.source=srcType()
    $('desk').dataset.step=s.step
    $('desk').dataset.camera=f.name
    $('desk').dataset.before=s.before?'yes':'no'
    document.title=subject+' · '+pageLabel[s.page]+' · '+(inputs()?view:'Step '+s.step+' · '+longName(stage().name))+' · Thrum'
    for(const b of $('destinations').children)active(b,b.dataset.page===s.page)
    $('stageCount').textContent=inputs()?'Photo '+(s.v+1)+' of '+count:'Step '+s.step+' of '+count
    $('stageName').textContent=inputs()?view:longName(stage().name)
    if(front){
      $('stageCount').textContent=inputs()?'One photo':inspect()?'First hollow':'Front · Trial'
      $('stageName').textContent=inspect()?shownStop(stops,s).label:sensor()?.label||(inputs()?view:trial().label)
      document.title=subject+' · Front · '+$('stageName').textContent+' · Thrum'
    }
    $('stageTitle').title=inputs()?'Original reference photograph':tag(s.step)
    for(const [id,d] of [['backStep',-1],['nextStep',1]]){
      const i=(inputs()?s.v+1:s.step)+d
      const b=$(id)
      b.disabled=i<1||i>count
      b.title=(d===1?'Next':'Previous')+(inputs()?' photo':' step')
      b.setAttribute('aria-label',b.title)
      b.onclick=()=>inputs()?setCamera(i-1):step(i)
      if(front){
        const next=neighbour(d)
        b.disabled=next===undefined
        b.title=(d>0?'Next':'Previous')+(deck()?' map set':inspect()?' region':' trial')
        b.setAttribute('aria-label',b.title)
        b.onclick=()=>advance(next)
      }
    }
    const camera=$('cameraPicker')
    camera.hidden=inputs()||!!front
    caption(camera,checking()?'Check '+(s.v-count+1):s.pin?view:'Follow step')
    camera.title=checking()?'Check photo · '+view:s.pin?'Pinned camera · '+view:'Camera follows each new step'
    active(camera,s.pin&&!checking())
    const focus=focusTargets(source()).find(t=>t.id===s.region)
    caption($('focusPicker'),focus?focus.label.split(' on ')[0]:'Focus')
    $('focusPicker').title=focus?'Following '+focus.label.toLowerCase()+' across views':'Zoom to a region'
    active($('focusPicker'),!!focus)
    $('labelLeft').textContent=sensor()?(comparing()?s.peer==='target'?'Original':leftSensor().label:'Reference'):s.before?(front?baselineLabel():'Previous'):inputs()?'Original photo':s.aligned?'Aligned crop':s.crop&&mapVisible()?'Crop':'Reference'
    $('labelRight').textContent=sensor()?.label||(s.conflict?'Conflict':inputs()?(raw()?s.crop?'Crop':'Full frame':'Target'):s.err?metricNames[s.err]:
      s.mode==='errors'?'Outline errors':s.before?(front?trial().label:'Current'):'Sculpt')
    const mapStage=$('mapStage')
    mapStage.hidden=!mapVisible()||checking()||!digest(detailBank)
    if(inputs())$('resultInfo').after(mapStage)
    else $('imageInfo').after(mapStage)
    const reviewMap=!!front&&!inputs()&&mapVisible()
    mapStage.setAttribute('aria-label',reviewMap?'Prediction source':'Map stage')
    $('mapHelp').hidden=!reviewMap
    $('edgeCheck').hidden=!canTrace()
    active($('edgeCheck'),!!s.edge)
    $('edgeChoice').hidden=!s.edge
    $('edgeChoice').value=s.edge||'photo'
    $('stripLabel').hidden=reviewMap||!!s.edge
    if(reviewMap)$('labelLeft').textContent='Prediction'
    $('fitInput').textContent=reviewMap?'Body':front?'Scored':'Target'
    $('fitInput').title=originalsAvailable()&&!s.masked?'Full body prediction with every saved sample':'Whole-body map on the scoring grid. Missing samples appear black.'
    $('maskMap').hidden=!originalsAvailable()||!!check
    const visibility=$('displayMask')
    visibility.hidden=!originalsAvailable()||!check
    visibility.querySelector('[value=score]').hidden=!front?.nativeMaps?.items[s.crop?s.region:'frame']?.scoreMask
    visibility.dataset.selection=visibility.value=s.edge?'margin':s.masked?'legacy':s.scored?'score':s.backdrop?'all':'photo'
    active($('maskMap'),!!s.masked)
    $('alignedMap').textContent='Rotated'
    $('prediction').hidden=!inputs()||!!sensor()
    active($('prediction'),s.raw)
    const showAligned=!inputs()&&channel()==='normal'&&!!alignedCrop()
    $('alignedMap').hidden=!showAligned
    $('localMap').textContent=reviewMap?'Close-up':'Crop'
    $('localMap').title='Model prediction from this part of the same photograph'
    $('alignedMap').title='The same close-up with one rotation to match the body camera'
    active($('alignedMap'),!!s.aligned)
    active($('localMap'),s.crop&&!s.conflict&&!s.aligned)
    $('conflict').hidden=!inputs()||channel()!=='normal'||!detailSample()
    active($('conflict'),s.conflict)
    active($('fitInput'),!raw()||!!nativeMap()&&!s.crop)
    if(sensors){
      $('leftMap').hidden=!sensor()
      $('leftMap').value=s.against?'map-'+s.against:comparing()?(s.peer==='target'?'target':'same'):''
      $('mapPixels').hidden=!sensor()
      for(const id of ['localMap','fitInput'])$(id).hidden=!!sensor()
      if(sensor())$('conflict').hidden=true
    }
    const area=$('area')
    area.hidden=inputs()
    if(front){
      area.querySelector('span').hidden=true
      area.querySelector('strong').textContent='Whole front'
    }else{
      area.querySelector('span').style.setProperty('--share',stage().share*100+'%')
      area.querySelector('strong').textContent=areaText(stage().share)+' fixed'
    }
    const stop=quality?.first
    const status=stop?.step?'Step '+stop.step+' needs work':'Inspect each view'
    const action=area.querySelector('b')
    action.textContent='Quality'
    el(action,'em',' · '+status)
    area.title=front?'Compare all front measurements':status+' · Review incoming views and the share of the final surface already fixed'
    const threshold=$('threshold')
    threshold.hidden=!s.err
    threshold.replaceChildren()
    if(s.err)limits[s.err].forEach((value,i)=>{
      const b=button(threshold,value,()=>commit({band:i}))
      active(b,s.band===i)
      b.title='Show errors larger than '+value
    })
    $('leftModes').hidden=inputs()&&!sensor()
    $('rightModes').setAttribute('aria-label',inputs()?'Predicted field':'Sculpt display')
    for(const b of $('leftModes').children){
      const k=b.dataset.kind
      b.hidden=sensor()?!['source','target'].includes(k)&&!leftSensor().images[k]:
        ['target','slope'].includes(k)||k==='before'&&s.step===1&&(!front||flow.run==='previous')
      active(b,k===(s.before?'before':srcType()))
      if(k==='target')b.title='Scored '+(s.field==='depth'?'depth':'normals')+' from the original front'
    }
    for(const b of $('rightModes').children){
      const k=b.dataset.kind
      b.hidden=sensor()?!sensor().images[k]:k==='slope'||(inputs()?k==='clay':k==='mask')
      active(b,k===mode())
    }
    $('otherModes').hidden=inputs()
    active($('otherModes'),Object.hasOwn(modes,s.mode))
    $('added').hidden=inputs()||s.step===1||!!s.err
    active($('added'),s.changes)
    $('actual').hidden=s.before
    $('leftTrial').hidden=!front||!s.before
    if(front&&s.before){
      const selector=$('leftTrial')
      selector.value=s.versus||'previous'
      for(const option of selector.options)option.disabled=option.value===flow.run||option.value==='contour'&&(!simple()||s.mode==='errors')
    }
    $('lighting').hidden=inputs()||!['clay','facets','support'].includes(s.mode)
    $('markerTools').hidden=!pinned()
    $('observation').title=$('observation').value=s.note||''
    $('hypothesis').title=$('hypothesis').value=s.cause||''
    $('stepInfo').textContent=s.conflict?'Full frame vs crop':checking()?'Excluded from every step':inputs()?(s.crop&&mapVisible()?'Crop from this same image':'One full-body image per angle'):
      (s.pin?'Viewing '+view+' · ':'')+(s.step===1?'Hollow front':s.step===count?'Closed shell':(s.step-1)+' earlier '+(s.step===2?'view':'views')+' locked')
    if(front)$('stepInfo').textContent=inputs()?'Same original in each trial':s.before?baselineLabel()+' vs '+trial().label:'Same photo · same camera'
    if(sensor())$('stepInfo').textContent=sensor().note
    left.hidden=!s.before
    right.hidden=inputs()
    ref.hidden=s.before||(!inputs()&&raw())
    const mapPanel=figures[Number(inputs())]
    if(field.parentElement!==mapPanel)mapPanel.append(field,modelDisplay)
    field.hidden=(!inputs()&&!raw())||matchNormals()
    field.style.imageRendering=s.feed==='coverage'?'pixelated':''
    modelDisplay.hidden=!matchNormals()
    figures[0].setAttribute('aria-label',s.before?baselineLabel()+' sculpt':'Reference image')
    figures[1].setAttribute('aria-label',inputs()?'Predicted field':'Current sculpt')
    for(const [i,fig] of figures.entries())fig.dataset.layer=i===0&&!s.before?srcType():mode()
    strip()
    if(reviewMap)$('stepInfo').textContent=mapHint()
    if(s.edge)$('stepInfo').textContent=edgeHint()
    frameLabels()
    stageLabels()
    referenceLabels()
  }
  function edgeHint(){
    if(s.edge==='difference')return check.trial?.contact?
      'Trial only · blue removes outside the mask · pink removes inside finger gaps · gold adds inside. Maps stay unchanged.':
      'Trial vs current sculpt · blue retracts outside the photo mask · gold extends inside it. The map stays unchanged.'
    return 'Gold traces '+({photo:'the native photo edge',previous:'the old display mask',sculpt:'the exported sculpt from the front',contour:'the trial mesh from the front'})[s.edge]+
      (mapVisible()&&!sourceStages?'. The outer strip shows predictions past the edge.':'. Switch outlines to check the same pixels.')
  }
  function mapHint(){
    if(check&&s.masked)return 'Old preview uses a different mask. Select Photo mask to return to the saved prediction.'
    if(s.scored)return 'Only measured samples inside the photo outline. Excluded measurements remain in the original file.'
    if(s.backdrop)return check?'All predictions, including the background. Photo mask hides the background.':
      'All values including background. Read maps lets you hide the background again.'
    if(!s.crop&&check&&nativeMap())return 'Whole-body prediction inside the photo outline. Scored only hides excluded points.'
    if(!s.crop)return nativeMap()?'Full body prediction inside the photo outline. Mask shows which points count toward the score.':
      'Whole-body scoring grid. Black includes excluded edges. The sculpt stays fixed.'
    if(channel()==='depth')return 'Close-up depth has its own grey scale. The same grey can mean a different distance in the body map.'
    if(s.aligned)return 'One '+Math.hypot(...alignedCrop().rotation).toFixed(2)+'° rotation matches the close-up to the body camera. The sculpt stays fixed.'
    return 'The model saw only this part of the photo. Its estimate can tilt relative to the body. The sculpt stays fixed.'
  }
  async function loadEdges(){
    if(contours)return
    const record=await manifest(data((check.trial?.paths||check.paths)+'.json'))
    const size=source().size
    const result={}
    for(const name of check.trial?['previous','photo','sculpt','contour']:['previous','photo','sculpt']){
      const path=record[name]
      if(!Array.isArray(path)||!path.length||path.length%4||
         !path.every((n,i)=>Number.isInteger(n)&&n>=0&&n<=size[i%2]))
        throw Error('Different native outline coordinates')
      result[name]=path
    }
    if(check.trial?.changes){
      for(const [name,key] of [['added','outward'],['removed','inward']]){
        const a=record[name]
        if(!Array.isArray(a)||a.length!==check.trial.regions.frame[key]||
           a.some((n,i)=>!Number.isSafeInteger(n)||n<0||n>=size[0]*size[1]||i&&n<=a[i-1]))
          throw Error('Different contour changes')
        result[name]=a
      }
      result.reopened=contourCuts(check.trial,size)
      if(result.reopened.length!==(record.reopened?.length||0)||
         result.reopened.some((n,i)=>n!==record.reopened[i]||!result.removed.includes(n)))
        throw Error('Different finger gap pixels')
    }
    contours=result
  }
  function paintEdges(r,w,h){
    traceOverlay.hidden=!s.edge
    if(!s.edge)return
    const path=contours[s.edge],size=source().size
    const dx=r.width/size[0],dy=r.height/size[1]
    const scale=window.devicePixelRatio||1
    traceOverlay.width=Math.round(w*scale)
    traceOverlay.height=Math.round(h*scale)
    const pen=traceOverlay.getContext('2d')
    pen.scale(scale,scale)
    if(nativeMap()){
      const [a,b,c,d]=nativeMap().box
      pen.beginPath()
      pen.rect(r.left+dx*a,r.top+dy*b,dx*(c-a),dy*(d-b))
      pen.clip()
    }
    if(s.edge==='difference'){
      for(const [name,colour] of [['removed','#009cf5'],['added','#ffb900'],['reopened','#ff569c']]){
        pen.fillStyle=colour
        for(const n of contours[name]){
          const x=r.left+(n%size[0])*dx,y=r.top+Math.floor(n/size[0])*dy
          if(x+dx>=0&&x<w&&y+dy>=0&&y<h)pen.fillRect(x,y,dx,dy)
        }
      }
      return
    }
    pen.beginPath()
    for(let i=0;i<path.length;i+=4){
      const x=r.left+path[i]*dx,y=r.top+path[i+1]*dy
      const u=r.left+path[i+2]*dx,v=r.top+path[i+3]*dy
      if(u<0||v<0||x>w||y>h)continue
      pen.moveTo(x,y)
      pen.lineTo(u,v)
    }
    pen.lineCap='round'
    pen.strokeStyle='rgba(25,15,0,.85)'
    pen.lineWidth=2.65
    pen.stroke()
    pen.strokeStyle='#ffdc7f'
    pen.lineWidth=1.25
    pen.stroke()
  }
  function clipMap(){
    const item=nativeMap()
    // Leave the actual preview untouched. Two black overlays can only
    // subtract light. Neither changing clip resamples the prediction.
    for(const [i,layer] of blockers.entries()){
      layer.hidden=!check||!item||unmasked()||i>0&&!s.scored
      if(!layer.hidden&&layer.parentElement!==figures[Number(inputs())])figures[Number(inputs())].append(layer)
      if(layer.hidden)continue
      layer.dataset.local=i===1&&scoreImage.naturalWidth===item.size[0]?'yes':'no'
      layer.style.maskImage='linear-gradient(white,white),url("'+(i?scoreImage:outline).src+'")'
      layer.style.maskMode='alpha,luminance'
      layer.style.maskComposite='exclude'
      layer.style.maskRepeat='no-repeat'
    }
    for(const node of [field,modelDisplay]){
      node.style.maskImage='none'
      if(check||!item||unmasked()||node.hidden)continue
      const [x,y,r,b]=item.box,[w,h]=source().size
      const layer=node.style
      layer.maskImage='url("'+outline.src+'")'
      layer.maskMode='luminance'
      layer.maskRepeat='no-repeat'
      layer.maskSize=(100*w/(r-x))+'% '+(100*h/(b-y))+'%'
      layer.maskPosition=(100*x/(w-r+x||1))+'% '+(100*y/(h-b+y||1))+'%'
    }
  }
  async function picture(element,src,name){
    if(element.getAttribute('src')===src&&element.complete&&element.naturalWidth)return
    element.alt=name
    element.src=src
    await element.decode()
    if(element.naturalWidth===0)throw Error('Missing '+name)
  }
  async function refresh(){
    const ticket=++serial
    ready=false
    $('desk').setAttribute('aria-busy','true')
    $('loadState').textContent=inputs()?'Loading reference…':'Loading step '+s.step+'…'
    const timer=setTimeout(()=>{if(ticket===serial&&!ready)$('loadState').hidden=false},140)
    try{
      const k=s.step
      const pin=s.qa||packageKey
      const against=front&&s.before?front.methods[s.versus||'previous']:null
      const [row,parent,qa,other]=await Promise.all([get(k),against?manifest(data(against.build+'.json')):k>1?get(k-1):null,
        digest(pin)?manifest(data(pin+'.json')):null,against?manifest(data(against.quality+'.json')):null])
      if(ticket!==serial)return
      current=checkRecord(flow,k,row,first)
      previous=parent&&(front?checkRecord(workflow(report,s.versus||'previous'),1,parent,first):checkRecord(flow,k-1,parent,first))
      quality=qa
      priorQuality=other
      if(other)qualityRecord(other,s.walk,flow,baseline(),parent,s.v)
      if(pin)auditFrame()
      mark(false)
      labels()
      const photo=source(),f=frame()
      const jobs=[]
      const maps=[]
      if(s.err){
        const compare=async (i,step,record)=>{
          const r=qualityRecord(front&&i===0?other:qa,s.walk,flow,step,record,s.v)
          const area=(front&&i===0?other:qa).windows?.[step.build]?.[f.name]?.[s.region]
          const joint=s.err==='allThree'
          maps[i]=await diagnostic(data(r.image),f,r,record.stats.views[f.name],s.err,s.band,
            ['pair','allThree'].includes(s.err)?data(r.pairImage):s.err==='fan'?data(r.fanImage):
            s.err==='normal'&&r.directions?data(r.directions.image):null)
          if(joint&&area?.valid)maps[i].window=jointWindow(maps[i].codes,maps[i].repeated,f.shape,area)
        }
        jobs.push(compare(1,stage(),current))
        if(s.before)jobs.push(compare(0,baseline(),parent))
      }
      if(srcType()!=='source'||photo.source!==original||s.before){
        original=pendingPhoto=unavailable=''
        targetZoom=0
        $('actual').disabled=false
      }
      windowMap=null
      if(raw()&&s.crop){
        if(!digest(detailBank))throw Error('Missing close-up record')
        const detail=await manifest(originals(detailBank+'.json'))
        if(ticket!==serial)return
        windowMap=cropRecord(photo,detail,f.name,s.region,channel())
        const stats=detailSample()
        if(s.conflict&&!stats)throw Error('Missing matching prediction comparison')
        if(stats&&(windowMap.stats.common!==stats.valid||
          stats.box.some((v,i)=>windowMap.stats.box[i]!==v)))
          throw Error('The disagreement map has a different crop')
        const fit=alignedCrop()
        if(fit&&!s.conflict){
          if(!stats||stats.crop!==fit.rawHits||stats.valid!==fit.count||stats.box.some((v,i)=>fit.box[i]!==v))
            throw Error('The rotated field belongs to another crop or sculpt')
          windowMap.key=channel()==='depth'?fit.depth:s.aligned?fit.aligned:fit.raw
        }
      }
      if(sensor()&&sensors.source!==photo.source)throw Error('Different front photo')
      if(windows(s).length&&sensors.size.some((n,i)=>n!==photo.size?.[i]))
        throw Error('Different window placement')
      const rawSide=s.split!=null?originalMap(front?.nativeMaps,s):null
      if(rawSide)jobs.push(picture(reveal.image,originals(rawSide.image),'Unmasked '+channel()))
      if(s.edge){
        if(!canTrace()||row.glb!==check.mesh||f.images.mask!==check.previous)
          throw Error('Different sculpt or outline from the edge check')
        jobs.push(loadEdges())
      }
      if(!ref.hidden&&!original){
        const target=s.field==='depth'?'depth':'normal'
        const src=comparing()?s.peer==='target'?data(f.images[target]):originals(leftSensor().images[s.peer]):data(f.images[srcType()])
        jobs.push(picture(ref,src,f.name+' · '+srcType()))
      }
      if(inputs()||raw()){
        const item=nativeMap()
        if(item&&!unmasked())jobs.push(picture(outline,data(s.edge&&!sourceStages?check.margin:front.nativeMaps.outline||f.images.mask),'Photo outline'))
        if(item&&s.scored)jobs.push(picture(scoreImage,data(item.scoreMask),'Scoring sample'))
        if(item&&windowMap&&windowMap.box.some((v,i)=>v!==item.box[i]-(i>1?item.box[i-2]:0)))
          throw Error('Different native crop placement')
        const src=s.ref&&s.field==='mask'?data(front.nativeMaps.outline):feed()?originals(feed().image):item?originals(item[s.aligned?'aligned':channel()]):sensor()?originals(sensor().images[s.field]):
          s.conflict?data(detailSample().image):raw()?originals(windowMap?.key||prediction(photo,channel())):data(f.images[s.field])
        jobs.push(picture(field,src,f.name+' · '+channel()))
      }
      if(!inputs()){
        now??=scene(right,fail)
        jobs.push(now.load(row))
      }
      if(s.before){
        prior??=scene(left,fail)
        if(comparingContour()){
          if(row.glb!==check.trial.base||s.mode==='errors')throw Error('Different contour comparison')
          jobs.push(prior.load({glb:check.trial.mesh,span:row.span,stats:{topology:check.trial.topology||row.stats.topology}}))
        }else jobs.push(prior.load(parent))
      }
      await Promise.all(jobs)
      if(ticket!==serial)return
      const wrongImage=(el,item)=>el.naturalWidth!==item.width||el.naturalHeight!==item.height
      if(feed()?wrongImage(field,{width:feed().size[0],height:feed().size[1]}):nativeMap()?wrongImage(field,{width:nativeMap().size[0],height:nativeMap().size[1]}):
         sensor()?wrongImage(field,sensor())||comparing()&&s.peer!=='target'&&wrongImage(ref,leftSensor()):
         windowMap?(field.naturalWidth*windowMap.box[3]!==field.naturalHeight*windowMap.box[2]):
         inputs()&&field.naturalWidth*f.shape[0]!==field.naturalHeight*f.shape[1])
        throw Error('This map does not match the reference crop')
      if(nativeMap()&&!unmasked()&&check&&wrongImage(outline,{width:source().size[0],height:source().size[1]}))
        throw Error('The photo mask has a different resolution')
      if(matchNormals())paintNormal(modelDisplay,field)
      reveal.show(rawSide,s.split,s.feed?stageDescriptions[s.feed][0]:s.scored?'Scored only':s.aligned?'Rotated':'Photo mask',channel()==='normal')
      clipMap()
      errors=maps
      ready=true
      $('loadState').hidden=true
      paint()
      if(s.panel==='quality')growth()
      if(s.panel==='details')await details(ticket)
      if(s.panel==='section')await crossSection(ticket)
      if(ticket!==serial)return
      $('desk').setAttribute('aria-busy','false')
      save()
    }catch(e){
      if(ticket===serial)throw e
    }finally{clearTimeout(timer)}
  }


  function menu(label,kind='choices'){
    const box=$('picker'),root=$('picks')
    $('pickTitle').textContent=label
    root.className=kind
    root.replaceChildren()
    box.showModal()
    return root
  }
  function option(root,label,click,selected=false){
    const b=button(root,label,()=>{$('picker').close();click()})
    active(b,selected)
    return b
  }
  function cameraMenu(){
    const root=menu(checking()?'Check photos':'Viewing angle','cameras')
    if(!checking())option(root,'Follow each step',()=>setCamera(s.step-1,true),!s.pin)
    const grid=el(root,'nav')
    first.frames.forEach((f,i)=>{
      if((i>=count)!==checking())return
      const b=option(grid,null,()=>setCamera(i),i===s.v)
      const photo=nativeFrame(turn,first,i,audit)
      thumbnail(b,photo.thumb?originals(photo.thumb):data(f.images.source),longName(f.name))
      el(b,'small',cameraRole(current,i))
    })
    el(root,'p',checking()?'These photographs stay outside the fit.':
      'Choose a camera to hold it still while you change steps.')
  }
  function focusMenu(local){
    const root=menu(local?'Inspect a prediction from this image':'Focus on a region')
    if(!local)option(root,'Whole body',()=>windows(s).length?
      change({...fitView(s),sensor:'',peer:'',against:''}):target(),!s.region&&s.z===1)
    const targets=focusTargets(source())
    for(const t of targets){
      if(local&&!Object.hasOwn(crops,t.id)||!available(s,t.id))continue
      option(root,t.label,()=>target(t,local||s.crop),s.region===t.id)
    }
    if(!targets.length)el(root,'p','This check has no registered landmarks. Zoom directly on the image.')
    else el(root,'p',windows(s).length?'The selected field uses one window at its original position. Whole body returns to the original target.':
      local?'Each crop uses pixels from the same photo. Compare its prediction with the scoring target at the same zoom.':
      'The region follows the estimated landmarks across angles. Check the hands where they overlap. Fit returns to the whole body.')
  }
  function showConflict(){
    if(!detailSample())return
    if($('inspector').open)$('inspector').close()
    change({...changePage(s,'inputs',count),panel:'',field:'normal',raw:false,crop:true,
      region:s.region,conflict:true,qa:s.qa||packageKey,band:2,source:'normal',mode:'normal'})
  }
  function displayMenu(){
    const root=menu('Inspect the surface')
    for(const [k,v] of Object.entries(modes)){
      const b=option(root,v,()=>fieldMode(k),s.mode===k&&!s.err)
      el(b,'small',legends[k])
    }
    if(quality)for(const [k,v] of Object.entries(metricNames)){
      const b=option(root,v,()=>fieldMode('errors',k),s.err===k)
      el(b,'small',({depth:'Where the surface is too close or too far away',
        normal:'Where triangle directions differ from the prediction',
        both:'Depth and direction at the same point',
        allThree:'Both depths and the normal at each point, with incompatible depths in red',
        fan:'Compare all triangles that meet at each sample',
        pair:'Where the original depth and repeated mean disagree'})[k])
    }
  }
  function lightingMenu(){
    const root=menu('Clay lighting','lighting')
    const row=el(root,'label','Direction')
    const output=el(row,'output',s.light+'°')
    const range=el(row,'input')
    Object.assign(range,{type:'range',min:-180,max:180,value:s.light})
    range.setAttribute('aria-label','Direction')
    range.oninput=()=>{output.value=range.value+'°';move({...s,light:+range.value})}
    button(root,'Reset light',()=>{range.value=35;range.oninput()})
  }
  function placeDrawer(){
    const box=$('inspector')
    const wide=roomForInspector.matches&&simple()&&s.panel==='details'
    if(box.open&&box.matches(':modal')===wide)box.close()
    box.classList.toggle('reading',wide)
    if(wide)active($('detailsOpen'),true)
    else $('detailsOpen').removeAttribute('aria-pressed')
    $('drawerCopy').hidden=!s.panel||wide
    if(!box.open)wide?box.show():box.showModal()
  }
  function drawer(title){
    const box=$('inspector'),root=$('inspectBody')
    $('inspectTitle').textContent=title
    const nav=$('inspectTabs')
    nav.hidden=!simple()||!s.panel
    if(!nav.hidden)for(const b of nav.children){
      active(b,b.dataset.panel===s.panel)
      b.disabled=b.dataset.panel==='section'&&(!front.sections||!!orbit())
      b.title=b.disabled?'Return to the front to inspect a section':''
    }
    root.replaceChildren()
    placeDrawer()
    box.scrollTop=0
    return root
  }
  function info(root,label,value){
    const row=el(root,'div',null,'measure')
    el(row,'span',label)
    el(row,'strong',value)
    return row
  }
  async function crossSection(ticket){
    const t=front.sections,point=pinned()?[s.mx,s.my]:[s.x+.5,s.y+.5]
    const nearby=sectionGrid(t,point,s.region)
    const cut=s.cut||(nearby?'crop-y':'frame-x')
    const [scope,axis,style]=cut.split('-')
    const part=scope==='crop'&&nearby||'frame',vertical=axis==='y',fold=!!style
    const widths={fine:2,fold:4,broad:6}
    sectionLine=null
    for(const bar of guides)bar.hidden=true
    const root=drawer('Cross section')
    const local=part!=='frame',split=scope==='pairs'
    const currentScope=local?'crop':split?'pairs':'frame'
    const names={head:'Head',hand0:'Left hand',hand1:'Right hand',foot0:'Right foot',foot1:'Left foot'}
    const rerun=(which,along,span=style)=>commit({cut:which+'-'+along+(span?'-'+span:'')})
    const bar=el(root,'nav',null,'sectionControls')
    active(button(bar,'Body depths',()=>rerun('frame',axis)),!local&&!split)
    if(nearby)active(button(bar,names[nearby]+' normals',()=>rerun('crop',axis)),local)
    if(t.offsets)active(button(bar,'Check passes',()=>rerun('pairs',axis)),split)
    const dir=el(root,'nav',null,'sectionControls')
    for(const [k,label] of [['x','Horizontal'],['y','Vertical']]){
      active(button(dir,label,()=>rerun(currentScope,k)),vertical===(k==='y'))
    }
    const measure=el(root,'nav',null,'sectionControls')
    for(const [short,label] of [[false,'Height'],[true,'Local relief']]){
      active(button(measure,label,()=>rerun(currentScope,axis,short?style||'fold':'')),fold===short)
    }
    if(fold){
      const size=el(measure,'select')
      size.setAttribute('aria-label','Relief span')
      for(const [key,radius] of Object.entries(widths)){
        const mm=(2*radius*t.grids[part].pitchMm).toFixed(2)
        el(size,'option',mm+' mm').value=key
      }
      size.value=style
      size.onchange=()=>rerun(currentScope,axis,size.value)
    }
    const note=el(root,'p','Reading the saved profile…')
    const read=g=>sectionSamples(g,part,point,vertical,token=>manifest(data(token+'.json')),24,split&&g===t)
    const [trace,old]=await Promise.all([read(t),fold&&t.prior&&(joint||banks||refined||part!=='head')?read(t.prior):null])
    if(ticket!==serial||s.panel!=='section')return
    sectionLine=fold&&trace?sectionRelief(trace,widths[style],old):trace
    paint()
    const mid=trace?.mid
    const location=pinned()?'Mark':'View centre'
    note.textContent=trace?location+' · '+(local?names[part]+' crop':'Body grid')+' · Pixel '+trace.centre.join(', '):
      'The selected point is outside the saved photo.'
    if(split)el(root,'p','Diagnostic only. This compares two pairs of depth passes on the same photo and the same sampling grid. The sculpt and its scores are unchanged.','frontHint')
    if(mid?.z!=null){
      const format=x=>x==null?'No hit':(x>0?'+':'')+x.toFixed(3)+' mm'
      const angle=x=>x.toFixed(2)+'°'
      const stats=el(root,'div',null,'sectionStats')
      if(fold){
        if(sectionLine.curves.surface){
          const {curves,radius}=sectionLine
          sectionPlot(stats,sectionLine)
          const labels={surface:'Sculpt',prior:'Prior sculpt',normal:local?'Close crop':'From normals',
            wide:'Wider crop',first:'First depth',mean:'Mean depth',even:'Passes 1 + 3',odd:'Passes 2 + 4'}
          for(const [k,q] of Object.entries(curves))info(stats,labels[k],format(q[radius]))
        }else el(stats,'p','No continuous section here. Choose Height or mark a point farther from the edge.','warning')
      }else sectionPlot(stats,trace)
      if(!local&&!fold){
        const a=split?mid.even:mid.first,b=split?mid.odd:mid.mean
        info(stats,split?'Sculpt minus passes 1 + 3':'Surface minus first depth',format(mid.z-a))
        info(stats,split?'Sculpt minus passes 2 + 4':'Surface minus four-offset mean',format(mid.z-b))
        const gap=Math.abs(a-b)
        info(stats,'Depths apart',gap.toFixed(3)+' mm')
        if(split){
          info(stats,'Original depths apart',Math.abs(mid.first-mid.mean).toFixed(3)+' mm')
          info(stats,'Resampling shift in mean',format(mid.matched-mid.mean))
          info(stats,'Original weight kept',(100*mid.support).toFixed(2)+'%')
        }
        if(gap>2.001)el(stats,'h3','No depth can be within 1 mm of both readings here.','warning')
      }
      info(stats,'Triangle vs '+(local?'aligned crop':'body normal'),angle(mid.angle))
      if(local)info(stats,'Triangle vs aligned wider crop',angle(mid.wide))
      if(mid.edge)el(stats,'p','This point is close to an open edge. Start a few samples farther in to integrate a direction.')
      if(fold)el(root,'p','Each curve measures the centre against the line joining its own ends. '+
        'Positive means a ridge toward the camera. Negative means a dip. The span is '+
        (2*sectionLine.radius*trace.pitch).toFixed(2)+' mm at the reference plane. '+
        'A missing value or an open edge rules out that curve.')
      else el(root,'p','Higher means closer to the camera. Zero is the surface at the centre tick. '+
        (vertical?'Read from top to bottom.':'Read from left to right.')+
        ' Each grid step spans '+trace.pitch.toFixed(3)+' mm at the reference plane.')
      if(split)el(root,'p','Each pair uses two different horizontal offsets. Both are registered to the body field. Matching the grid changes how much the edges count. Agreement between these pairs cannot verify the true surface.')
      else if(!fold)el(root,'p',local?
        'Both normal predictions start at the same surface height. Their slopes test the shape of the fold. The wider prediction was held out of the fit. Both use the same photo.':
        'Normal slopes start on the mesh at the centre. The two depth estimates retain their own heights. The first is also one of the four readings in the mean.')
      el(root,'p','Gaps mark missing samples or open edges. A grazing normal stops its trace. These plotted values are rounded. Quality uses the original precision.')
    }else{
      el(root,'h3',mid?'No triangle here':'Outside the measured samples','warning')
      el(root,'p',local?'Try Body depths or mark a point inside the measured crop. The local comparison excludes the edge of the colour mask.':
        'Mark a point on the visible surface to see depth and direction at that point.')
    }
    const choose=el(root,'nav',null,'sectionControls')
    button(choose,pinned()?'Move mark':'Mark another spot',()=>{
      $('inspector').close()
      mark(true)
    })
  }

  function sectionPlot(root,trace){
    const {curves,radius}=trace
    const style={surface:['Sculpt','#a4ffe2'],prior:['Prior sculpt','#ff867a'],normal:[trace.local?'Close crop':'From normals','#f5ae5d'],
      wide:['Wider crop','#d6aeff'],first:['First depth','#78bcff'],mean:['Mean depth','#ed9bd6'],
      even:['Passes 1 + 3','#78bcff'],odd:['Passes 2 + 4','#ed9bd6']}
    const card=el(root,'div',null,'sectionChart')
    const draw=(name,attrs,parent=card)=>{
      const node=document.createElementNS('http://www.w3.org/2000/svg',name)
      for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v)
      parent.append(node)
      return node
    }
    const svg=draw('svg',{viewBox:'0 0 392 232',role:'img','aria-label':trace.relief?'Relief in millimetres relative to each chord':'Height in millimetres relative to the centre of the sculpt'})
    const all=Object.values(curves).flat().filter(Number.isFinite)
    const low=Math.min(-.05,...all),high=Math.max(.05,...all),span=high-low
    const x=i=>60+320*i/(2*radius),y=v=>15+174*(high-v)/span
    const line=(x1,y1,x2,y2,stroke)=>draw('line',{x1,y1,x2,y2,stroke},svg)
    const text=(x,y,label,anchor='middle')=>{draw('text',{x,y,'text-anchor':anchor},svg).textContent=label}
    for(const v of [low,0,high]){
      line(x(0),y(v),x(2*radius),y(v),v?'#2a4145':'#547070')
      if(!v||Math.abs(y(v)-y(0))>14)text(52,y(v)+4,v?v.toFixed(span<2?2:1):'0','end')
    }
    text(18,103,'mm')
    for(const i of [0,radius,2*radius]){
      line(x(i),12,x(i),193,i===radius?'#d7e3dd':'#2a4145')
      text(x(i),209,i===radius?'Centre':String(i-radius),!i?'start':i===radius?'middle':'end')
    }
    text(x(radius),228,trace.vertical?'Grid steps down':'Grid steps right')
    const key=el(card,'div',null,'sectionKey')
    for(const id of ['first','mean','even','odd','normal','wide','prior','surface']){
      const values=curves[id]
      if(!values?.some(Number.isFinite))continue
      const [label,color]=style[id]
      const path=values.map((v,i)=>{
        if(v==null)return ''
        const continuous=i&&values[i-1]!=null&&!trace.rows[i].edge&&!trace.rows[i-1].edge
        if(!continuous)draw('circle',{cx:x(i),cy:y(v),r:1.55,fill:color},svg)
        return (continuous?'L':'M')+x(i)+','+y(v)
      }).join('')
      draw('path',{d:path,stroke:color,fill:'none','stroke-width':id==='surface'?2.4:1.65,
        'stroke-dasharray':id==='normal'?'5 3':id==='wide'?'2 3':'none'},svg)
      if(values[radius]!=null)draw('circle',{cx:x(radius),cy:y(values[radius]),r:3.3,fill:color,stroke:'#111b1c'},svg)
      const title=el(key,'span',label)
      title.style.color=color
      if(id==='wide'||id==='normal')title.className='dashed'
    }
  }

  function shortcuts(){
    const root=drawer('Review controls')
    for(const [title,action] of [
      ['Previous or next step','←   →'],['Show or hide new area','A'],['Compare with previous','B'],
      ['Matched depth / normals','D / N'],['Photo and clay / outline errors','C / E'],
      ['Mark a spot','M'],['Fit and reset angle','F'],['Zoom','Scroll or + / −'],
      ['Pan both panels','Drag photo or Shift-drag'],['Orbit the sculpt','Drag sculpt'],
      ['Return to the same close-up','Double-click sculpt'],
      ['Show controls','?'],['Close or cancel','Esc']])info(root,title,action)
    el(root,'p','A mark records a screen position. Select “Added in step” to revisit the first export with the triangle under that point on the current sculpt. Orbiting changes the triangle under the mark.')
    el(root,'p','Add a description, then copy the link to share this view. The link includes your notes.')
  }
  function areaText(value){
    if(value<1&&value>.99995)return '>99.99%'
    return (value*100).toFixed(value===1?0:2)+'%'
  }
  function windowChecks(root){
    const wider=front.wider??front.consistency,check=wider[flow.run]
    const region=Object.hasOwn(check.regions,s.region)?s.region:'head'
    const controls=check.regions[region]
    const parts=focusTargets(source()).filter(p=>Object.hasOwn(check.regions,p.id))
    const selected=parts.find(p=>p.id===region)
    if(!selected)return
    el(root,'h3','Wider crop · '+selected.label)
    const bar=el(root,'nav',null,'bands')
    for(const part of parts){
      const b=button(bar,part.label,()=>change(followRegion({...fitView(s),panel:'quality',
        mx:null,my:null,cause:'',note:''},part.id,source())))
      active(b,part.id===region)
    }
    el(root,'p','A wider crop of the same photo stayed out of every fit. Compare normals within 5° before and after a '+controls.tilt.toFixed(1)+'° correction to the crop’s tilt. All trials use the same correction.')
    const table=el(root,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Raw','Aligned','Missed'])el(head,'th',text)
    for(const run of front.order){
      const line=el(table,'tr'),v=wider[run].regions[region]
      if(run===flow.run)line.setAttribute('aria-current','step')
      const jump=()=>{
        $('inspector').close()
        chooseMethod(run,followRegion({...fitView(s),run,mode:'normal',source:'normal',err:'',
          crop:false,raw:false,panel:'',mx:null,my:null,cause:'',note:'',
          before:run!=='previous',versus:'previous'},region,source()))
      }
      button(el(line,'th'),front.methods[run].label,jump)
      for(const field of ['raw','aligned'])el(line,'td',areaText(v[field]/v.count))
      el(line,'td',number(v.missing))
    }
    el(root,'p',number(controls.count)+' test rays. Misses count against both scores. Select a trial to inspect its visible normals. Agreement here measures consistency within one photo.')
    if(front.wider){
      info(root,'Median angle after alignment',controls.median.toFixed(2)+'°')
      info(root,'Direction change over 12 pixels',controls.cosine.toFixed(3))
      el(root,'p','A value near 1 means the mesh turns in the same direction as the wider crop. The two predictions share a photograph and model. This check cannot prove the true shape.')
      button(root,'Inspect the local normals',()=>{
        $('inspector').close()
        change(followRegion({...changePage(s,'inputs',count),sensor:'',against:'',peer:'',field:'normal',
          crop:true,raw:false,panel:'',mx:null,my:null,cause:'',note:''},region,source()))
      })
      return
    }
    button(root,'Compare the two crops',()=>{
      $('inspector').close()
      change(followRegion({...changePage(s,'inputs',count),sensor:'wide',against:'tile',
        peer:'normal',field:'normal',crop:false,raw:false,panel:'',mx:null,my:null,cause:'',note:''},region,source()))
    })
    if(region==='head'){
      info(root,'Lower lid turn',check.lid.toFixed(1)+'°')
      info(root,'Median relief at '+check.relief.centre.n+' dark spots',check.relief.centre.median.toFixed(2)+' µm')
      el(root,'p','The spot test detects a tendency to dent the surface under dark colour. It cannot verify pores.')
    }
    const a=link(root,'Inspect sampling at the arm ↗','?walk='+front.sampling+
      '&run=folds&page=inputs&sensor=self&peer=depth&against=observed&field=depth&region=torso&x=0.1276634&y=-0.2076231&z=18')
    a.className='samplingLink'
  }
  function turnEvidence(root){
    const group=el(root,'details',null,'coverCheck')
    const {steep}=front.pairs
    el(group,'summary','Folds · which measurement agrees?')
    el(group,'p','Some bends gain detail and move further from the full frame. These counts cover only pixels that first exceeded 25° in Shared turns. The values show median errors against the same wider crop after one fixed rotation.')
    for(const [name,title] of [['eyes','Eyes'],['mouth','Mouth'],['hand0','Hand A'],['hand1','Hand B']]){
      const r=steep[name]
      const angle=id=>r.methods[id].aligned.toFixed(1)+'°'
      info(group,title+' · '+number(r.n),angle('midpoints')+' → '+angle('bends'))
    }
    el(group,'p','Edge midpoints → Shared turns. Lower is closer. The crop supports the mouth more clearly than the hands. Both predictions share a photograph.')
    const bar=el(group,'nav',null,'bands')
    for(const [label,x,y,z] of [['Compare lips',.001,-.3585,22],['Compare lids',-.0250355,-.397017,23]]){
      button(bar,label,()=>{
        $('inspector').close()
        chooseMethod('bends',{...probeView(front,'lid'),x,y,z,versus:'midpoints'})
      })
    }
  }
  function foldEvidence(root){
    const group=el(root,'details',null,'coverCheck')
    const {folds,geometry,probes,changes}=front.pairs
    const id=front.choice
    const [w,h]=front.sensors.size
    const [a,b,y]=probes[0]
    const view={...probeView(front,'lid'),region:'hand0',x:(a+b)/(2*w)-.5,y:(y+.5)/h-.5,z:38}
    el(group,'summary','Knuckle folds · is more geometry useful?')
    el(group,'p','The first two lines on this finger were picked in colour. Compare the signed bend across each at four source pixels. The values express a change of the vertical normal component in small-angle degrees.')
    for(const [key,label] of [['whole','Full frame'],['tight','Tight crop'],['wide','Wider crop'],
                              ['fixed','Fixed outline'],['local','Local planes'],['split','Finer folds']]){
      info(group,label,folds[key].short.slice(0,2).map(n=>n.toFixed(2)+'°').join('  ·  '))
    }
    if(changes){
      for(const key of ['facing','lines']){
        info(group,front.methods[key].label,folds[key].short.slice(0,2).map(n=>n.toFixed(2)+'°').join('  ·  '))
      }
    }
    const v=geometry[id]
    el(group,'p',front.methods[id].label+' uses '+number(v.added)+' extra vertices over five regions. All '+number(v.boundaryVertices)+
      ' open edge vertices stay fixed. No outline pixels changed. The two crops share one photograph. Agreement here cannot establish the true depth of the creases.')
    const bar=el(group,'nav',null,'bands')
    button(bar,'Compare knuckle',()=>{
      $('inspector').close()
      chooseMethod(id,{...view,versus:changes?'fixed':'local'})
    })
    button(bar,'Check hand map',()=>{
      $('inspector').close()
      chooseMethod(id,{...view,mode:'normal',source:'normal',before:false,versus:'',crop:true})
    })
    if(!changes)return
    const [start,end,row]=probes[3]
    el(group,'p','On another finger the wider crop gives '+folds.wide.short[3].toFixed(2)+
      '° and '+front.methods[id].label+' gives '+folds[id].short[3].toFixed(2)+'°. Check the side of the finger before trusting that line.')
    button(group,'Inspect other finger',()=>{
      $('inspector').close()
      chooseMethod(id,{...view,x:(start+end)/(2*w)-.5,y:(row+.5)/h-.5,before:false,versus:''})
    })
    const study=el(root,'details',null,'coverCheck')
    el(study,'summary','Local detail · five regions')
    el(study,'p','Median error in how fast the normals change across a fold. The two crops must agree on a strong bend first. The comparison uses the wider crop. Lower is closer.')
    el(study,'p','Fixed outline → '+trial().label+' · small-angle degrees')
    const current=changes[flow.run]
    let n=0,miss=0,quiet=0,clear=0
    for(const [k,name] of [['head','Face'],['hand0','Hand A'],['hand1','Hand B'],['foot0','Foot A'],['foot1','Foot B']]){
      const r=current[k].repeated
      n+=r.count
      miss+=r.count-r.seen
      clear+=current[k].quiet.within2
      quiet+=current[k].quiet.count
      info(study,name+' · '+number(r.count),changes.fixed[k].repeated.median.toFixed(2)+'° → '+r.median.toFixed(2)+'°')
    }
    el(study,'p',number(n)+' repeated bends sampled. '+number(miss)+' missing. In the '+number(quiet)+
      ' quieter samples, '+areaText(clear/quiet)+' stay within 2°. The same image supplies both predictions.')
    const spots=front.relief.methods[flow.run].spots.centre
    info(study,'Forehead · median relief',spots.median.toFixed(2)+' µm')
    button(study,'Check forehead dents',()=>{
      $('inspector').close()
      chooseMethod(id,{...probeView(front,'forehead'),versus:'split'})
    })
  }
  function jawEvidence(root){
    const j=front.jaw,{strip,follow}=j.methods
    const group=el(root,'details',null,'coverCheck')
    el(group,'summary','Under the chin · compare the join')
    el(group,'p','The full frame and tight head both show a drop below the chin. The narrow join is inferred. Orbit the mesh to check for ridges.')
    const bar=el(group,'nav',null,'bands')
    for(const [label,yaw,versus] of [['Compare jaw',0,'paired'],['Rotate jaw',35,'strip']]){
      button(bar,label,()=>{
        $('inspector').close()
        chooseMethod('follow',{...probeView(front,'jaw'),yaw,versus})
      })
    }
    const selected=j.methods[flow.run]??follow
    const label=selected===follow?front.methods.follow.label:trial().label
    el(group,'p',label+' · '+number(selected.points)+' measured points near the jaw. All counts here use 1 mm and 5°.')
    info(group,'Both',number(selected.both)+' / '+number(selected.points))
    info(group,'Directions over 25°',number(selected.angleOver25))
    info(group,'Both including the outer edge',number(selected.extended.both)+' / '+number(selected.extended.points))
    info(group,'Wider head at 5°',number(selected.raw.within5)+' / '+number(selected.raw.count))
    info(group,'After the same rotation',number(selected.aligned.within5)+' / '+number(selected.aligned.count))
    el(group,'p','Across the join, the 95th percentile of the angle to the traced curve drops from '+
      strip.tangentDegrees[1].toFixed(2)+'° to '+follow.tangentDegrees[1].toFixed(2)+
      '°. The '+number(follow.inferred)+' new vertices have no measured support. The native outline is unchanged from Closer range.')
  }
  function faceEvidence(root){
    const r=front.relief,{locally,confirm,joint}=r.methods
    const local=(front.optics?r.methods.detail:locally).spots.centre
    const kept=(front.optics?r.methods.narrow:confirm).spots.centre
    const lid=row=>row.eyes.leftLower.degrees.toFixed(1)+'°'
    el(root,'h3',front.balance?'How much facial detail survives?':'Why keep Supported turns?')
    if(front.optics){
      el(root,'p','At '+local.n+' dark forehead spots, Long reach gives '+local.negative+
        ' small dents and Short reach gives '+kept.negative+'. Across the same 12 pixels at the upper lid margin, the surface turns '+
        lid(r.methods.body)+' with Body only and '+lid(r.methods.narrow)+' with Short reach.')
    }else el(root,'p','Local directions put a small dent under '+local.negative+' of '+local.n+
      ' dark spots on the forehead. Requiring a turn in the full frame cuts that to '+kept.negative+
      '. The upper lid margin still bends '+lid(confirm)+' across 12 pixels, up from '+lid(joint)+' in the first combined fit.')
    if(front.balance){
      const current=r.methods[flow.run]
      el(root,'p',trial().label+' has '+current.spots.centre.negative+' of '+local.n+
        ' negative spots and a '+lid(current)+' turn at the upper lid margin.')
    }
    const bar=el(root,'nav',null,'bands')
    for(const [id,title] of [['forehead','Compare forehead'],['lid','Compare eyelid']]){
      button(bar,title,()=>{
        $('inspector').close()
        const out=probeView(front,id)
        chooseMethod(front.balance&&flow.run!=='previous'&&flow.run!==out.versus?flow.run:front.choice,out)
      })
    }
    el(root,'p','These are checks for colour leaking into shape. The photograph cannot verify individual pores.')
    const orig=front.contradictions[1],offset=r.offsetChecks[1],meas=r.methods[flow.run]
    el(root,'h3','Why is the front still open?')
    el(root,'p','If every original grid depth stays within 1 mm, '+number(orig.incompatible)+' of '+number(orig.inside)+
      ' interior samples cannot reach 5° on any incident triangle. With the four-offset mean this check flags '+
      number(offset.incompatible)+'. Splitting cells or accepting a depth miss changes the constraint.')
    info(root,'Within 1 mm of the four readings’ mean',areaText(meas.height.offset.within1/meas.height.valid))
  }
  function coverChecks(root){
    const {models,observed,grid}=front.edges
    const readings=models[flow.run].readings
    const parts=['Upper','Left','Right','Waist','Lower'].filter(k=>Object.hasOwn(observed,k))
    const group=el(root,'details',null,'coverCheck')
    group.open=s.region==='torso'
    el(group,'summary','Cover edges · compare both sides')
    el(group,'p','Select an edge to inspect it in the photo and clay. Each pair shows how far the normal turns across the edge and nearby. Left and right follow the image.')
    const table=el(group,'table',null,'accuracy'),header=el(el(table,'thead'),'tr')
    for(const name of ['Edge','Prediction','Sculpt'])el(header,'th',name)
    const format=v=>v?v.turn.edge.toFixed(1)+'° / '+v.turn.nearby.toFixed(1)+'°':'Unmeasured'
    for(const k of parts){
      const tr=el(table,'tr')
      button(el(tr,'th'),k+' ↗',()=>{
        $('inspector').close()
        chooseMethod(flow.run,coverView(front,k))
      })
      el(tr,'td',format(observed[k]))
      el(tr,'td',format(readings[k]))
    }
    el(group,'p','Measured over four pixels on the '+grid.join(' × ')+' grid, with samples eight pixels to either side. A large turn can follow a real fold or a colour edge. Neither establishes the shape underneath.')
  }
  function adjacentChecks(root){
    const group=el(root,'details',null,'coverCheck')
    const fans=front.pairs.fans,r=fans[flow.run],b=s.band
    const v=trial().valid
    el(group,'summary','Adjacent triangles · '+areaText(r.all[b]/v)+' all pass')
    el(group,'p','Several triangles meet on a ray. The usual score samples the first one hit. A tiny change in projection can switch that choice. Test every incident triangle against the same normal at '+limits.normal[b]+'.')
    info(group,'All pass',areaText(r.all[b]/v))
    info(group,'Mixed results',number(r.any[b]-r.all[b]))
    info(group,'None pass',number(front.pairs.methods[flow.run].covered-r.any[b]))
    info(group,'Original depth and all directions',areaText(r.joint[b]/v))
    info(group,'Both depths and all directions',areaText(r.three[b]/v))
    info(group,'Mean depth and first direction',areaText(r.repeat[b]/v))
    if(r.diagonal){
      const a=r.diagonal
      el(group,'p','All '+number(a.fixed)+' vertices stay fixed. '+number(a.flipped)+' of '+number(a.cells)+
        ' intact squares change diagonal. The biggest change at a square centre is '+a.crossingMm[2].toFixed(3)+' mm.')
      info(group,'Inside triangles · second grid',areaText(r.dense.within[b]/r.dense.count))
      info(group,'Variable depth · same grid',areaText(fans.cycle.dense.within[b]/r.dense.count))
    }else if(r.protected){
      el(group,'p','The five close-ups and open edges stay fixed. Only '+number(r.active)+' points on the rest of the front can move.')
      info(group,'All pass in that area',areaText(r.every[b]/r.active))
      if(r.moveMm)info(group,'Median / 95th movement',r.moveMm.slice(0,2).map(x=>x.toFixed(3)).join(' / ')+' mm')
    }
    const bar=el(group,'nav',null,'bands')
    button(bar,'Inspect adjacent triangles',()=>{
      $('inspector').close()
      fieldMode('errors','fan')
    })
    button(bar,'Compare torso',()=>{
      $('inspector').close()
      chooseMethod(front.choice,{...probeView(front,'lid'),region:'torso',x:.012,y:-.09,z:5.5,
        versus:fans.corner?'cycle':'lines',mode:'errors',err:'fan',band:b})
    })
  }
  function scalpComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck scalpDetail')
    group.open=true
    el(group,'summary','Scalp · spikes in the outline')
    const bar=el(group,'nav',null,'bands')
    function show(extra={},run=front.choice){
      $('inspector').close()
      chooseMethod(run,{...probeView(front,'lid'),region:'head',x:.0423,y:-.448,z:22,
        versus:'opening',before:true,mode:'clay',err:'',band:0,light:-60,yaw:55,pitch:0,
        source:'source',crop:false,...extra})
    }
    button(bar,'Turn 55°',()=>show())
    button(bar,'Tight outline',()=>show({},'captaut'))
    button(bar,'Source normals',()=>show({yaw:0,mode:'normal',source:'normal',before:false}))
    button(bar,'Depth errors',()=>show({yaw:0,mode:'errors',err:'depth'}))
    el(group,'p','Look at the pointed steps where the scalp turns away. The original photograph fixes their position in front view. Their depth is inferred.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Edge','Inside','Kept'])el(head,'th',text)
    for(const name of focused){
      const o=fans[name].scalp,tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',name==='opening'?'Before':front.methods[name].label)
      for(const value of [o.sharp,o.faces.large,o.faces.kept])el(tr,'td',number(value))
    }
    const key=fans[flow.run]?.scalp?flow.run:front.choice
    const t=fans[key].scalp,b=fans.opening.scalp
    el(group,'p','Edge counts turns over 25° at '+number(t.count)+' points. Inside counts turns more than 5° sharper than both head predictions on '+
       number(t.faces.pairs)+' pairs. Lower is better for both. Kept counts bends matching both predictions within 2° of the wider crop.')
    el(group,'p',(key==='opening'?'Before':front.methods[key].label)+' · compared with the prior front')
    const pair=(a,b)=>number(a)+' → '+number(b)
    const mm=(a,b)=>a.toFixed(2)+' → '+b.toFixed(2)+' mm'
    info(group,'90th percentile spike',mm(b.spanMm[1],t.spanMm[1]))
    info(group,'Extra ridges in clay',pair(b.clay.large,t.clay.large))
    info(group,'Whole frame · 5°',pair(b.whole,t.whole))
    info(group,'Tight head · 5°',pair(b.crop,t.crop))
    info(group,'Wider head · original',pair(b.rawWide,t.rawWide))
    info(group,'Wider head · aligned',pair(b.wide,t.wide))
    info(group,'Worst first depth',mm(b.rays.firstMm[3],t.rays.firstMm[3]))
    info(group,'Reserved joint matches',pair(b.held.both,t.held.both))
    el(group,'p','Spike height measures departure from a line three edges each way. The wider head checks the same '+
       number(t.density.count)+' triangles before and after a camera tilt correction. The denser whole-frame field points away on '+
       number(t.density.back)+' of them.')
    el(group,'p','The reserved check uses two omitted depth offsets and the original normals at 1 mm and 5° on '+
       number(t.held.count)+' samples near the scalp. All estimates come from the same exposure.')
  }
  function openingComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck openingDetail')
    group.open=true
    el(group,'summary','Arm openings · outline and surface')
    const bar=el(group,'nav',null,'bands')
    function show(extra={},run=front.choice){
      $('inspector').close()
      chooseMethod(run,{...probeView(front,'lid'),region:'torso',x:.13379765,y:-.228006,z:22,
        versus:'headrange',before:true,mode:'clay',err:'',band:0,light:-60,yaw:45,pitch:0,
        source:'source',crop:false,...extra})
    }
    button(bar,'Right gap',()=>show())
    button(bar,'Left gap',()=>show({x:-.135,y:-.225,z:18,light:60,yaw:-45}))
    button(bar,'Source normals',()=>show({yaw:0,mode:'normal',source:'normal',before:false}))
    button(bar,'Strong outline',()=>show({},'rimtight'))
    button(bar,'Normal errors',()=>show({yaw:0,mode:'errors',err:'normal',band:2}))
    button(bar,'Depth errors',()=>show({yaw:0,mode:'errors',err:'depth'}))
    el(group,'p','Look at the lower ledge and the ribs above it. Forcing the edge into a smooth curve can sharpen the ridges just inside it. The back of this fold is hidden.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Edge','Inside','Kept'])el(head,'th',text)
    for(const name of focused){
      const o=fans[name].opening,tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',name==='headrange'?'Before':front.methods[name].label)
      for(const value of [o.sharp,o.flank.faces.large,o.flank.faces.kept])el(tr,'td',number(value))
    }
    const key=fans[flow.run]?.opening?flow.run:front.choice
    const t=fans[key].opening,b=fans.headrange.opening
    el(group,'p','Edge counts turns over 25° at '+number(t.count)+' points. Inside counts turns more than 5° sharper than both predictions on '+
      number(t.flank.faces.pairs)+' pairs of triangles near the rim. Lower is better for both.')
    el(group,'p','Kept counts how many of '+number(t.flank.faces.repeated)+' bends seen in both predictions survive within 2°. Higher is better.')
    el(group,'p',(key==='headrange'?'Before':front.methods[key].label)+' · compared with the prior front')
    const pair=(a,b)=>number(a)+' → '+number(b)
    info(group,'Extra ridges in clay',pair(b.flank.clay.large,t.flank.clay.large))
    info(group,'Torso crop matches · 5°',pair(b.flank.crop,t.flank.crop))
    info(group,'Large depth error · arm',b.rays.firstMm[3].toFixed(2)+' → '+t.rays.firstMm[3].toFixed(2)+' mm')
    info(group,'Depth and normal · arm',pair(b.rays.both,t.rays.both))
    info(group,'Reserved joint matches',pair(b.held.both,t.held.both))
    el(group,'p','Reserved checks the omitted depth pair and original directions at '+number(t.held.count)+
       ' disputed samples in a separate rebuild. The arm measurements cover '+number(t.rays.count)+' rays. Both use 1 mm and 5°.')
    el(group,'p','The denser field points away on '+t.density.back+' of '+t.density.count+
      ' triangles touching the rim. Another '+t.density.grazing+' are nearly edge-on. The fit uses the original full-frame normals.')
  }
  function patchComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck patchDetail')
    group.open=true
    el(group,'summary','Head depth and fine detail')
    const bar=el(group,'nav',null,'bands')
    function show(extra={},run=front.choice){
      $('inspector').close()
      chooseMethod(run,{...probeView(front,'lid'),region:'head',x:.001776,y:-.394886,z:6.5,
        versus:'arcs',before:true,mode:'clay',err:'',band:0,light:10,source:'source',crop:false,...extra})
    }
    button(bar,'Face in clay',()=>show())
    button(bar,'Eyelid normals',()=>show({mode:'normal',source:'normal',before:false,crop:true,x:-.0250355,y:-.397017,z:23}))
    button(bar,'Two depths',()=>show({mode:'errors',err:'pair'}))
    button(bar,'Depth and normal',()=>show({mode:'errors',err:'both'}))
    button(bar,'Foot tradeoff',()=>show({region:'foot1',x:-.177,y:.436,z:9,mode:'errors',err:'pair'},'windows'))
    el(group,'p','Head only moves groups of vertices along their camera rays. The original and close-up normals limit how far each group can tilt. The hands, feet and hidden join under the jaw stay fixed.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','All three','Held','Bends'])el(head,'th',text)
    for(const name of focused){
      const f=fans[name],tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',name==='arcs'?'Before':front.methods[name].label)
      for(const value of [f.patch.windows.head.joint,f.patch.held.both,f.blend.head.repeated.within2])el(tr,'td',number(value))
    }
    const key=fans[flow.run]?.patch?flow.run:front.choice
    const t=fans[key].patch,b=fans.arcs.patch
    el(group,'p','All three counts matches with both depths within 1 mm and the original direction within 5° on '+
      number(t.windows.head.count)+' rays. Held tests the omitted depth pair and the original direction at '+number(t.held.count)+' points in a separate rebuild.')
    el(group,'p','Bends counts small changes within 2° of the wider crop at '+number(fans[key].blend.head.repeated.count)+
       ' locations where the two crops agree on a turn. Higher is better in each column.')
    el(group,'p',(key==='arcs'?'Before':front.methods[key].label)+' · compared with the prior head')
    const pair=(a,b)=>number(a)+' → '+number(b)
    info(group,'Wider normals · raw',pair(b.wide.raw,t.wide.raw))
    info(group,'After alignment',pair(b.wide.aligned,t.wide.aligned))
    info(group,'Largest shift',t.shiftMm[2].toFixed(2)+' mm')
    info(group,'Largest tilt',t.tilt[3].toFixed(2)+'°')
    info(group,'Both depths and every plane',pair(b.all.joint,t.all.joint))
    const foot=fans.windows.patch.windows.foot1
    el(group,'p','On the foot at screen left the five-region fit changes all three matches from '+
      number(b.windows.foot1.joint)+' to '+number(foot.joint)+'. All measurements come from one photo.')
  }
  function arcTotals({native:{Left:a,Right:b}}){
    return {ridge:a.planes.large+b.planes.large,clay:a.clay.large+b.clay.large,
      count:a.planes.count+b.planes.count,raw:a.source.large+b.source.large,
      crop:a.crop.large+b.crop.large}
  }
  function arcComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck arcDetail')
    group.open=true
    el(group,'summary','Colour edges · check the ridges')
    const bar=el(group,'nav',null,'bands')
    function jump(options={}){
      $('inspector').close()
      chooseMethod(front.choice,{...probeView(front,'lid'),region:'torso',x:0,y:-.2021017,z:4.5,
        versus:'perimeter',before:true,mode:'clay',err:'',band:0,light:15,source:'source',crop:false,...options})
    }
    button(bar,'Compare clay',()=>jump())
    button(bar,'Side light',()=>jump({light:70}))
    button(bar,'Left edge',()=>jump({light:70,z:16,x:-.054}))
    button(bar,'Source normals',()=>jump({mode:'normal',source:'normal',before:false}))
    button(bar,'Compare normals',()=>jump({mode:'normal'}))
    button(bar,'Depth errors',()=>jump({mode:'errors',err:'depth'}))
    el(group,'p','The upper covers leave a ridge in the normal map. Across arcs uses the slope from depth where the two disagree sharply. A faint rim remains. The lower cover is unchanged.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Ridges','Depth','Both'])el(head,'th',text)
    for(const name of focused){
      const t=fans[name].arcs,tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',front.methods[name].label)
      for(const value of [arcTotals(t).ridge,t.held.within1,t.held.both])el(tr,'td',number(value))
    }
    const key=fans[flow.run]?.arcs?flow.run:front.choice
    const t=fans[key].arcs,total=arcTotals(t)
    el(group,'p','Ridges counts turns more than 5° sharper than both neighbouring strips on '+number(total.count)+
      ' native crossings. Fewer is better. The source normals give '+number(total.raw)+' and a separate crop gives '+number(total.crop)+'.')
    el(group,'p','Depth counts matches within 1 mm on '+number(t.held.count)+
      ' withheld samples. Both adds the original normal within 5°. Higher is better for each.')
    el(group,'p',front.methods[key].label+' · both upper edges')
    info(group,'Ridges in clay',number(total.clay))
    info(group,'Largest adjustment',t.shiftMm[2].toFixed(2)+' mm')
    for(const step of [4,8]){
      const r=t.slopes[step]
      info(group,'Depth slope over '+(2*step)+' samples',number(r.within)+' / '+number(r.count))
    }
    el(group,'p','Compare triangle directions within 5° of slopes from the reserved depth pair. All predictions use one photo. They cannot establish the shape under a cover.')
  }
  function outlineTotals({hands}){
    const sum=f=>f(hands.hand0)+f(hands.hand1)
    return {steps:sum(h=>h.steps.planes.large),clay:sum(h=>h.steps.clay.large),
      used:sum(h=>h.steps.used),wide:sum(h=>h.wide.count),
      raw:sum(h=>h.wide.raw.within),aligned:sum(h=>h.wide.aligned.within)}
  }
  function outlineComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck outlineDetail')
    group.open=true
    el(group,'summary','Hand outline · check the fingertips')
    const bar=el(group,'nav',null,'bands')
    function jump(right,mode='normal',before=true,close=false){
      $('inspector').close()
      const pose=right?{region:'hand1',x:.40696,y:-.089903}:close?
        {region:'hand0',x:-.441,y:-.088}:{region:'hand0',x:-.423828,y:-.09446}
      chooseMethod(front.choice,{...probeView(front,'lid'),...pose,versus:'web',before,
        z:close?38:22,light:10,mode,err:'',band:0,source:mode==='normal'?'normal':'source',crop:!before&&mode==='normal'})
    }
    const right=s.region==='hand1'
    button(bar,'Left in photo',()=>jump(false))
    button(bar,'Right in photo',()=>jump(true))
    button(bar,'Little finger',()=>jump(false,'normal',true,true))
    button(bar,'Photo',()=>jump(right,'clay',false))
    button(bar,'Crop normals',()=>jump(right,'normal',false))
    button(bar,'Compare clay',()=>jump(right,'clay'))
    el(group,'p','Look for alternating triangles at the outer edge. The depth of the last strip is inferred. The photo outline and measured points stay fixed.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Steps','Clay','Raw','Tilt'])el(head,'th',text)
    for(const name of focused){
      const f=outlineTotals(fans[name].outline),tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',front.methods[name].label)
      for(const value of [f.steps,f.clay,f.raw,f.aligned])el(tr,'td',number(value))
    }
    const key=fans[flow.run]?.outline?flow.run:front.choice
    const t=fans[key].outline,total=outlineTotals(t)
    el(group,'p','Steps counts turns over 5° sharper than both crop estimates across '+number(total.used)+
      ' triangle edges. Clay checks the shading there. Lower is better for both.')
    el(group,'p','Raw and Tilt count directions within 5° on '+number(total.wide)+
      ' rays from the wider crops before and after tilt correction. Higher is better. Some border pixels mix skin and background.')
    el(group,'p',front.methods[key].label+' · both hands')
    info(group,'Inferred points moved',number(t.edited))
    info(group,'Largest adjustment',t.maxMm.toFixed(2)+' mm')
    info(group,'Held depth and direction',number(t.reserved.both)+' / '+number(t.reserved.count))
    el(group,'p','Rebuild on two depth offsets. Check the other two within 1 mm and the original direction within 5° near the outline.')
  }
  function fingerComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck fingerDetail')
    group.open=true
    el(group,'summary','Between fingers · check the open edges')
    const bar=el(group,'nav',null,'bands')
    function jump(right,versus='shared',mode='clay',err=''){
      $('inspector').close()
      const pose=right?{region:'hand1',x:.40696,y:-.089903}:{region:'hand0',x:-.423828,y:-.09446}
      chooseMethod(front.choice,{...probeView(front,'lid'),...pose,versus:versus||'shared',before:!!versus,
        z:22,light:10,mode,err,band:0,source:mode==='normal'?'normal':'source',crop:!versus&&mode==='normal'})
    }
    button(bar,'Left in photo',()=>jump(false))
    button(bar,'Right in photo',()=>jump(true))
    const right=s.region==='hand1'
    button(bar,'Photo',()=>jump(right,''))
    button(bar,'Crop normals',()=>jump(right,'','normal'))
    button(bar,'Compare normals',()=>jump(right,'shared','normal'))
    button(bar,'Depth pair',()=>jump(right,'shared','errors','pair'))
    const ref=fans.shared.fingers
    el(group,'p','Each finger keeps its own open edge. Look for ripples along the edges and check the knuckles for lost folds.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Steps','Clay','Held'])el(head,'th',text)
    for(const name of focused){
      const f=fans[name].fingers,tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',front.methods[name].label)
      for(const value of [f.planes.large,f.clay.large,f.reserved.both])el(tr,'td',number(value))
    }
    el(group,'p','Steps counts turns over 5° sharper than both predictions along '+number(ref.planes.pairs)+
      ' intervals. Clay tests shaded normals at the same positions. Lower is better for both.')
    el(group,'p','Held counts matches on '+number(ref.reserved.count)+' nearby rays after rebuilding with two offsets and checking the other two. A match needs depth within 1 mm and the original direction within 5°.')
    const key=fans[flow.run]?.fingers?flow.run:front.choice
    const {hands,rays,planes}=fans[key].fingers
    const hand=hands[right?'hand1':'hand0'].wider
    info(group,'Steps on clear samples',number(planes.clearLarge)+' / '+number(planes.clear))
    el(group,'p','This extra check skips intervals where neighbouring normals disagree strongly within a single pixel.')
    info(group,'Both hands · original pair',number(rays.both)+' / '+number(rays.count))
    info(group,'Also match repeated depth',number(rays.common)+' / '+number(rays.count))
    el(group,'p',front.methods[key].label+' · '+(right?'Right':'Left')+' in the photo. The wider crop samples different rays of the same photograph.')
    info(group,'Raw normals within 5°',number(hand.raw.within)+' / '+number(hand.count))
    info(group,'After tilt correction',number(hand.aligned.within)+' / '+number(hand.count))
    info(group,'Repeated turns within 2°',number(hand.repeated.within2)+' / '+number(hand.repeated.count))
    info(group,'Quiet areas within 2°',number(hand.quiet.within2)+' / '+number(hand.quiet.count))
  }
  function rangeComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck broadDetail')
    group.open=true
    el(group,'summary','Body shape · compare corrections')
    const bar=el(group,'nav',null,'bands')
    function jump(versus,metric=''){
      $('inspector').close()
      chooseMethod(front.choice,{...probeView(front,'lid'),region:'torso',x:.012,y:-.04,z:5.5,
        versus,before:true,light:10,mode:metric?'errors':'clay',err:metric,band:0})
    }
    button(bar,'Depth pair',()=>jump('inset','pair'))
    button(bar,'Every triangle',()=>jump('inset','fan'))
    button(bar,'Clay',()=>jump('inset'))
    button(bar,'Shorter spacing',()=>jump('shorter','pair'))
    const ref=fans.inset.broad
    el(group,'p','Keep the face, hands, feet and both underarms fixed. Compare how far apart the depth adjustments can be before we lose shape.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Match',ref.blocks?'Held':'Turn','Ripple'])el(head,'th',text)
    const keys=ref.blocks?['inset','shorter','broad','room','longer','shared','guarded']:focused
    for(const name of keys){
      const n=fans[name].broad,tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',front.methods[name].label)
      const score=n.blocks?number(n.blocks.both):n.turn[2].toFixed(2)+'°'
      for(const value of [number(n.all.joint),score,n.band.bandUm.toFixed(2)])el(tr,'td',value)
    }
    el(group,'p','Of '+number(ref.all.count)+' adjustable rays, a match needs both depths within 1 mm and every triangle within 5° of the measured normal.')
    if(ref.blocks){
      el(group,'p','Held tests '+number(ref.blocks.count)+' points across the front after rebuilding with two offsets and checking the other two. It uses the first visible triangle. Higher is better in both columns.')
      el(group,'p','Ripple measures a repeating depth pattern in micrometres. Lower is better. The last two fits use 16 samples with 45% weight on repeated depth. Tighter angle moves the limit from 4.7° to 4.5°.')
    }else el(group,'p','Turn is the 99th percentile change in triangle direction. Ripple measures the repeating eight-sample pattern in micrometres. Lower is better for both.')
    const key=fans[flow.run]?.broad?flow.run:front.choice
    const current=fans[key],d=current.broad.all
    if(ref.blocks)info(group,'99th percentile turn',current.broad.turn[2].toFixed(2)+'°')
    info(group,'Median depth errors',[d.firstMm[0],d.meanMm[0]].map(x=>x.toFixed(3)).join(' / ')+' mm')
    info(group,'95th percentile',[d.firstMm[1],d.meanMm[1]].map(x=>x.toFixed(3)).join(' / ')+' mm')
    info(group,'Normal matches between rays',number(current.dense.within[0])+' / '+number(current.dense.count))
    el(group,'p','Each pair shows the original depth then the four-offset mean. Both come from one photo. The last row checks directions on another grid between the fitted points.')
    if(!ref.origin)return
    const feet=el(root,'details',null,'coverCheck footShift')
    el(feet,'summary','Feet · position and local shape')
    const r=ref.origin.inset
    el(feet,'p','All these trials keep the feet fixed. We compared the rebuilt feet with two withheld depth predictions. Only the first score counts toward the absolute depth check.')
    info(feet,'Within 1 mm',number(r.raw.within)+' / '+number(r.count))
    info(feet,'After one test shift',number(r.relative.within)+' / '+number(r.count))
    el(feet,'p','We measured a '+r.shiftMm.toFixed(3)+' mm offset using '+number(r.calibration)+' separate calibration points. Subtracting it from the error tests local shape. The mesh stays put.')
    for(const step of [4,16,32]){
      const t=r.chords[step]
      info(feet,'Depth change over '+step+' samples',number(t.within)+' / '+number(t.count))
    }
    el(feet,'p','For each row, compare the depth change across a continuous span on the image grid. A match is within 1 mm. A constant offset cancels out.')
    button(feet,'Compare feet in clay',()=>{
      $('inspector').close()
      chooseMethod(front.choice,{...probeView(front,'lid'),region:'foot0',x:.191,y:.43,z:8.5,
        versus:'inset',before:true,light:10,mode:'clay',err:'',band:0})
    })
  }
  function chinComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck chinDetail')
    group.open=true
    el(group,'summary','Under the chin · check the stepped edge')
    const bar=el(group,'nav',null,'bands')
    function jump(versus,mode='clay',angle=false){
      $('inspector').close()
      chooseMethod(front.choice,{...probeView(front,'lid'),before:!!versus,versus:versus||'adaptive',
        // Account for the rotation about the body origin. Keep the centre
        // of the jaw (front ray 685,345 at 34 mm) inside both panes.
        x:angle?-.010829:.003,y:angle?-.284536:-.33,z:angle?19:25,light:10,mode,source:mode==='normal'?'normal':'source',
        crop:mode==='normal'&&!versus,pitch:angle?25:0,yaw:angle?25:0})
    }
    button(bar,'Photo',()=>jump(''))
    button(bar,'Crop normals',()=>jump('','normal'))
    button(bar,'Before',()=>jump('adaptive'))
    button(bar,'Triangle normals',()=>jump('adaptive','normal'))
    button(bar,'Look up',()=>jump('adaptive','clay',true))
    button(bar,'More triangles alone',()=>jump('divided'))
    const ref=fans.adaptive.chin
    el(group,'p','Check the two visible sides. The narrow strip joining them is inferred. A front photograph cannot verify the underside.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Crop','Steps','Clay'])el(head,'th',text)
    for(const name of ['adaptive','divided','unsplit','chin',...(fans.inset?['inset']:[])]){
      const n=fans[name].chin,tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',front.methods[name].label)
      for(const value of [n.held.within,n.planes.large,n.clay.large])el(tr,'td',number(value))
    }
    el(group,'p','Crop counts matches within 5° of '+number(ref.held.count)+' directions in the wider head crop. Higher is better.')
    el(group,'p','Steps counts turns over 5° sharper than both predictions along eight paths parallel to the jaw. Clay repeats this check with the shaded normals. Lower is better for both.')
    const score=(fans[flow.run]?.chin||fans[front.choice].chin).rays
    el(group,'p',front.methods[fans[flow.run]?.chin?flow.run:front.choice].label+' · '+number(score.both)+
      ' of '+number(score.count)+' nearby rays match both the original depth and normal. '+number(score.common)+' also match repeated depth.')
  }
  function neckComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck neckDetail')
    group.open=true
    el(group,'summary','Neck folds · compare the same crease')
    const bar=el(group,'nav',null,'bands')
    function jump(versus,mode='clay'){
      $('inspector').close()
      chooseMethod(front.choice,{...probeView(front,'lid'),before:!!versus,versus:versus||'protect',
        x:.001,y:-.32,z:26,light:35,mode,source:mode==='normal'?'normal':'source',crop:mode==='normal'})
    }
    button(bar,'Photo',()=>jump(''))
    button(bar,'Crop normals',()=>jump('','normal'))
    button(bar,'Before',()=>jump('protect'))
    button(bar,'Strong limit',()=>jump('firm'))
    const ref=fans.protect.neck
    el(group,'p','The fine line just below the chin repeats in two crops of the same photograph. Compare '+
      number(ref.repeated.count)+' small bends and '+number(ref.rays.count)+' nearby full-body rays.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Bends','Both','All faces'])el(head,'th',text)
    for(const name of ['protect','loose','firm','neck',...(fans.adaptive?['adaptive']:[])]){
      const n=fans[name].neck,tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',front.methods[name].label)
      for(const value of [n.repeated.within2,n.rays.both,n.rays.common])el(tr,'td',number(value))
    }
    el(group,'p','Bends match the wider crop within 2°. Both requires the original depth within 1 mm and normal within 5°. All faces also checks the repeated depth and every triangle touching the ray.')
    el(group,'p','The strong limit favours the whole-body map and loses the fine line. '+
      (fans.adaptive?'Follow the fold reduces that pressure only along coherent turns. ':'Measured corners gives each original ray a lighter vote. ')+
      'The stepped edge higher up at the jaw stays fixed.')
  }
  function overlapComparison(root){
    const group=el(root,'details',null,'coverCheck overlapDetail')
    const right=s.region==='torso'&&s.x>.08,side=right?'right':'left'
    group.open=true
    el(group,'summary','Arm overlap · why the split stays out')
    const bar=el(group,'nav',null,'bands')
    function jump(r,run='separate',angle=true){
      $('inspector').close()
      chooseMethod(run,{...probeView(front,'lid'),region:'torso',before:true,versus:'protect',
        x:r ? .131 : -.126,y:-.228,z:20,light:r?-60:60,yaw:angle?(r?45:-45):0,mode:'clay'})
    }
    button(bar,'Rotate left side',()=>jump(false))
    button(bar,'Rotate right side',()=>jump(true))
    button(bar,'From the front',()=>jump(right,'separate',false))
    button(bar,'Keep joined',()=>jump(right,'continuous'))
    const ref=front.overlap.protect[side],gap=front.overlap.separate.solve[side].gapMm
    el(group,'p','Screen '+side+' · Colour and depth change together on '+ref.paired+' of '+ref.rows+
      ' rows. Compare the '+ref.count+' measurements nearest this curve.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Depth','Torso','Both'])el(head,'th',text)
    for(const name of ['protect','continuous','separate']){
      const r=front.overlap[name][side],tr=el(table,'tr')
      if(name===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',front.methods[name].label)
      for(const value of [r.original.within,r.crop.within,r.both])el(tr,'td',number(value))
    }
    el(group,'p','Depth counts original heights within 1 mm. Torso uses a separate crop within 5°. “Both” counts matches to the original height and normal together.')
    el(group,'p','The split leaves a median gap of '+gap[1].toFixed(1)+' mm when rotated. The front photo cannot verify the hidden surface. Ridges remain behind the edge and the split loses matches across the full front.')
  }
  function armComparison(root){
    const fans=front.pairs.fans
    const group=el(root,'details',null,'coverCheck armDetail')
    const right=s.region==='torso'&&s.x>.08
    const side=right?'right':'left'
    group.open=s.region==='torso'
    el(group,'summary','Underarms · check steep folds')
    const bar=el(group,'nav',null,'bands')
    function jump(onRight,versus='tangent',options={}){
      $('inspector').close()
      chooseMethod('protect',{...probeView(front,'lid'),region:'torso',before:true,versus,
        x:onRight ? .135 : -.12,y:-.23,z:20,light:onRight?-60:60,yaw:onRight?45:-45,...options})
    }
    button(bar,'Rotate left side',()=>jump(false))
    button(bar,'Rotate right side',()=>jump(true))
    button(bar,'From the front',()=>jump(right,'tangent',{yaw:0}))
    const ref=fans.tangent.underarms[side]
    el(group,'p','Screen '+side+' · '+number(ref.pairs)+' shared edges. A ridge counts when the surface turns over 5° more than either the whole image or the separate torso prediction. Fewer is better.')
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Trial','Ridges','Folds kept','Torso'])el(head,'th',text)
    for(const id of ['tangent','shared','planes','grazing','protect']){
      const r=fans[id].underarms[side],tr=el(table,'tr')
      if(id===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',front.methods[id].label)
      for(const value of [r.large,r.kept,r.torso.within])el(tr,'td',number(value))
    }
    el(group,'p','The last columns count matches to the torso crop at '+number(ref.repeated)+
      ' repeated folds and '+number(ref.count)+' steep triangles. Higher is better. Both predictions share the same photograph.')
    const extra=fans.protect.adjustment.unpaired
    el(group,'p','Across both sides, '+number(extra)+' positions have a usable direction without a reliable depth. Their heights remain estimates. All trials keep the open edge fixed.')
    const variants=el(group,'nav',null,'bands')
    button(variants,'Paired only',()=>jump(right,'shared'))
    button(variants,'Planes alone',()=>jump(right,'planes'))
    button(variants,'Strong correction',()=>jump(right,'grazing'))
    button(variants,'Original normals',()=>jump(right,'',{yaw:0,before:false,source:'normal'}))
  }
  function rimComparison(root){
    const f=front.pairs.fans
    const {profile,controls,crossings}=f.tangent.rim
    const {region,origin:[cx,cy],step}=profile
    const [w,h]=front.edges.grid
    const group=el(root,'details',null,'coverCheck rimDetail')
    group.open=s.region==='torso'
    el(group,'summary','Colour edge · test the ridge')
    const bar=el(group,'nav',null,'bands')
    function jump(key,options={}){
      $('inspector').close()
      chooseMethod(key,{...coverView(front,region),before:true,versus:'tangent',light:70,...options})
    }
    button(bar,'Compare rim',()=>jump('radial'))
    button(bar,'Both directions',()=>jump('chord'))
    button(bar,'Source normals',()=>jump('radial',{before:false,versus:'',source:'normal'}))
    const row=crossings[region],other=crossings[region==='Left'?'Right':'Left']
    el(group,'p','The normal map bends over 5° more than the depth readings near '+
      number(row.flagged)+' of '+number(row.total)+' crossings on the '+region.toLowerCase()+
      ' and '+number(other.flagged)+' of '+number(other.total)+' on the other side. We adjust only the edge where a majority disagree.')
    const edges=front.edges.models
    const delta=value=>(value>0?'+':'')+value.toFixed(2)+'°'
    const table=el(group,'table',null,'accuracy'),head=el(el(table,'thead'),'tr')
    for(const text of ['Across the edge','Extra turn','Peak shift'])el(head,'th',text)
    function add(label,value,change,key){
      const tr=el(table,'tr')
      if(key===flow.run)tr.setAttribute('aria-current','step')
      el(tr,'th',label)
      el(tr,'td',delta(value))
      el(tr,'td',change)
    }
    add('Source normal',controls.normal[region].excess,'—')
    add('Mean depth',controls.mean[region].excess,'—')
    for(const id of ['tangent','chord','radial']){
      const shift=f[id].adjustment?.shiftMm
      add(front.methods[id].label,edges[id].readings[region].turn.excess,shift?shift[2].toFixed(2)+' mm':'0 mm',id)
    }
    el(group,'p','Extra turn compares the bend at the edge to its two neighbours. The trial changes '+
      number(f.radial.adjustment.changed)+' positions. This is an estimate across a covered area.')
    const which=flow.run==='chord'?'chord':'radial'
    const curves=[['Normal',profile.normal,'#ffc56e'],['Mean depth',profile.depth,'#be9eff'],
      ['Before',f.tangent.transect,'#c7d2d6'],[front.methods[which].label,f[which].transect,'#62edca']]
    const all=curves.flatMap(c=>c[1])
    const lo=5*Math.floor(Math.min(...all)/5),hi=Math.max(lo+5,5*Math.ceil(Math.max(...all)/5))
    const y=a=>110-98*(a-lo)/(hi-lo),x=i=>36+i*6
    el(group,'strong','Tilt across a single row')
    const key=el(group,'div',null,'rimLegend')
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg')
    svg.setAttribute('viewBox','0 0 332 136')
    svg.setAttribute('role','img')
    svg.setAttribute('aria-label','Horizontal surface angle at 49 samples through the colour boundary, row '+cy)
    group.append(svg)
    function draw(tag,attrs,label){
      const obj=document.createElementNS(svg.namespaceURI,tag)
      for(const [k,v] of Object.entries(attrs))obj.setAttribute(k,v)
      if(label)obj.textContent=label
      svg.append(obj)
    }
    draw('rect',{x:x(0),y:10,width:x(24.5)-x(0),height:100,fill:'#243958'})
    for(const value of [lo,hi,...(lo<0&&hi>0?[0]:[])]){
      draw('line',{x1:x(0),x2:x(48),y1:y(value),y2:y(value),stroke:'#48616b'})
      draw('text',{x:31,y:y(value)+4,'text-anchor':'end'},value+'°')
    }
    for(const [name,v,colour] of curves){
      el(key,'span',name).style.color=colour
      draw('polyline',{stroke:colour,points:v.map((a,i)=>x(i)+','+y(a)).join(' '),fill:'none',
        'stroke-width':name==='Before'?1.5:2,'stroke-dasharray':name==='Before'?'4 3':'none'})
    }
    draw('line',{x1:x(24.5),x2:x(24.5),y1:9,y2:111,stroke:'#90b2e9','stroke-dasharray':'3 3'})
    draw('text',{x:x(0),y:127},'Covered')
    draw('text',{x:x(48),y:127,'text-anchor':'end'},'Outside')
    const index=profile.normal.reduce((m,a,i,v)=>Math.abs(a-profile.depth[i])>Math.abs(v[m]-profile.depth[m])?i:m,0)
    draw('circle',{cx:x(index),cy:y(profile.normal[index]),r:3.5,fill:curves[0][2],stroke:'#141b1d'})
    const u=cx+step*(index-24),mx=(u+.5)/w,my=(cy+.5)/h
    const focus=el(group,'nav',null,'bands')
    button(focus,'Mark largest difference',()=>jump(which,{x:mx-.5,y:my-.5,z:20,mx,my}))
    el(group,'p','The dot marks column '+u+' on row '+cy+'. Normal and depth differ by '+
      Math.abs(profile.normal[index]-profile.depth[index]).toFixed(1)+'° in horizontal tilt here. Follow the mark in the viewer.')
  }
  function blendChecks(root){
    const group=el(root,'details',null,'coverCheck')
    const fans=front.pairs.fans
    const sum=(k,part,field)=>['head','hand0','hand1','foot0','foot1']
      .reduce((n,area)=>n+fans[k].blend[area][part][field],0)
    const key=flow.run
    el(group,'summary','Fine detail · extra creases under the nose')
    el(group,'p','Fading an edit in depth can add a second ridge. Count where the surface bends more than either crop predicts, by over 5° equivalent. Check the same skin below the nose in every trial.')
    const table=el(group,'table',null,'accuracy')
    const head=el(table,'tr')
    for(const s of ['Method','Nose','All edges','Folds kept'])el(head,'th',s)
    for(const id of new Set(['corner','linear','tangent',key])){
      const tr=el(table,'tr')
      if(id===key)tr.setAttribute('aria-current','step')
      el(tr,'th',front.methods[id].label)
      for(const value of [fans[id].blend.head.nose.large,sum(id,'transition','large'),sum(id,'repeated','within2')])
        el(tr,'td',number(value))
    }
    el(group,'p','The edges column checks '+number(sum(key,'transition','count'))+' samples where crop weight changes. Fewer extra bends are better. The last column counts matches within 2° equivalent at '+number(sum(key,'repeated','count'))+' repeated bends. Both crops share a photograph.')
    const bar=el(group,'nav',null,'bands')
    function view(label,x,y,z,region,mode='clay'){
      button(bar,label,()=>{
        $('inspector').close()
        chooseMethod(front.choice,{...probeView(front,'lid'),x,y,z,region,versus:'corner',light:60,mode,
          ...(mode==='normal'?{before:false,versus:'',crop:true,source:'normal'}:{})})
      })
    }
    view('Compare nose',.005,-.373,31,'head')
    view('Check nose normals',.005,-.373,31,'head','normal')
    view('Compare finger',-.38059,-.07937,38,'hand0')
    view('Compare toes',.219,.454,18,'foot0')
  }
  function cropChecks(root){
    const q=front.pairs.fans[flow.run].directions
    const group=el(root,'details',null,'coverCheck')
    const held=q.severe.mouth
    el(group,'summary','Normal errors · do the close-ups agree?')
    el(group,'p','Check the same triangle against full-frame, tight and wider predictions from this photo. Violet marks a full-frame miss that passes both aligned crop checks at '+limits.normal[s.band]+'. It still counts as a miss.')
    info(group,'Rays checked',number(q.available))
    info(group,'Violet misses',number(q.resolved[s.band]))
    el(group,'p','The lip comparison uses the same '+number(held.held)+' large misses from Variable depth for every trial. These samples were kept out of the rotation fit. Raw shows the wider prediction before alignment.')
    const degrees=x=>x.toFixed(1)+'°'
    info(group,'Median to wider crop',degrees(held.median[1])+' · raw '+degrees(held.median[2]))
    info(group,'Full frame to wider crop',degrees(held.fullMedian[0])+' · raw '+degrees(held.fullMedian[1]))
    info(group,'Closer than full frame',number(held.closer[0])+' of '+number(held.held))
    const bar=el(group,'nav',null,'bands')
    function inspect(label,map,y,z){
      button(bar,label,()=>{
        $('inspector').close()
        chooseMethod(flow.run,{...probeView(front,'lid'),x:.002,y,z,versus:flow.run==='body'?front.choice:'body',
          mode:map?'errors':'clay',err:map?'normal':'',band:map?2:s.band})
      })
    }
    inspect('Lip seam',false,-.358,25)
    inspect('Lip errors · 25°',true,-.358,25)
    inspect('Eye errors · 25°',true,-.396,15)
  }
  function depthChecks(root){
    const r=front.balance[flow.run]
    const group=el(root,'details',null,'coverCheck')
    el(group,'summary','Repeat depth check · '+areaText(r.allThree[s.band]/r.valid)+' pass all three')
    el(group,'p','We also measured depth four times with the same photo shifted across the model’s grid. Each result was shifted back. The original prediction contributes to the mean.')
    info(group,'Within '+limits.depth[s.band]+' of that mean',areaText(r.offset[s.band]/r.valid))
    info(group,'Both depths and the normal',areaText(r.allThree[s.band]/r.valid))
    info(group,'Depth misses on the surface',number(r.valid-(r.measuredMissing||0)-r.depth[s.band]))
    info(group,'Normal misses on the surface',number(r.valid-(r.measuredMissing||0)-r.normal[s.band]))
    if(front.pairs){
      const p=front.pairs.methods[flow.run]
      info(group,'Within both depth limits',areaText(p.pair[s.band]/p.valid))
      info(group,'Readings over '+[2,10,40][s.band]+' mm apart',number(p.conflicts[s.band]))
      el(group,'p','A red pixel cannot match both readings at this tolerance. Gold means the intervals overlap but this surface misses at least one. Mark a pixel to read its two errors.')
      button(group,'Compare depth readings',()=>{
        $('inspector').close()
        fieldMode('errors','pair')
      })
      const h=front.pairs.held.all
      el(group,'p','Two pairs of predictions agree within 1 mm at '+areaText(h.pairs.within1/h.count)+
        ' of the held points. One reading against the other pair reaches '+areaText(h.single.within1/h.count)+
        '. All four use the same photo and predictor.')
    }
    if(r.worstMm>0){
      const [mx,my]=r.worstXY.map((v,i)=>(v+.5)/front.edges.grid[i])
      button(group,'Largest depth miss · '+r.worstMm.toFixed(1)+' mm ↗',()=>{
        $('inspector').close()
        chooseMethod(flow.run,{...fitView(s),page:'sculpt',before:false,versus:'',region:'',
          z:18,x:mx-.5,y:my-.5,mx,my,mode:'errors',err:'both',source:'source',band:s.band,
          changes:false,panel:'',cause:'',note:'',crop:false,raw:false,conflict:false,pin:false})
      })
    }
  }
  function perspective(o){
    return o.slopeFit?(o.factor*100).toFixed(1)+'% of estimated perspective':
      o.factor===1?'full estimated perspective':'half the estimated perspective'
  }
  function lensChecks(root){
    const o=front.optics,chart=o.charts[flow.run]
    const group=el(root,'details',null,'coverCheck')
    el(group,'summary','Camera · '+perspective(o))
    el(group,'p','The predicted 3D points fit a pinhole camera better than parallel rays. On '+
      number(o.held)+' points outside the fit, the median projection error fell from '+
      o.parallelPx[0].toFixed(2)+' to '+o.pinholePx[0].toFixed(2)+' px at the full estimate. The real lens is unknown.')
    if(o.slopeFit){
      const f=o.slopeFit
      el(group,'p','We fitted one perspective to the repeated depth slopes and original normals at '+
        number(f.training)+' points. '+front.methods.previous.label+' keeps the earlier depths. The other trials solve the surface again.')
      for(const [part,title] of [['trunk','Torso'],['head','Head'],['hands','Hands'],['feet','Feet']])
        info(group,title+' alone',(100*f.parts[part].inverse*o.focal/o.camera.scale).toFixed(1)+'%')
      el(group,'p','The regional estimates disagree. All trials use the same camera. At this setting '+
        number(f.provisional)+' rays reach the grazing limit of the initial solve, down from '+number(f.full)+
        ' at the full setting. The score uses the original directions.')
    }else el(group,'p','These trials use '+(o.factor===1?'the full estimate':'half the estimated perspective')+
      '. Parallel heights keeps the earlier depths in this camera. The other trials solve the surface again.')
    for(const [id,title] of [['all','Whole front'],['toes','Toes']]){
      const q=o.slopes[id]
      info(group,title+' · slope mismatch',q.parallel.toFixed(1)+'° → '+q.candidate.toFixed(1)+'°')
    }
    el(group,'p','Median disagreement between repeated depth slopes and predicted normals on the reserved points, from parallel rays to this camera. The export shifts depth by at most '+
      chart.maxUm.toFixed(3)+' µm on the fitted grid.')
    const next={...s,walk:o.parallelReport,run:o.parallelMethod,mode:'clay',page:'sculpt',panel:'',
      before:false,changes:false,pin:false,err:'',conflict:false,qa:'',mx:null,my:null,cause:'',note:''}
    link(group,'Open this crop in the original parallel camera ↗',walkURL(next)).className='samplingLink'
  }
  function profileScores(root,jump){
    const t=front.sections,{eyes,regions}=t.profiles
    const box=el(root,'details',null,'coverCheck')
    el(box,'summary','How much fine relief survives?')
    el(box,'p','Each counted fold bends the same way as the wider prediction and measures between half and twice its height. Sides refer to the photo.')
    if(priorFit)el(box,'p',contacts?'Prior uses Hands and feet. Only the four finger contacts change.':refined?'Prior uses Separate slopes. Only the hands and feet change.':banks?'Prior uses Joint fit. Only the jaw and upper neck change.':joint?
      'Prior uses Shared edges. Now uses Joint fit on the same triangles. Only their positions along the camera rays can change.':coupled?
      'Prior uses Guarded folds. Now compares the slopes of neighbouring triangles on both hands and feet. The face stays fixed.':
      'Prior is the Body and crops fit. Now adds detail on the hands and feet. The face stays fixed.')
    const grid=el(box,'table',null,'accuracy')
    const row=el(el(grid,'thead'),'tr')
    for(const text of ['Area','Span',...(priorFit?['Body','Prior','Now']:['Body only','With crops'])])el(row,'th',text)
    for(const [key,name] of Object.entries({head:'Face',hand0:'Left hand',hand1:'Right hand',foot1:'Left foot',foot0:'Right foot'})){
      const r=regions[key]
      for(const size of [4,8,12]){
        const line=el(grid,'tr'),v=r.spans[size]
        el(line,'th',size===4?name:'')
        el(line,'td',(size*r.pitchMm).toFixed(2)+' mm')
        for(const k of priorFit?['body',priorFit,front.choice]:['body',front.choice]){
          const n=v.methods[k].similar
          const td=el(line,'td',v.repeated?areaText(n/v.repeated):'—')
          td.title=number(n)+' / '+number(v.repeated)+' repeated features'
        }
      }
    }
    el(box,'p','Two crop predictions must agree in sign and within a factor of two, each at least 0.1 mm. Only continuous spans on reserved blocks count. Nearby sections overlap. All use one photo.')
    el(box,'h3','Look across each eyelid')
    el(box,'p','Compare the 12-pixel turn on the two meshes. Sides refer to the photo. Open a row to inspect the height of that fold against both predictions.')
    const lids=el(box,'table',null,'accuracy')
    const header=el(el(lids,'thead'),'tr')
    for(const label of (refined||banks||joint)?['Spot','Prior','Now','Wider']:['Spot','Body only','With crops','Wider'])el(header,'th',label)
    for(const [key,site] of Object.entries(eyes)){
      const [u,v]=site.photo,mx=(u+.5)/t.size[0],my=(v+.5)/t.size[1]
      const line=el(lids,'tr'),label=key.replace(/^(left|right)(.+)$/,(all,s,k)=>
        (s==='left'?'Left':'Right')+' '+k.toLowerCase())
      button(el(line,'th'),label,()=>jump(front.choice,{panel:'section',cut:'crop-y-fold',mx,my,
        note:'',cause:'',x:mx-.5,y:my-.5,z:23,region:'head',source:'source'}))
      for(const k of [(refined||banks||joint)?priorFit:'body',front.choice,'wider'])el(line,'td',site.turnDeg[k].toFixed(1)+'°')
    }
  }

  function frontSummary(root){
    const shift=k=>front.pairs.fans[k].shift
    const base=shift(priorFit||'scalp'),pick=shift(front.choice)
    const result=shift(flow.run),a=result?.parts.all
    const chosen=front.methods[front.choice].label
    const jump=(run,extra={})=>{
      if(!extra.panel)$('inspector').close()
      chooseMethod(run,{panel:'',mode:'clay',err:'',before:false,crop:false,raw:false,
        yaw:0,pitch:0,...(orbit()?{mx:null,my:null,note:'',cause:''}:{}),...extra})
    }
    const names=focused.includes(flow.run)?focused:[flow.run,...focused]
    const open=el(root,'section',null,'frontSummary')
    el(open,'h3','Front remains open','warning')
    const r=front.balance[flow.run]
    el(open,'p',trial().label+' · '+areaText(trial().outline)+' outline overlap. The worst original depth miss is '+
      r.worstMm.toFixed(2)+' mm. No second view has been fitted.')
    if(a){
      info(open,'Within 1 mm and 5°',number(a.first)+' / '+number(a.valid))
      info(open,'Also within 1 mm of the mean',number(a.success))
      info(open,'Incompatible depths',number(a.conflict))
      info(open,'No surface hit',number(a.missing))
    }
    const tools=el(open,'nav',null,'bands')
    button(tools,'All three',()=>jump(flow.run,{mode:'errors',err:'allThree',band:0,source:'depth'}))
    button(tools,'Two depths',()=>jump(flow.run,{mode:'errors',err:'pair',band:0,source:'depth'}))
    button(tools,'Normals',()=>jump(flow.run,{mode:'errors',err:'normal',band:0,source:'normal'}))
    button(tools,'Worst depth',()=>jump(front.choice,stops.find(t=>t.id==='error').view))
    el(root,'h3','Compare fits')
    el(root,'p','Select a fit to see the clay or a percentage to locate misses. The Both column requires a depth and normal match at the same point.')
    const controls=el(root,'nav',null,'bands')
    limits.depth.forEach((v,i)=>active(button(controls,v+' / '+limits.normal[i],()=>commit({band:i})),s.band===i))
    const table=el(root,'table',null,'accuracy')
    const head=el(el(table,'thead'),'tr')
    for(const text of ['Fit','Depth','Normals','Both'])el(head,'th',text)
    for(const run of names){
      const row=front.methods[run]
      const line=el(table,'tr')
      if(run===flow.run)line.setAttribute('aria-current','step')
      const b=button(el(line,'th'),!refined&&!banks&&!joint&&!coupled&&run===(priorFit||'scalp')?'Prior surface':row.label,()=>jump(run))
      b.title=row.note
      for(const field of ['depth','normal','both']){
        const label=areaText(row[field][s.band]/row.valid)
        const score=button(el(line,'td'),label,()=>jump(run,{mode:'errors',err:field,
          source:field==='both'?'source':field}))
        score.setAttribute('aria-label',row.label+' · '+field+' · '+label)
      }
    }
    el(root,'h3',contacts?'What changed between the fingers?':refined?'What changed on hands and feet?':banks?'What changed at the jaw?':joint?'What changed in Joint fit?':'Why keep '+chosen+'?')
    el(root,'p',contacts?'At four contacts the two sides now follow their own normals. Inside one grid step the fitter reads farther into the same finger. This removes a bright ridge but increases disagreement with the body map. No other region changes.':refined?'Local slopes sharpened small bends but left jagged creases. The new fit also checks how neighbouring triangles turn. Head, torso, outline and input maps stay fixed.':banks?'The jaw and neck now follow their own slopes. The original maps, outline and the rest of the sculpt stay fixed.':joint?'Both depth estimates and all incident triangles influence one adjustment. Steep folds and open edges stay fixed. The original source maps are unchanged.':coupled?'The shared edges fit retains more short bends than the guarded fit. Firmer normals improve the body score but add more bumps on nearly flat areas. The face and open edges stay fixed.':
      priorFit?'The three spans restore some small bends on the hands and feet. The face and open edges stay fixed. All estimates use the same photograph.':
      'The fit changes broad depth while limiting changes to the normals in the face, hands and feet. Every close-up comes from the same photograph.')
    const face=t=>t.wide.head.aligned.within
    const pair=(x,y)=>number(x)+' → '+number(y)
    if(!coupled&&!joint&&!banks&&!refined){
      info(root,'Both depths and normals',pair(base.parts.all.success,pick.parts.all.success))
      info(root,'Withheld depth and normal',pair(base.held.both,pick.held.both))
    }
    if(contacts){
      const f=front.refinement
      info(root,'All three · prior to now',pair(base.parts.all.success,pick.parts.all.success))
      info(root,'Withheld pair and normal',pair(base.held.both,pick.held.both))
      const nav=el(root,'nav',null,'bands')
      for(const [key,name] of [['hand0','Left'],['hand1','Right']]){
        const left=key==='hand0',g=f.contacts[key],m=g.methods
        const camera={region:key,z:21,x:left?-.423:.419,y:-.095,light:left?-65:65,mx:null,my:null,
                      note:'',cause:'',source:'source'}
        button(nav,'Compare '+name.toLowerCase(),()=>jump(front.choice,{...camera,before:true,versus:priorFit}))
        const [u,v]=g.probe,mx=(u+.5)/front.sensors.size[0],my=(v+.5)/front.sensors.size[1]
        button(nav,name+' input',()=>jump(front.choice,{...camera,x:mx-.5,y:my-.5,mx,my,z:32,
          source:'normal',mode:'normal',crop:true,feed:'contacts',aligned:false,split:40,panel:'details'}))
        const group=el(root,'details',null,'coverCheck')
        el(group,'summary',name+' hand · fit and direction changes')
        el(group,'p','The table counts differences above 25°. Body tests the original rays. Wider checks the reserved close-up samples. Turns counts sharp edges on a single finger.')
        const table=el(group,'table',null,'accuracy'),th=el(el(table,'thead'),'tr')
        for(const col of ['Fit','Body','Wider','Turns'])el(th,'th',col)
        for(const run of Object.keys(m).sort((a,b)=>front.order.indexOf(a)-front.order.indexOf(b))){
          const line=el(table,'tr')
          button(el(line,'th'),front.methods[run].label,()=>jump(run,camera))
          for(const [cat,title] of [['body','body rays'],['held','triangles in reserved blocks'],['adjacent','shared edges']]){
            const q=m[run][cat],cell=el(line,'td',number(q.large))
            cell.title=number(q.large)+' of '+number(q.n)+' '+title
          }
        }
        const now=m[front.choice]
        info(group,'Same-side queries',number(g.queries))
        info(group,'Largest movement',now.movementMm[2].toFixed(2)+' mm')
        info(group,'Withheld depth matches',pair(f.reserve[priorFit][key].both,f.reserve[front.choice][key].both))
        el(group,'p','Both close-ups disagree with the body at '+number(now.body.disputed)+' of '+number(now.body.new)+' new misses. These predictions all use the same photo. The hidden gap is uncertain.')
      }
    }else if(refined){
      const f=front.refinement
      info(root,'All three · prior to now',pair(base.parts.all.success,pick.parts.all.success))
      info(root,'Withheld pair and normal',pair(base.held.both,pick.held.both))
      const crease={region:'hand0',x:-.4103782,y:-.10236151,z:22,light:-65,
                    source:'source',before:true,mx:null,my:null,note:'',cause:''}
      const nav=el(root,'nav',null,'bands')
      button(nav,'Compare fingers',()=>jump(front.choice,{...crease,versus:priorFit}))
      button(nav,'Show triangles',()=>jump(front.choice,{...crease,versus:'localbend',mode:'facets'}))
      const areas={hand0:'Left hand',hand1:'Right hand',foot1:'Left foot',foot0:'Right foot'}
      const group=el(root,'details',null,'coverCheck')
      el(group,'summary','Where did the creases change?')
      el(group,'p','Each number counts neighbouring triangles whose change in direction misses the wider prediction by over 10°. Lower is better. Sides refer to the photo.')
      const grid=el(group,'table',null,'accuracy'),th=el(el(grid,'thead'),'tr')
      for(const col of ['Area','Prior','Local','Now'])el(th,'th',col)
      for(const [key,name] of Object.entries(areas)){
        const line=el(grid,'tr')
        button(el(line,'th'),name,()=>jump(front.choice,{...followRegion(fitView(s),key,source()),
          source:'source',before:true,versus:priorFit,light:-55,mx:null,my:null}))
        for(const run of focused){
          const q=f.turns[key][run].wider
          const td=el(line,'td',number(q.large))
          td.title=number(q.large)+' of '+number(q.count)+' tested edges'
        }
      }
      const c=f.turns.hand0
      el(group,'p','At the marked finger crease, the close-up gives '+number(c.banks.crease.large)+
        ' large misses on the prior sculpt, '+number(c.localbend.crease.large)+' with Local slopes and '+
        number(c.bends.crease.large)+' now. A thin ridge remains under side lighting.')
      el(group,'p','The second depth test rebuilds with two of four offsets and measures the other two. All estimates share the same photo.')
      for(const [key,name] of Object.entries(areas))
        info(group,name+' · withheld',pair(f.reserve[priorFit][key].both,f.reserve[front.choice][key].both))
    }else if(banks){
      const j=front.banks.jaw,[u,v]=j.worst.photo
      const mx=(u+.5)/front.sensors.size[0],my=(v+.5)/front.sensors.size[1]
      const close={x:mx-.5,y:my-.5,z:30,light:65,region:'head',mx:null,my:null,source:'source'}
      info(root,'All three · prior to now',pair(base.parts.all.success,pick.parts.all.success))
      info(root,'Withheld pair and normal',pair(base.held.both,pick.held.both))
      const nav=el(root,'nav',null,'bands')
      button(nav,'Compare jaw',()=>jump(front.choice,{...close,before:true,versus:priorFit}))
      button(nav,'Check neck depth',()=>jump(front.choice,{...close,mx,my,panel:'details',source:'depth',
        feed:'body',split:44,aligned:false,note:'',cause:''}))
      const list=el(root,'table',null,'accuracy'),th=el(el(list,'thead'),'tr')
      for(const col of ['Fit','Jumps','>20 mm','>25°'])el(th,'th',col)
      for(const key of focused){
        const m=j.methods[key],tr=el(list,'tr')
        el(tr,'th',front.methods[key].label)
        for(const n of [m.trace.clay.large,m.firstLarge,m.severe])el(tr,'td',number(n))
      }
      el(root,'p','Near the jaw, the new fit follows the head slopes more closely. It misses the original body depth by over 20 mm at '+number(j.methods.banks.firstLarge)+' points. The bounded fit leaves a visible dent.')
      const more=el(root,'details',null,'coverCheck')
      el(more,'summary','What do these jaw checks measure?')
      el(more,'p','Jumps count steps along the shaded sculpt that turn over 5° more than either crop predicts. The other columns count depth and normal misses against the body at '+number(j.observed)+' points. Lower is better.')
      info(more,'Wider head normals within 5°',pair(j.methods.joint.wider.within,j.methods.banks.wider.within))
      info(more,'Median head gap at large misses',j.checks.local.joint.mm[0].toFixed(2)+' → '+j.checks.local.banks.mm[0].toFixed(2)+' mm')
      el(more,'p','The head depth is aligned away from the jaw. All estimates use the same photo. The underside is still inferred. The withheld check rebuilds with two of four depth offsets, then tests the other two.')
    }else if(joint){
      const fans=front.pairs.fans
      info(root,'All three · prior to now',pair(shift(priorFit).parts.all.success,pick.parts.all.success))
      info(root,'Withheld pair and normal',pair(shift(priorFit).held.both,pick.held.both))
      const prior=front.methods[priorFit].label
      const b=button(el(root,'nav',null,'bands'),'Compare with '+prior,()=>jump(front.choice,
        {before:true,versus:priorFit,mode:'clay',source:'source'}))
      b.title='Previous and current surfaces, same camera'
      const trials=el(root,'table',null,'accuracy')
      const th=el(el(trials,'thead'),'tr')
      for(const col of ['Fit','All three','New >25°','Ripple'])el(th,'th',col)
      for(const key of focused){
        const row=el(trials,'tr'),v=shift(key)
        el(row,'th',front.methods[key].label)
        el(row,'td',number(v.parts.all.success))
        el(row,'td',number(fans[key].profiles.newSevere))
        el(row,'td',v.band.bandUm.toFixed(2)+' µm')
      }
      el(root,'p','The Free turns fit adds severe direction errors. Fine spacing increases diagonal ripple. Real folds can also contribute to the ripple score.')
      if(front.joint){
        const hold=el(root,'details',null,'coverCheck')
        el(hold,'summary','Which regions got worse on the withheld depths?')
        el(hold,'p','A separate rebuild saw two of four offsets. These counts require the other pair within 1 mm and the original direction within 5°. Sides refer to the photo.')
        const table=el(hold,'table',null,'accuracy')
        const line=el(el(table,'thead'),'tr')
        for(const col of ['Area','Prior','Now','Change'])el(line,'th',col)
        for(const [key,name] of Object.entries({head:'Face',hand0:'Left hand',hand1:'Right hand',foot1:'Left foot',foot0:'Right foot'})){
          const {joint,hinges}=front.joint.reserve
          const a=hinges[key].both,b=joint[key].both,r=el(table,'tr')
          el(r,'th',name)
          el(r,'td',number(a))
          el(r,'td',number(b))
          el(r,'td',(b>a?'+':'')+number(b-a),b<a?'warning':'')
        }
        el(hold,'p','The same photo supplied all four estimates. Unseen parts of the body remain unverified.')
      }
    }else if(coupled){
      const areas=['hand0','hand1','foot0','foot1']
      const total=f=>areas.reduce((n,k)=>n+f(k),0)
      const regions=front.sections.profiles.regions
      const runs=[priorFit,'firmspan',front.choice]
      const grid=el(root,'table',null,'accuracy'),header=el(el(grid,'thead'),'tr')
      for(const label of ['Matches','Guarded','Firmer','Shared'])el(header,'th',label)
      const body=el(grid,'tbody')
      function scores(label,measure){
        const line=el(body,'tr')
        el(line,'th',label)
        for(const run of runs)el(line,'td',number(measure(run)))
      }
      scores('Both depths + normal',run=>shift(run).parts.all.success)
      scores('Reserved pair + normal',run=>shift(run).held.both)
      scores('Normal within 10°',run=>front.balance[run].normal[1])
      scores('Wider grid turns',run=>total(k=>shift(run).wide[k].repeated.within2))
      for(const [steps,label] of [[4,'Short'],[8,'Medium'],[12,'Long']]){
        scores(label+' folds',run=>total(k=>regions[k].spans[steps].methods[run].similar))
      }
      scores('Unexpected bumps ↓',run=>total(k=>regions[k].spans[4].methods[run].strongOnQuiet))
      el(root,'p','The first three rows cover the whole front. The rest cover the hands and feet. Some medium and long folds get worse. The last row counts short bends of at least 0.1 mm where both crops predict less than 0.025 mm. Lower is better there.')
      info(root,'Extra misses over 25°',number(front.pairs.fans[front.choice].profiles.newSevere))
    }else if(priorFit){
      const fans=front.pairs.fans
      const angular=key=>front.balance[key].normal[1]
      info(root,'Normals within 10°',pair(angular(priorFit),angular(front.choice)))
      info(root,'Extra misses over 25°',number(fans[front.choice].profiles.newSevere))
      const bent=k=>front.relief.methods[k].spots.centre.negative
      info(root,'Dents if we include the face',pair(bent(priorFit),bent('headguard')))
      el(root,'p','Three spans alone creates '+number(fans.multispan.profiles.newSevere)+
        ' new severe misses. Keeping triangles fixed at disputed normals prevents these misses but still loses some matches at 10°. Including the face adds dents at dark spots.')
    }else{
      info(root,'Wider face · aligned',pair(face(base),face(pick)))
      info(root,'Wider face · raw',pair(base.wide.head.raw.within,pick.wide.head.raw.within))
      el(root,'p','Direct pull favours the repeated depth and loses matches to the original. Body guard scores well on the whole frame but loses more directions in the aligned face check. The four depth readings share model and image biases.')
    }
    const bar=el(root,'nav',null,'bands')
    if(priorFit){
      const mx=.08962180,my=.39763849
      button(bar,'Finger section',()=>jump(front.choice,{panel:'section',cut:'crop-x-fine',mx,my,
        note:'',cause:'',x:mx-.5,y:my-.5,z:22,region:'hand0',source:'normal',mode:'normal',crop:true,aligned:true}))
    }
    button(bar,'Face',()=>jump(front.choice,stops.find(t=>t.id==='head').view))
    button(bar,'Compare eyelid',()=>jump(front.choice,probeView(front,'lid')))
    button(bar,'Compare forehead',()=>jump(front.choice,probeView(front,'forehead')))
    if(result){
      const detail=el(root,'details',null,'coverCheck')
      el(detail,'summary','Regional checks · '+trial().label)
      el(detail,'p','Each box is fixed on the photo. The first count requires both depths and the normal at 1 mm and 5°. The second counts conflicting depth readings.')
      const body=el(detail,'table',null,'accuracy')
      const header=el(el(body,'thead'),'tr')
      for(const text of ['Area','Pass','Conflict','Total'])el(header,'th',text)
      for(const [k,name] of Object.entries({head:'Face',hand0:'Left hand',hand1:'Right hand',foot1:'Left foot',foot0:'Right foot',torso:'Torso'})){
        const line=el(body,'tr'),v=result.parts[k]
        const buttonLabel=button(el(line,'th'),name,()=>{
          const pos=k==='torso'?{region:k,x:0,y:-.09,z:3}:followRegion(fitView(s),k,source())
          jump(flow.run,{...pos,source:'depth',mode:'errors',err:'pair',before:false,
            crop:false,panel:'',band:0,mx:null,my:null,note:'',cause:''})
        })
        buttonLabel.title='Compare the two depth estimates in this window'
        for(const n of [v.success,v.conflict,v.valid])el(line,'td',number(n))
      }
      el(detail,'p','Sides refer to the photograph. Only one view is available for this fit. Hidden surfaces and pore relief remain unverified.')
      const check=el(root,'details',null,'coverCheck')
      el(check,'summary','What survived on the face?')
      const r=result.wide.head,b=front.pairs.fans[flow.run].blend.head
      info(check,'Small bends · close grid',number(b.repeated.within2)+' / '+number(b.repeated.count))
      info(check,'Small bends · second grid',number(r.repeated.within2)+' / '+number(r.repeated.count))
      info(check,'Dark spots with dents',front.relief.methods[flow.run].spots.centre.negative+' / '+front.relief.methods[flow.run].spots.centre.n)
      el(check,'p','A bend counts if two predictions support it and the clay geometry agrees within 2° equivalent. A dark spot can be pigment alone.')
    }
    if(front.sections?.profiles)profileScores(root,jump)
    const more=el(root,'details',null,'coverCheck')
    el(more,'summary','All depth and normal checks')
    blendChecks(more)
    cropChecks(more)
    adjacentChecks(more)
    depthChecks(more)
    lensChecks(more)
    coverChecks(more)
    windowChecks(more)
  }
  function frontQuality(){
    const root=drawer('Front quality')
    if(studies?.length>1){
      const label=el(root,'label','Same photo','studyPicker')
      const select=el(label,'select')
      select.setAttribute('aria-label','Front comparison')
      for(const row of studies)select.add(new Option(row.label,row.report,false,row===topic))
      select.onchange=()=>{
        const option=studies.find(o=>o.report===select.value)
        location.assign(walkURL(studyView(s,option)))
      }
    }
    if(stops)return frontSummary(root)
    if(tracks){
      el(root,'h3','Where the two surfaces disagree')
      el(root,'p','One photograph and one camera. Depth estimates distance. Normals estimate the slope. The last trial uses both. All five keep the same finger cuts.')
      const rows=tracks.errors[flow.run],a=rows.parts[s.region]||rows.parts.all
      info(root,trial().label,a===rows.parts.all?'Whole front':'Selected region')
      info(root,'Measured points',number(a.count))
      info(root,'Depth · median and 95th',a.originalMm.slice(0,2).map(x=>x.toFixed(2)+' mm').join(' / '))
      info(root,'Normals · median and 95th',a.normalDeg.slice(0,2).map(x=>x.toFixed(2)+'°').join(' / '))
      if(rows.inputs)info(root,'Cuts below 0.1 mm',rows.inputs.small+' of '+rows.inputs.pairs+' points')
      el(root,'p','The first depth pass contributes to the repeat average. Normal integration centres the surface once. It uses no depth targets. Results show agreement with predictions. True shape remains unknown.')
    }
    if(front.pairs?.fans?.opening?.scalp)scalpComparison(root)
    if(front.pairs?.fans?.headrange?.opening)openingComparison(root)
    if(front.pairs?.fans?.arcs?.patch)patchComparison(root)
    if(front.pairs?.fans?.perimeter?.arcs)arcComparison(root)
    if(front.pairs?.fans?.web?.outline)outlineComparison(root)
    if(front.pairs?.fans?.shared?.fingers)fingerComparison(root)
    if(front.pairs?.fans?.inset?.broad)rangeComparison(root)
    if(front.pairs?.fans?.adaptive?.chin)chinComparison(root)
    if(front.pairs?.fans?.protect?.neck)neckComparison(root)
    if(front.overlap)overlapComparison(root)
    const offerArms=front.pairs?.fans?.tangent?.underarms
    if(offerArms&&s.region==='torso')armComparison(root)
    const offerRim=front.pairs?.fans?.tangent?.rim
    if(offerRim&&s.region==='torso')rimComparison(root)
    el(root,'h3','Front remains open','warning')
    const setting=front.optics?perspective(front.optics):'the same camera'
    el(root,'p','Each trial uses '+setting+'. Scores include every valid sample, even when a triangle misses. Select a score to inspect its errors.')
    const controls=el(root,'nav',null,'bands')
    for(const [i,d] of limits.depth.entries()){
      const b=button(controls,d+' / '+limits.normal[i],()=>commit({band:i}))
      active(b,s.band===i)
    }
    const table=el(root,'table',null,'accuracy')
    const head=el(el(table,'thead'),'tr')
    const columns=front.balance?['depth','normal','both']:['outline','depth','normal']
    const labels={outline:'Outline',depth:'Depth',normal:'Normals',both:'Both'}
    for(const text of ['Trial',...columns.map(k=>labels[k])])el(head,'th',text)
    for(const run of tracks?.controls||front.order){
      const r=front.methods[run]
      const line=el(table,'tr')
      if(run===flow.run)line.setAttribute('aria-current','step')
      const jump=err=>{
        const out={mode:err?'errors':'clay',err:err==='outline'?'':err,
          before:false,panel:'',source:['depth','normal'].includes(err)?err:'source',yaw:0,pitch:0,crop:false,raw:false}
        if(orbit())Object.assign(out,{mx:null,my:null,cause:'',note:''})
        $('inspector').close()
        chooseMethod(run,out)
      }
      button(el(line,'th'),r.label,()=>jump(''))
      for(const field of columns){
        const rate=field==='outline'?r.outline:r[field][s.band]/r.valid
        const b=button(el(line,'td'),areaText(rate),()=>jump(field))
        b.title=r.label+' · '+field+' errors'
      }
    }
    if(front.balance){
      const r=front.balance[flow.run]
      el(root,'p','“Both” means the depth and direction agree at the same point. Scores cover all '+
        number(r.valid)+' measured points. Outline overlap is '+areaText(trial().outline)+'.')
      if(r.outlineMissing){
        el(root,'p','The new outline excludes '+number(r.outlineMissing)+' mask pixels near the floor. '+
          (r.measuredMissing?number(r.measuredMissing)+' had predictions and count as misses in every column.':
          'All measured points remain on the surface.'))
      }
      if(tracks)return
      if(offerArms&&s.region!=='torso')armComparison(root)
      if(offerRim&&s.region!=='torso')rimComparison(root)
      if(front.pairs?.fans?.[flow.run]?.blend)blendChecks(root)
      if(front.pairs?.fans?.[flow.run]?.directions)cropChecks(root)
      if(front.pairs?.fans)adjacentChecks(root)
      depthChecks(root)
      if(front.optics)lensChecks(root)
    }else{
      el(root,'p','Whole front · '+number(trial().valid)+' valid rays. The outline includes unsupported edges. Normals come from the first visible triangle.')
    }
    el(root,'h3',trial().label)
    el(root,'p',trial().note)
    if(front.pairs?.steep)turnEvidence(root)
    if(front.pairs?.folds&&!front.pairs.fans)foldEvidence(root)
    if(front.jaw)jawEvidence(root)
    if(front.edges)coverChecks(root)
    if(front.relief)faceEvidence(root)
    if(front.consistency||front.wider)windowChecks(root)
    el(root,'p','A single front cannot reveal the underside of the jaw. No other camera has been added.')
  }
  function growth(){
    if(front)return frontQuality()
    const root=drawer('View quality')
    const stop=quality?.first
    const jump=(t,metric,before=false)=>{
      const out=pickStep({...s,page:'sculpt',pin:false,panel:'',changes:false,before:false},t.index)
      Object.assign(out,{mode:metric?'errors':'clay',err:metric==='outline'?'':metric,before,
        source:metric&&metric!=='outline'?metric:'source',yaw:0,pitch:0,crop:false,raw:false})
      if(s.yaw||s.pitch)for(const k of ['mx','my','cause','note'])delete out[k]
      $('inspector').close()
      if(metric)change(fitView(out),true,false)
      else change(out)
    }
    if(stop?.step){
      el(root,'h3','Stop at step '+stop.step+' · '+longName(stop.view),'warning')
      el(root,'p',stop.state==='needs-work'?
        number(stop.missing)+' missing pixels and '+number(stop.outside)+' outside the silhouette. Later steps are experiments. A lock keeps earlier mistakes too.':
        'The registered surface still differs from the target. Later steps are experiments.')
    }else el(root,'p','Exploratory sequence. A lock preserves earlier geometry, including any errors.')
    const bands=el(root,'nav',null,'bands')
    if(quality)for(const [i,d] of limits.depth.entries()){
      const b=button(bands,d+' / '+limits.normal[i],()=>{
        s.band=i
        save()
        refresh().catch(fail)
      })
      active(b,s.band===i)
    }
    el(root,'p','Choose a score to see its errors. Fixed shows how much of the final surface, including inferred areas, can no longer move.')
    const table=el(root,'table',null,'accuracy')
    const head=el(el(table,'thead'),'tr')
    for(const text of ['View','Fixed','Outline','Depth','Normals'])el(head,'th',text)
    const body=el(table,'tbody')
    for(const t of stages){
      const tr=el(body,'tr')
      if(t.index===s.step)tr.setAttribute('aria-current','step')
      const label=t.index+' · '+angles(t.name)
      const view=button(el(tr,'th'),label,()=>jump(t,''))
      view.title='Open step '+label
      el(tr,'td',areaText(t.share))
      const stats=quality?.steps[t.build]?.[t.name]
      const [outline,depth,normal]=t.here.incoming
      if(quality&&(!stats||['depth','normal'].some((k,i)=>Math.abs(stats[k][2]/stats.valid-[depth,normal][i])>.000001)))
        throw Error('Wrong incoming scores')
      for(const [k,value] of [['outline',outline],['depth',depth],['normal',normal]]){
        const n=stats&&k!=='outline'?stats[k][s.band]/stats.valid:value
        const cell=el(tr,'td')
        if(!stats&&k!=='outline'){cell.textContent=areaText(n);continue}
        const b=button(cell,areaText(n),()=>jump(t,k))
        b.title='Step '+label+' · '+(metricNames[k]||'Outline errors')
        b.setAttribute('aria-label',b.title+' · '+areaText(n))
      }
    }
    el(root,'p','Scores use the whole incoming frame at each step. Outline measures overlap. Missing valid rays count against depth and normals.'+
      (quality?' The limits help locate errors. They cannot certify a perfect match.':' The saved limits are 20 mm and 25°.'))
    const blocked=stages.find(t=>t.here.ceiling!=null&&t.here.ceiling<1)
    if(blocked){
      el(root,'h3','First conflict · '+longName(blocked.name))
      el(root,'p','The earlier surface already extends beyond this outline. Filling every gap at step '+blocked.index+
        ' could reach at most '+areaText(blocked.here.ceiling)+' overlap. Recheck the camera and earlier fit first.')
      if(blocked.index>1)button(root,'Compare outlines before and after',()=>jump(blocked,'outline',true))
    }
    const low=stages.find(t=>angles(t.name)==='Low rear')
    if(low&&!first.frames.some(f=>f.target?.[1]<0&&Math.abs(f.target[0])<90)){
      el(root,'h3','Missing view under the chin')
      el(root,'p','The low camera faces the back of the head. A low frontal view would show the underside of the jaw.')
      button(root,'Inspect low rear',()=>{
        $('inspector').close()
        const out=fitView({...s,page:'inputs',step:low.index,mode:'clay',source:'source',field:'normal',
          changes:false,before:false,pin:false,panel:'',err:'',raw:false},low.index-1)
        change(followRegion(out,'head',source(out.v)),true,false)
      })
    }
  }
  function explainMaps(root,sample,reading){
    const box=el(root,'section',null,'mapGuide')
    const normal=channel()==='normal',fit=alignedCrop()
    const frameBox=quality?.windows?.[stage().build]?.[frame().name]?.[s.region]?.box
    const dims=pair=>pair.map(number).join(' × ')
    el(box,'h3',normal?'Which way does the surface face?':'How far away is the surface?')
    el(box,'p',normal?'The left colours predict the direction of the surface at each point. Tiny colour changes can show a fold. A sharp black edge can be a gap in the prediction.':
      'Each grey map estimates distance. The body and close-up use different grey scales. Use Section to read differences in millimetres.')
    el(box,'p','Switching the prediction leaves the sculpt unchanged. Compare this spot with the photo to check the outline.')
    const bar=el(box,'nav')
    button(bar,'Check photo and clay here',()=>{
      $('inspector').close()
      commit({source:'source',mode:'clay',err:'',before:false,crop:false,raw:false,
        yaw:0,pitch:0,panel:'',changes:false})
    })
    if(originalsAvailable()){
      const prompt=pinned()?'Mark':'View centre'
      el(box,'h3',prompt+' · '+(s.crop?'close-up':'body')+' before filtering')
      if(reading){
        const {pixel,normal,depth,reason}=reading
        info(box,'Original pixel',pixel.join(', '))
        info(box,'Normal x, y, z',normal.map(v=>v.toFixed(4)).join(', '))
        info(box,'Raw depth',depth.toFixed(6))
        info(box,'Original sample',reason)
        el(box,'p','The normal uses image right, up and toward the camera. Raw depths use the model’s own scale.'+
          (reason==='Grazing or back facing'?' The body score skipped directions with z at or below 0.16.':''))
      }else el(box,'p',orbit()?'Return to the front camera to inspect a pixel.':'The point is outside this map.')
      el(box,'p',check?'Photo mask and Unmasked show the same prediction. Only visibility changes.'+
        (front.nativeMaps.items[s.crop?s.region:'frame'].scoreMask?' Scored only hides excluded points inside the photo outline.':''):
        'The default clips only to the photo outline. Mask shows the earlier filtered preview. Every value remains available.')
      if(check&&!s.masked)button(bar,'Open old filtered preview',()=>{
        $('inspector').close()
        commit({panel:'',masked:true,edge:'',scored:false,backdrop:false})
      })
      button(bar,s.backdrop?'Hide the background':'Include background predictions',()=>{
        $('inspector').close()
        commit({panel:'',masked:false,edge:'',scored:false,backdrop:!s.backdrop})
      })
    }
    el(box,'h3','Body · scoring map')
    const base=frame().shape.slice().reverse()
    const counts=frameBox?' This region covers '+dims([frameBox[2]-frameBox[0],frameBox[3]-frameBox[1]])+' cells on that grid.':''
    el(box,'p',(base[0]===1364&&base[1]===2046?'The body map starts at 682 × 1,023. ':'')+
      'We score it on a '+dims(base)+' grid.'+counts+' Excluding uncertain edges can make a fingertip look shorter or jagged.')
    const region=front.nativeMaps?.items[s.region]?.body
    if(region){
      info(box,'Area on the original map',dims(region.size)+' px')
      info(box,'Originally included',number(region.counts.Included)+' of '+number(region.visible))
    }
    el(box,'h3','Close-up · separate prediction')
    el(box,'p','The model saw one region from the same photo.'+
      (sample?' It mapped '+dims([sample.box[2]-sample.box[0],sample.box[3]-sample.box[1]])+
        ' original pixels to '+dims([768,1024])+' pixels.':'')+
      ' It can resolve smaller folds and can also mistake a change in colour for a ridge.')
    if(normal&&fit){
      el(box,'h3','Rotated · used for local shape')
      el(box,'p','One '+Math.hypot(...fit.rotation).toFixed(2)+'° rotation brings all the close-up directions into the body camera. Pixel locations and differences between neighbouring directions stay the same.')
      if(sample){
        el(box,'h3','Same points on the same sculpt')
        el(box,'p','Each row counts directions within 5° at the same '+number(sample.valid)+' close-up points. The body estimate here is sampled before the scoring mask. Its score in the main view uses the body grid.')
        for(const [name,n] of [['Body prediction',sample.whole],['Close-up',sample.crop],['Rotated close-up',fit.alignedHits]])
          info(box,name,areaText(n/sample.valid))
        el(box,'p','These measure agreement with estimates from one photo. They cannot prove the true shape.')
      }
    }
  }
  function disclosure(root,label){
    const box=el(root,'details',null,'frontFold')
    el(box,'summary',label)
    return box
  }
  async function inspectFront(ticket){
    const request=++readId
    const box=$('inspector')
    const scroll=docked()?box.scrollTop:0
    const expanded=docked()?[...box.querySelectorAll('details[open] summary')].map(e=>e.textContent):[]
    const root=drawer('Inspect front')
    function leave(extra){
      $('inspector').close()
      commit({panel:'',...extra})
    }
    function select(name,items,value,run){
      const label=el(root,'label',name,'studyPicker frontOption')
      const pick=el(label,'select')
      pick.setAttribute('aria-label',name)
      for(const [key,text] of items)pick.add(new Option(text,key))
      pick.value=value
      pick.onchange=()=>run(pick.value)
    }
    if(canTrace()&&(!s.backdrop&&!s.scored&&!s.masked||sourceStages)){
      const options=[['','Off'],['photo','Photo edge'],['previous','Old mask'],['sculpt','Sculpt edge']]
      if(check.trial)options.push(['contour','Trial edge'])
      if(check.trial?.changes)options.push(['difference','Changed pixels'])
      select('Outline',options,s.edge||'',edge=>commit({edge}))
    }
    const trials=[...new Set(['body','previous',...frontKeys()])]
      .filter(k=>k!==flow.run&&Object.hasOwn(front.methods,k))
    const names=[['','Reference'],...trials.map(k=>[k,front.methods[k].label])]
    if(check?.trial&&s.mode!=='errors')names.splice(1,0,['contour',trialLabel])
    select('Compare with',names,s.before?s.versus||'previous':'',versus=>leave({
      before:!!versus,versus,source:versus?s.source:'source',crop:false}))
    select('Saved check',[['','Choose a check…'],...stops.map(t=>[t.id,t.label+' · '+t.short])],'',key=>{
      if(!key)return
      $('inspector').close()
      advance(key)
    })
    const hint=el(root,'p','Mark a spot on either side. Copy link keeps the camera, stage and note.','frontHint')
    if(s.before||orbit()){
      hint.textContent=s.before?'Both sculpts use the same camera. Switch the left side to Photo, Depth or Normals to inspect a point.':
        'Return to the front camera to compare registered samples.'
      if(comparingContour()){
        const fit=check.trial,t=fit.regions[contourRegion()]
        el(root,'h3','Photo contour trial')
        el(root,'p','The left mesh moves '+number(fit.moved)+' unsupported edge vertices. The same '+number(fit.locked)+' measured points remain fixed. Section and Quality describe the current sculpt on the right.')
        if(fit.contact){
          const c=fit.contact
          info(root,'Scored samples lost',number(c.lost)+' of '+number(c.total))
          info(root,'Pinched finger gaps',number(c.holes)+' of '+number(c.cells.length))
          el(root,'p',c.lost?'Opening every gap loses two scored hand samples. The original measurements remain on the right.':
            'The trial keeps every scored hit. One gap still appears closed at photo resolution.')
        }
        info(root,'Misses repaired',number(t.repaired))
        info(root,'New misses',number(t.introduced))
        el(root,'p','Measured against a colour change in the same photo. This does not establish depth.')
        button(root,'Check trial edge on photo',()=>leave({before:false,source:'source',edge:'contour',yaw:0,pitch:0,crop:false}))
      }
      if(orbit())button(root,'Return to front',()=>leave({yaw:0,pitch:0}))
      return
    }
    function inspectionFold(caption,flag,onopen){
      const detail=disclosure(root,caption)
      detail.classList.add('sampleTrace')
      detail.ontoggle=()=>{
        if(request!==readId||!detail.isConnected||s.panel!=='details')return
        if(detail.open){
          s[flag]=true
          if(onopen)onopen(detail)
          if(!scroll||!expanded.includes(caption))box.scrollTop=detail.offsetTop-(docked()?95:14)
        }else delete s[flag]
        save()
      }
      detail.open=!!s[flag]
      return detail
    }
    const point=pinned()?[s.mx,s.my]:[s.x+.5,s.y+.5]
    const key=s.crop?s.region:'frame'
    const grid=feed()
    const maps=front.nativeMaps
    const get=id=>manifest(data(id+'.json'))
    const collect=g=>g?.tiles?inputPoint(maps,g,point,get):null
    const [raw,chosen,body,rim]=await Promise.all([
      nativePoint(maps,key,point,get),collect(grid),collect(sourceStages?.normal.body),collect(sourceStages?.depth.rim)])
    const [origin,delta,sample]=await Promise.all([
      sourceStages?.trace?bodyOrigin(maps,body,rim,get):null,
      banks?bankAt(front.banks,body,rim,get):changeAt(front.refinement||front.joint,body,rim,get),
      chosen?.numbers&&s.feed==='contacts'?fingerSample(grid,chosen.pixel,get):null])
    if(ticket!==serial||request!==readId||s.panel!=='details')return
    const img=source().size.map((v,i)=>sampleIndex(point[i],v))
    const heading=pinned()?'Marked point':'View centre'
    el(root,'h3',heading+' · photo '+img.join(', '))
    if(pinned()&&s.note)el(root,'p',s.note)
    if(pinned()&&s.cause)el(root,'p','Possible cause · '+s.cause)
    if(delta){
      const sign=delta.mm>0?'+':''
      info(root,'Change from prior fit',sign+delta.mm.toFixed(3)+' mm')
      info(root,'Body pixel '+body.pixel.join(', '),refined?(delta.weight===0?'Unchanged':'Moved'):delta.weight===0?'Fixed':delta.weight===1?'Adjustable':'Near fixed edge')
      el(root,'p','Positive moves toward the camera. This change is measured between the two exported surfaces.')
      if(delta.prior!=null){
        const mm=n=>n.toFixed(3)+' mm'
        if(origin)info(root,'Original body height',mm(origin.z*1000))
        if(delta.mean!=null)info(root,'Four-pass mean',mm(delta.mean))
        info(root,'Prior sculpt',mm(delta.prior))
        info(root,'Bounded jaw',mm(delta.bounded))
        info(root,'Separate slopes',mm(delta.current??(delta.prior+delta.mm)))
        if(delta.head!=null){
          info(root,'Aligned head estimate',mm(delta.head))
          info(root,'Head before alignment',delta.raw.toFixed(6)+' model units')
        }else info(root,'Head estimate','No valid reading')
        info(root,'Body to tight normal',delta.tight.toFixed(2)+'°')
        info(root,'Body to wider normal',delta.wide.toFixed(2)+'°')
        info(root,'Tight to wider normal',delta.crops.toFixed(2)+'°')
        el(root,'p','The head depth comes from this photo. It was aligned away from the jaw and held out of this slope adjustment.')
      }
    }
    if(s.edge==='difference'&&contours){
      const offset=img[1]*source().size[0]+img[0]
      info(root,'Trial at this pixel',contours.reopened.includes(offset)?'Removed inside mask':
        contours.removed.includes(offset)?'Removed outside mask':contours.added.includes(offset)?'Added inside mask':'Unchanged')
    }
    if(s.split!=null&&grid&&s.feed!=='detail'){
      const change=pairedReading(maps,key,raw,grid,chosen)
      if(change){
        const mm=v=>(v*1000).toFixed(3)+' mm'
        if(change.original!=null){
          info(root,'Original height',mm(change.original))
          info(root,'Selected height',mm(change.selected))
        }
        if(change.angle!=null)info(root,'Direction difference',change.angle.toFixed(2)+'°')
        if(!sample&&change.separation>.005)info(root,'Sample centres',change.separation.toFixed(2)+' photo px apart')
      }
    }
    if(grid&&s.feed!=='coverage'){
      const name=$('mapChoice').selectedOptions[0].textContent
      info(root,name,chosen?chosen.reason:'Outside map')
      if(chosen){
        info(root,s.feed==='contacts'?'Contact map pixel':'Input pixel',chosen.pixel.join(', '))
        if(sample){
          const xy=a=>a.map(v=>v.toFixed(2)).join(', ')
          info(root,'Triangle centre in close-up',xy(sample.centre))
          if(sample.prior!=null&&chosen.reason!=='Kept prior plane'){
            info(root,'Read normal at',xy(sample.sample))
            const item=maps.items[key]
            const shift=sample.sample.map((v,i)=>(v-sample.centre[i])*(item.box[i+2]-item.box[i])/item.size[i])
            info(root,'From triangle centre',Math.hypot(...shift).toFixed(2)+' photo px')
            if(sample.prior)info(root,'Prior plane weight',(100*sample.prior).toFixed(2)+'%')
          }
          el(root,'p','Colour shows the direction requested from the fitter. Black leaves the earlier shape alone. The comparison uses the original pixel under the mark.')
        }
        if(chosen.numbers){
          const value=chosen.numbers.map(v=>v.toFixed(6)).join(', ')
          const label={metres:'Height in metres','log metres':'Log height in metres',model:'Model depth',
            direction:'Normal x, y, z',chart:'Solver direction'}[chosen.units]
          info(root,label,value)
        }
      }
    }
    if(s.split!=null&&s.feed==='detail'){
      const larger=await collect(sourceStages.normal.normal1536)
      if(request!==readId||ticket!==serial)return
      if(larger?.numbers){
        info(root,'1,536 prediction pixel',larger.pixel.join(', '))
        info(root,'Original normal',larger.numbers.map(v=>v.toFixed(5)).join(', '))
      }
    }else if(raw){
      info(root,s.crop?'Close-up pixel':'Original body pixel',raw.pixel.join(', '))
      info(root,'Original normal',raw.normal.map(n=>n.toFixed(5)).join(', '))
      info(root,'Original depth',raw.depth.toFixed(6))
      info(root,s.crop?'Alignment sample':'Body sample',raw.reason)
    }else el(root,'p','Outside the original field.')
    if(body&&rim){
      const label=!rim.numbers?body.numbers?'Measurement cut':origin?.borrowed?'Inferred, then cut':'Outside the front':
        body.numbers?'Body measurement':'Inferred support'
      info(root,'At the body grid',label)
      if(s.feed==='coverage'){
        const [,measured,inferred,cut]=grid.counts
        info(root,'Teal · measured',number(measured))
        info(root,'Gold · inferred',number(inferred))
        info(root,'Red · cut from front',number(cut))
      }
      if(origin?.borrowed)info(root,'First solve copied from',origin.source.join(', '))
      if(origin?.restored)info(root,'Eye sample','Restored from four original pixels')
      if(origin?.cut)el(root,'p','The floor cut removes this location before the hollow is built.','frontHint')
      else if(!body.numbers&&rim.numbers)
        el(root,'p','The body grid has no measurement here. The fitter extended the surface to this point. A local prediction may still guide its shape.','frontHint')
      if(origin){
        const t=sourceStages.trace
        const caption=origin.borrowed?'Source pixels of the copied point':'Source pixels of this body measurement'
        const detail=inspectionFold(caption,'weights')
        const show=v=>(v*1000).toFixed(3)+' mm'
        info(detail,'Body grid',origin.source.join(', '))
        info(detail,'First depth',show(origin.z))
        info(detail,'Original weight kept',origin.mass+' / 16')
        el(detail,'p','Each row gives the original body pixel, its share of the first measurement and its height before interpolation. Excluded pixels contribute zero.')
        for(const entry of origin.parts){
          info(detail,entry.pixel.join(', '),entry.weight?
            (100*entry.weight/origin.mass).toFixed(2)+'% · '+show(entry.z):'0% · '+entry.reason)
        }
        el(detail,'p','The initial grid uses the same shares for depth and unit normals. Directions are normalised again after mixing. Height in metres is ('+t.zero.toFixed(7)+' − model depth) × '+t.scale.toFixed(7)+'. These weights describe the first measurement. Later fits can move the surface.')
        if(raw&&!s.crop&&Math.hypot(...raw.normal)>0){
          const z=raw.normal[2]/Math.hypot(...raw.normal)
          info(detail,'Original unit normal z',z.toFixed(6))
          el(detail,'p','The original direction filter requires unit normal z above 0.16. This check also controls which depths enter the first grid.')
        }
      }
    }
    if(s.err&&pinned())el(root,'p',probe(errors[1].codes,frame().shape,s.mx,s.my,errors[1].repeated,s.band,s.err))
    if(pinned()&&sourceStages)inspectionFold('On the exported sculpt','surface',detail=>{
      if(detail.children.length>1)return
      const position=img.map((n,i)=>(n+.5)/source().size[i])
      const value=now.reading(...position)
      info(detail,'Photo pixel centre',img.join(', '))
      if(!value){
        el(detail,'p','The camera ray misses the mesh. A value in a prediction can still be visible here.')
        return
      }
      const vector=v=>v.map(n=>n.toFixed(5)).join(', ')
      info(detail,'Triangle',number(value.triangle))
      info(detail,'Height',(1000*value.z).toFixed(3)+' mm')
      info(detail,'Triangle normal',vector(value.plane))
      info(detail,'Clay normal',vector(value.smooth))
      info(detail,'Shading difference',value.angle.toFixed(2)+'°')
      el(detail,'p','The normal view shows the triangle direction. Clay interpolates its three vertex normals. Height is measured toward the camera. Model pixels and body grid points nearby have different centres.')
    })
    const how=disclosure(root,'How the maps enter this sculpt')
    el(how,'p','The photo is the common camera. The initial body field has 682 × 1,023 points. The fitter rejects weak edges and steep directions, resamples valid points to twice the width and height, and restores 39 eye samples supported by the original grid.')
    el(how,'p','A second depth averages four offset passes. The solver registers them to the first estimate, adjusts their broad disagreement, then combines height and direction. The rim needs inferred values. Black in Body measurements means that input was excluded.')
    el(how,'p','Local predictions come from the same photo. Each head, hand or foot normal field gets one camera rotation. The torso close-up is a check. Close-up depth helps choose reliable points and does not replace the two body depths.')
    el(how,'p','Original values come from the floating-point arrays. On screen, brighter depth is closer. A close-up has its own grey range. Normal colours show orientation with red facing left. The preview mask only changes visibility.')
    if(raw&&s.crop&&alignedCrop())
      info(how,'Rotation for this close-up',Math.hypot(...alignedCrop().rotation).toFixed(2)+'°')
    if(sourceStages){
      const [,measured,extra]=sourceStages.depth.rim.counts
      info(how,'Body measurements',number(sourceStages.depth.body.counts[1]))
      info(how,'Survive the floor cut',number(measured))
      info(how,'Rim or gap support',number(extra))
      el(how,'p','These are counts across the front. Later steps move vertices and split folds. The right pane always shows the exported geometry.')
    }
    if(check){
      const region=contourRegion()
      const t=check.regions[region]
      const edges=disclosure(root,'Outline checks')
      el(edges,'p','We compared '+number(t.common)+' clear crossings against the largest nearby colour jump. Counts below miss it by more than two photo pixels. Shadows can move that jump.')
      for(const [kind,name] of [['previous','Old mask'],['photo','Photo mask'],['sculpt','Sculpt']]){
        const v=t.commonErrors[kind]
        info(edges,name,number(v.inward)+' inward · '+number(v.outward)+' outward')
      }
      if(check.trial){
        const row=check.trial.regions[region]
        info(edges,trialLabel,number(row.now)+' misses · '+number(row.introduced)+' new')
        if(check.trial.changes){
          info(edges,'Trial removes',number(row.inward-row.cutSubject)+' outside mask')
          if(row.cutSubject)info(edges,'Inside finger gaps',number(row.cutSubject)+' removed')
          info(edges,'Trial adds',number(row.outward)+' inside mask')
        }
      }
      const q=check.previews?.[key]
      if(q){
        info(edges,'Inside photo mask',number(q.photo))
        info(edges,'Also scored',number(q.both))
        info(edges,'Scored outside mask',number(q.outside))
      }
      if(s.region==='head')info(edges,'Typical normal turn past crown',check.turns.crown.turnPx[1]+' photo px')
      el(edges,'p','The outline is a visual guide. It does not repair the mesh. The colour edge and the predicted surface turn can disagree.')
      if(mapVisible())button(edges,'Open earlier filtered preview',()=>leave({feed:'',masked:true,scored:false,edge:'',backdrop:false}))
    }
    const keys=disclosure(root,'Controls')
    if(docked()){
      for(const row of root.querySelectorAll('details:not(.sampleTrace)'))row.open=expanded.includes(row.querySelector('summary')?.textContent)
      box.scrollTop=scroll
    }
    el(keys,'p','Drag the photo to pan or drag the sculpt to orbit. Shift-drag to pan either side. Scroll to zoom. Double-click the sculpt to restore the angle.')
    el(keys,'p','← and → move between areas. F fits the body. N compares normals, D compares depths and C returns to photo and clay. M marks a spot.')
  }
  async function details(ticket){
    if(simple())return inspectFront(ticket)
    const f=frame(),t=stage(),dataRow=current.stats.views[f.name]
    const showGuide=front&&!inputs()&&mapVisible()
    const root=drawer(showGuide?'Reading the maps':inputs()?'Reference details':'Step '+s.step+' · '+longName(t.name))
    const panel=(name)=>{el(root,'h3',name);return el(root,'section')}
    if(pinned()){
      const mark=panel('Mark · '+$('where').textContent)
      if(s.note)el(mark,'p',s.note)
      if(s.cause)el(mark,'p','Possible cause · '+s.cause)
      if(s.err)el(mark,'p',probe(errors[1].codes,f.shape,s.mx,s.my,errors[1].repeated,s.band,s.err)+' on the current export.')
    }
    if(sensor()){
      const pair=s.against&&s.against!==s.sensor?[leftSensor(),sensor()]:[sensor()]
      for(const item of pair){
        const card=panel(item.label+' · '+item.short)
        info(card,'Native map',number(item.width)+' × '+number(item.height)+' px')
        if(item.box)info(card,'Window · original px',item.box.slice(2).map(number).join(' × ')+' at '+item.box.slice(0,2).map(number).join(', '))
        for(const [label,value] of Object.entries(item.detail))info(card,label,value)
        el(root,'p',item.note)
      }
      el(root,'p',sensors.explanation||'Slopes come from adjacent depth samples on the native grid. A single scale and offset align depth to the original estimate. Nano slopes use the requested scale. The displayed depth range can vary between models.')
      el(root,'p',sensors.residual?'The original quality check compares the unmodified mesh with the registered predictions. Similar patterns in the simulation suggest a sampling effect. They cannot establish true depth.':'The tests compare predictions on this same photo. Neither the original field nor a second reading is physical ground truth. The sculpt scores stay tied to the original registered targets.')
      return
    }
    const sample=detailSample()
    if(showGuide){
      const point=pinned()?[s.mx,s.my]:[s.x+.5,s.y+.5]
      const key=s.crop?s.region:'frame'
      const reading=originalsAvailable()&&!orbit()?await nativePoint(front.nativeMaps,key,point,id=>manifest(data(id+'.json'))):null
      if(ticket!==serial||s.panel!=='details')return
      explainMaps(root,sample,reading)
    }
    if(sample){
      const pair=panel('Same photo · Two normal estimates')
      info(pair,'Common crop pixels',number(sample.valid))
      info(pair,'Over 10° apart',areaText(sample.conflict/sample.valid))
      el(root,'p','One direction cannot be within 5° of both predictions where they differ by more than 10°. The common sample includes only usable pixels with warm colour in this window. It can include neighbouring surfaces.')
      if(!s.conflict)button(root,'Show prediction conflict',showConflict)
      if(s.v===s.step-1){
        const test=panel('Step '+s.step+' · Within 5° at crop resolution')
        info(test,'Whole image estimate',areaText(sample.whole/sample.valid))
        info(test,'Raw crop estimate',areaText(sample.crop/sample.valid))
        info(test,'Matches both raw fields',areaText(sample.both/sample.valid))
        info(test,'Best possible for both', '≤ '+areaText(1-sample.conflict/sample.valid))
        const fit=alignedCrop()
        if(fit){
          const comparison=panel('Crop in the body camera')
          info(comparison,'Single rotation',Math.hypot(...fit.rotation).toFixed(2)+'°')
          info(comparison,'Aligned crop estimate',areaText(fit.alignedHits/fit.count))
          info(comparison,'Whole image and aligned crop',areaText(fit.both/fit.count))
          info(comparison,'Still over 10° apart',areaText(fit.conflicts/fit.count))
          el(root,'p','The solver uses one rotation for this entire crop. The aligned score measures fit to an input. Use the wider window as a separate check.'+
            (fit.restored?' The preview shows '+number(fit.restored)+' eye pixels outside the colour mask. Neither score counts them.':''))
        }
        el(root,'p','Same first-hit triangles and same crop pixels for both tests. '+number(sample.missing)+' missed rays count against both. The registered target uses a different grid and includes other pixels.')
      }
    }
    if(!inputs()){
      const build=panel(tag(s.step))
      if(front)info(build,'Trial',trial().label)
      else if(flow.run!=='ten')info(build,'Saved sequence',report.locks.cases[flow.run].trial.title)
      info(build,'Scale',current.scale)
      info(build,'New triangles',number(t.here.triangles-t.previous))
      if(front){
        const chart=current.diagnostic.chart
        if(chart){
          info(build,'Copied from fitted field',number(chart.front)+' / '+number(chart.front))
          info(build,'Rim without a measurement',number(chart.inferred))
        }
        info(build,'Sharp folds over 50°',current.stats.bends.metres.toFixed(2)+' m')
        el(root,'p',current.note)
        if(chart)el(root,'p','The export reproduces the fitted heights. The scores below test the original model estimates separately.')
      }else info(build,'Final area fixed',areaText(t.share))
      info(build,'Connected pieces',t.here.components)
      if(s.step>1)info(build,'Earlier visible normals unchanged',number(t.proof.stable))
      el(root,'p',s.step===1?'The front is open at the back. Drag the clay to look inside.':
        'Earlier camera hits, empty rays and visible normals stayed fixed. The surface area includes inferred patches. It does not measure accuracy.')
      if(current.settings?.trial?.recipe?.calibrate?.length)el(root,'p',current.note)
      const scores=panel(longName(f.name)+' · '+usage())
      const compare=previous?.stats.views[f.name]
      const delta=fn=>(compare?percent(fn(compare))+' → ':'')+percent(fn(dataRow))
      info(scores,'Outline overlap',delta(v=>v.iou))
      info(scores,'Depth within '+Math.round(1000*dataRow.depth.tolerance)+' mm',delta(v=>v.depth.within))
      info(scores,'Normals within '+dataRow.angle.tolerance+'°',delta(v=>v.angle.within))
      info(scores,'Missing / outside pixels',number(dataRow.missed)+' / '+number(dataRow.outside))
      if(previous)el(root,'p','Previous → current at the same camera. Measurements stay fixed during free orbit.')
      el(root,'p','Depth and normals are model estimates. A perfect lock can preserve an incorrect shape.')
      const actions=el(root,'nav')
      for(const [k,label] of [['errors','Outline errors'],['support','Surface support']])
        button(actions,label,()=>{$('inspector').close();fieldMode(k)})
      if(quality)for(const [k,label] of Object.entries(metricNames))
        button(actions,label,()=>{$('inspector').close();fieldMode('errors',k)})
      if(s.err){
        const measurements=auditFrame()
        const failures=panel(metricNames[s.err]+' · Whole frame')
        const missed=dataRow.depth.missing
        info(failures,'Valid rays',number(measurements.valid))
        info(failures,'Without a hit',number(missed))
        for(const [i,value] of measurements[s.err].entries())
          info(failures,'Outside '+limits[s.err][i]+' or missing',number(measurements.valid-value))
        const area=localScore()
        if(area){
          const [x,y,x1,y1]=area.box
          const section=panel((focusTargets(source()).find(t=>t.id===s.region)?.label||'Region')+' · Fixed window')
          info(section,'Registered window',(x1-x)+' × '+(y1-y)+' px')
          info(section,'Valid rays',number(area.valid))
          info(section,'Without a hit',number(area.missed))
          for(const [i,value] of area[s.err].entries())
            info(section,'Within '+limits[s.err][i],areaText(value/area.valid))
          el(root,'p','This rectangle follows the saved crop. Other visible surfaces in it count too. Panning and zooming keep this sample fixed. Choose Fit for the whole frame.')
        }
        if(s.err==='allThree')el(root,'p','Red means no single height can fit both readings at this tolerance. Among compatible readings, gold misses depth, violet misses direction and white misses both. Blue marks a missing surface. Teal passes all three tests.')
        else el(root,'p','Grey marks rays within tolerance. Dark edges have no valid prediction. The colours compare the first visible triangle with the registered numerical target.')
      }
    }
    const photo=source(),camera=panel('Source · '+longName(f.name))
    if(photo.size)info(camera,'Original',photo.size.map(number).join(' × ')+' px')
    info(camera,'Registered maps',f.shape.slice().reverse().map(number).join(' × ')+' px')
    if(f.target)info(camera,'Requested yaw / pitch',f.target.map(v=>v+'°').join(' / '))
    if(f.angle)info(camera,'Fitted yaw / pitch',f.angle.map(v=>v+'°').join(' / '))
    if(inputs()||windowMap){
      if(raw())info(camera,windowMap?'Crop prediction':'Full-frame prediction',number(field.naturalWidth)+' × '+number(field.naturalHeight)+' px')
      if(windowMap){
        info(camera,'Crop on original',windowMap.box.slice(2).map(number).join(' × ')+' px')
        if(windowMap.stats){
          info(camera,'Same region on full-frame map',windowMap.stats.pixels.join(' × ')+' px')
          if(Number.isFinite(windowMap.stats.normal))info(camera,'Median difference in normals',windowMap.stats.normal+'°')
        }
        el(root,'p','The crop uses the same colour image. More samples can reveal finer features. The two estimates can also disagree.')
      }
      el(root,'p','Target shows the registered map used for scoring. The solver can use other estimates. The full frame and the crop are separate predictions from the same photo. Red faces left in the normal displays. Each depth prediction has its own contrast.')
    }
    if(checking())el(root,'p','This image comes from a separate attempt by the same generator. It was never used to fit the surface.')
    else el(root,'p','The requested angle is a label. The estimated camera can differ from it. Zoom into the photo to inspect native pixels.')
    const files=panel('Files and comparisons')
    const nav=el(files,'nav')
    link(nav,'Original photo ↗',originals(photo.source+'.png')).target='_blank'
    if((inputs()||windowMap)&&mapVisible()){
      link(nav,'Full frame ↗',originals(prediction(photo,channel()))).target='_blank'
      if(windowMap)link(nav,s.aligned?'Aligned crop ↗':'Crop ↗',originals(windowMap.key)).target='_blank'
      link(nav,'Target ↗',data(f.images[channel()])).target='_blank'
    }
    if(!checking()){
      const href='/references/?'+new URLSearchParams({person:flow.subject,a:flow.native,b:flow.native,u:f.name,v:f.name,l:'depth',r:'normal'})
      link(nav,'Reference inspector',href)
    }
    if(!inputs()){
      link(nav,'Download sculpt',data(current.glb)).download=current.glb
      const params=new URLSearchParams({a:front?baseline().build:t.parent||t.build,b:t.build,v:s.v,mode:s.mode,source:s.source})
      for(const k of ['x','y','yaw','pitch','z','light','mx','my','cause','note'])if(s[k]!=null)params.set(k,s[k])
      link(nav,'Compare side by side','?'+params)
      if(front?.job)link(nav,'Source and inputs','/references/?'+new URLSearchParams({person:flow.subject,a:flow.native,b:flow.native,u:f.name,v:f.name,region:'Fit'}))
      else if(front)link(nav,'Ten-step study','?walk='+front.archive+'&step=1')
      else link(nav,'Study report','/references/?'+new URLSearchParams({orbit:s.walk,lock:flow.run,shot:s.step}))
      link(nav,'Record '+t.build.slice(0,10)+' ↗',data(t.build+'.json')).target='_blank'
    }
  }
  controls()
  await refresh()
}
