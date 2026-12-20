// Keep the chosen stage and camera when moving between people. A crop, a
// previous attempt and an area number are meaningful only within one person.
export function stepLabel(step,views,total){
  if(step.refined)return 'Refined'
  if(step.rigged)return step.title
  if(total<=4)return step.title
  const camera=views[step.used.at(-1)]
  return step.stage+' '+camera.title
}

export function stepStatus(step){
  if(!step)return 'Loading…'
  if(step.firstFit)return 'First fit · Archived'
  if(step.rigged)return step.reviewed?'Rigged clay · Reviewed':'Rigged clay · In review'
  if(step.previous)return 'Earlier attempt'
  if(step.trial)return step.trialTitle?'Trial · '+step.trialTitle:'Trial · In review'
  if(step.refined)return 'Refined surface · In review'
  if(step.joined)return 'Joined surface · In review'
  return step.stage===1?'Front sample':'Raw merge · Step '+step.stage
}

export function destination(id, search=location.search,hasControl=false,surface=false,waiting=false){
  const copy=new URLSearchParams(search)
  for(const key of ['take','previous','inspect','area','marks','pair','stamp','depth','test','followSculpt'])copy.delete(key)
  if(!hasControl&&(id?.endsWith('~clean')||!id))copy.delete('baseline')
  if(id&&waiting&&!surface){
    // A front stamp and a joined surface do not have matching stages.
    copy.delete('stage')
    copy.delete('baseline')
    copy.set('followSculpt','')
  }
  if(!id&&surface)copy.set('joined','')
  if(id)copy.delete('joined')
  return (id?(copy.has('baseline')?'/control/':surface?'/work/':'/people/')+encodeURIComponent(id)+'/':'/compare/')+'?'+copy
}
// Preserve the camera, zoom and layers, never carry over a measured patch
// or an incompatible partial stage when switching to a two-export archive.
export function fitLink(id,first,search){
  const copy=new URLSearchParams(search)
  for(const key of ['take','previous','inspect','area','stamp','test','baseline','followSculpt','additions'])copy.delete(key)
  if(!['10','11'].includes(copy.get('stage')))copy.delete('stage')
  return (first?'/work/':'/first/')+encodeURIComponent(id)+'/?'+copy
}
export function trialLink(id,search,earlier=false,candidate=false){
  const copy=new URLSearchParams(search)
  for(const key of ['stage','take','previous','inspect','area','stamp','test','baseline','followSculpt','additions'])copy.delete(key)
  if(earlier)copy.set('previous','')
  return (candidate?'/candidate/':'/trial/')+encodeURIComponent(id)+'/?'+copy
}
export function nextSurface(person,search){
  if(!person?.surface||!new URLSearchParams(search).has('followSculpt'))return null
  const params=new URLSearchParams(search)
  params.delete('stage')
  return destination(person.id,params,false,true)
}
export async function roster(){
  const req=await fetch('/people.json',{cache:'no-store'})
  if(!req.ok)throw Error('Missing reviewed references')
  const people=await req.json()
  return Promise.all(people.map(async p=>{
    const variant=p.variant??'hybrid'
    let ready=false,stage=0
    if(typeof p.ready==='boolean'&&Number.isInteger(p.stage))return {...p,variant}
    if(['shaved','clean'].includes(variant)){
      const steps=await (await fetch('/people/'+encodeURIComponent(p.id)+'/steps.json',{cache:'no-store'})).json()
      ready=steps.sheet===p.sheet&&steps.steps.some(s=>s.stage===2&&!s.previous&&s.frontFixed)
      stage=steps.steps.at(-1)?.stage??0
    }
    return {...p,group:p.group??p.id,variant,ready,stage}
  }))
}
export function prior(people,group){
  return people.find(p=>p.group===group&&p.variant==='shaved'&&p.ready)??
         people.find(p=>p.group===group&&p.variant==='hybrid')
}
export function currentSculpt(people){
  const joined=people.filter(p=>p.variant==='clean'&&p.surface)
  return joined.find(p=>p.default)??joined[0]??null
}
export function selectedStage(steps,step){
  return steps.find(s=>!s.previous&&s.stage===step)
}

export function subjects(people){
  // Do not mix capture protocols in the default transfer comparison.
  const groups=[...new Set(people.map(p=>p.group))]
  const clean=groups.map(group=>people.find(p=>p.group===group&&p.variant==='clean'&&(p.ready||p.surface)))
  if(clean.every(Boolean))return clean
  const legacy=groups.map(group=>prior(people,group))
  if(legacy.every(Boolean))return legacy
  // A new portrait may only have a front stamp. Give it a personal link
  // immediately without replacing the existing comparison with older data.
  if(clean.some(Boolean))return clean.filter(Boolean)
  return groups.map(group=>people.find(p=>p.group===group))
}

export function commonStages(rows){
  if(!rows.length)return []
  return rows[0].info.steps.filter(s=>!s.previous&&rows.every(r=>
    r.info.steps.some(t=>!t.previous&&!!t.joined===!!s.joined&&!!t.rigged===!!s.rigged&&t.stage===s.stage&&t.used.join()===s.used.join())))
}

export function priorLock(step,key){
  return step?.stage>=3&&!step.rigged&&!step.joined&&step.used.slice(0,-1).includes(key)
    ? 'Unchanged from step '+(step.stage-1)+' · same visible triangles and depth' : ''
}
export function comparison(people,test){
  const skin=people.find(p=>p.id===test&&p.variant==='clean')
  if(skin&&prior(people,skin.group))return [prior(people,skin.group),skin]
  if(beardPairs(people).some(p=>p.group===test))
    return people.filter(p=>p.group===test&&['hybrid','shaved'].includes(p.variant))
  return null
}
export function areaLabel(pixels){
  if(pixels===0)return '0 px²'
  if(pixels<.001)return '<0.001 px²'
  return pixels.toLocaleString(undefined,{maximumSignificantDigits:3})+' px²'
}

export function beardPairs(people){
  return people.filter(s=>s.variant==='hybrid'&&people.some(p=>p.group===s.group&&p.variant==='shaved'))
}
export function caption(people,person){
  if(person.variant==='clean')return person.title+' · Skin only'
  if(!beardPairs(people).some(p=>p.group===person.group))return person.title
  return person.title+(person.variant==='shaved'?' · Clean-shaven':' · With beard')
}
export function nav(people,selected){
  const links=document.getElementById('people')
  if(!links)return
  links.replaceChildren()
  function link(id,text,active){
    const a=document.createElement('a')
    a.textContent=text
    if(active)a.setAttribute('aria-current','page')
    const control=id?people.find(p=>p.id===id)?.control:main.every(p=>p.control)
    if(control)a.dataset.control='yes'
    const params=new URLSearchParams(location.search)
    const joined=location.pathname.startsWith('/work/')||location.pathname.startsWith('/first/')||params.has('joined')||params.has('followSculpt')
    const surface=joined&&(id?people.some(p=>p.id===id&&p.surface):main.filter(p=>p.surface).length>1)
    if(surface)a.dataset.surface='yes'
    const waiting=joined&&id?.endsWith('~clean')&&!surface
    if(waiting)a.dataset.waiting='yes'
    a.href=destination(id,location.search,control,surface,waiting)
    a.dataset.to=id??''
    links.append(a)
  }
  const main=subjects(people)
  const groups=new Set()
  for(const person of [...main,...people]){
    if(groups.has(person.group))continue
    groups.add(person.group)
    const skin=people.find(p=>p.group===person.group&&p.variant==='clean')
    const id=skin?.id??person.id
    link(id,person.title,selected===id)
  }
  if(main.length>1)link(null,main.length===2?'Both':'Compare',!selected)
  links.hidden=people.length<2
}
export function updateLinks(){
  for(const a of document.querySelectorAll('#people a')){
    a.href=destination(a.dataset.to||null,location.search,a.dataset.control==='yes',a.dataset.surface==='yes',a.dataset.waiting==='yes')
  }
}

// A focus is expressed in sensor fractions. Pixel coordinates would point to
// a different feature when a linked sheet has a different native resolution.
export function readFocus(params){
  const at=name=>params.get(name)?.trim()?Number(params.get(name)):NaN
  const cx=at('focusX'),cy=at('focusY')
  if(!(cx>=0&&cx<=1&&cy>=0&&cy<=1))return {cx:.5,cy:.5,scale:1}
  const amount=at('zoom')
  return {cx,cy,scale:amount>1&&amount<=6?amount:2.4}
}
export function writeFocus(params,cx,cy,scale){
  for(const key of ['focusX','focusY','zoom'])params.delete(key)
  if(!(scale>1&&scale<=6&&cx>=0&&cx<=1&&cy>=0&&cy<=1))return
  params.set('focusX',String(+cx.toFixed(6)))
  params.set('focusY',String(+cy.toFixed(6)))
  if(scale!==2.4)params.set('zoom',String(+scale.toFixed(4)))
}

// A fresh pair is installed before its verified third view. Keep showing
// the last complete export during that brief interval.
export function awaitingStage(prior,steps){
  return !!prior?.stage&&!prior.previous&&steps.some(s=>!s.previous&&s.stage<prior.stage)
    &&!steps.some(s=>!s.previous&&s.stage>=prior.stage)
}
