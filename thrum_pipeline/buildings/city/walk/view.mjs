import {createWorld,location,doorsFor,roomTarget,angleDiff,distance,limit,lerp,local} from './movement.mjs'
import {describe,routeTo,follow,ahead} from './route.mjs'
import {el,environment,inflate} from './scene.mjs'
import {mapView} from './map.mjs'

const progress=text=>el('progress').textContent=text
const keys=new Set()
const on=(name,action)=>el(name).addEventListener('click',action)
const aim=(p,q)=>Math.atan2(q.x-p.x,q.y-p.y)

function attribution(rows){
  const block=el('credit')
  for(const row of rows.filter(r=>r.credit)){
    block.hidden=false
    const part=document.createElement('span')
    part.textContent=row.credit
    for(const [text,href] of [['Source',row.link],['Licence',row.license_url]]){
      if(!href||!URL.canParse(href)||new URL(href).protocol!=='https:')continue
      const a=document.createElement('a')
      a.textContent=text
      a.href=href
      a.target='_blank'
      a.rel='noopener noreferrer'
      part.append(' · ',a)
    }
    block.append(part)
  }
}

async function start(){
  const data=JSON.parse(el('data').textContent)
  attribution(data.rows)
  const world=createWorld(data,await inflate('fields','deflate'))
  const hinges=doorsFor(world)
  const scene=await environment(world,hinges,progress)
  const first=data.lots.find(h=>h.trade==='Bookshop'&&h.full)??data.lots.find(h=>h.full)
  let p,yaw,pitch,z,day=false,focus=first,trip,looking,frame,clock,toastTimer,locationLabel
  const pad={x:0,y:0,id:null}
  const map=mapView(el('map'),world,point=>{
    try{go(world.nearest(point,.58),'Map point')}
    catch{message('Tap a clear spot on this floor')}
  })
  const canvas=el('view')
  function message(text){
    el('toast').textContent=text
    el('toast').hidden=false
    clearTimeout(toastTimer)
    toastTimer=setTimeout(()=>el('toast').hidden=true,2400)
  }
  function wake(){
    if(!frame) frame=requestAnimationFrame(tick)
  }
  function stop(){
    trip=undefined
    el('bar').classList.remove('moving')
  }
  function beam(target){
    yaw=aim(p,target)
    pitch=target.pitch??-.046
  }
  function windowAt(h) {
    const u=h.trade==='Bookshop'?.358*h.w:h.shop<1.3?h.w*.46:h.w*.235
    const q=world.nearest(location(h,u,-.817))
    return {q,look:{...location(h,h.trade==='Bookshop'?.285*h.w:h.w*.42,4.1),pitch:-.04}}
  }
  function vantage(h,r) {
    const floor=Number(r.level.slice(1))
    if(floor&&r.target[1]<3.12){
      const p=location(h,h.w-2.85,1.067,floor)
      if(world.free(p))return p
    }
    return roomTarget(h,r)
  }
  function lookRoom(h,r) {
    const [u,v]=r.target
    const floor=Number(r.level.slice(1))
    if(!floor&&r===h.rooms[0])
      return {...location(h,h.w*.32,7.3),pitch:-.116}
    if(v<3.12&&floor)return {...location(h,1.228,2.03),pitch:-.201}
    const x=u>h.w*.42?.78:h.w*.58
    const y=v>h.depth?h.depth+h.wing-.58:v+.26
    return {...location(h,x,y),pitch:-.166}
  }
  function jump(h=focus,spot='street'){
    stop()
    keys.clear()
    select(h)
    let target
    if(spot==='window'){
      const {q,look}=windowAt(h)
      p=q
      target=look
    }else if(spot==='rear'){
      p=world.nearest(location(h,h.w*.51,h.depth+h.wing+3.46))
      target={...location(h,h.w*.48,h.depth),pitch:.31}
    }else if(h.full&&/^room\d+$/.test(spot)&&h.rooms[+spot.slice(4)]){
      const room=h.rooms[+spot.slice(4)]
      p=vantage(h,room)
      target=lookRoom(h,room)
    }else{
      p=world.nearest(location(h,.68,-3.97))
      target={...location(h,h.w*.564,1.245),pitch:.088}
    }
    beam(target)
    z=world.height(p)
    hinges.update(p,1)
    if(window.location.protocol!=='file:'||window.location.hash!==('#'+h.key))
      history.replaceState(null,'','#'+h.key+(spot==='street'?'':'/'+spot))
    wake()
  }
  function go(q,text,look) {
    stop()
    try{
      const path=routeTo(world,p,q)
      trip={path,text,look,stall:0}
      el('routeLabel').textContent=text
      el('bar').classList.add('moving')
      wake()
    }catch{message('Choose a clear spot on the walking map')}
  }
  function walkRoom(h,r){
    go(vantage(h,r),r.name,lookRoom(h,r))
  }
  function outside(h){
    go(world.nearest(location(h,h.w*.46,-2.16)),'Pavement',
      {...location(h,h.w*.48,2.38),pitch:.08})
  }
  function routeTick(dt){
    let target,theta=0
    const {path,look}=trip
    if(path.length>1){
      target=ahead(path,1.15)
      if(distance(p,target)<.001)target=path[1]
      theta=angleDiff(yaw,aim(p,target))
      const speed=limit(1.91-Math.abs(theta)*.67,.02,1.88)
      const prev=p
      p=follow(world,path,dt*speed,hinges.blocked)
      if(distance(prev,p)<.00001)trip.stall+=dt
      else trip.stall=0
      if(trip.stall>1.3){
        stop()
        message('Path blocked. Choose another point.')
        return
      }
      pitch=lerp(pitch,limit((world.height(target)-world.height(prev))*.35-.078,-.37,.27),1-Math.exp(-4.9*dt))
    }else if(look){
      theta=angleDiff(yaw,aim(p,look))
      pitch=lerp(pitch,look.pitch??-.052,1-Math.exp(-5.3*dt))
      if(Math.abs(theta)<.013&&Math.abs((look.pitch??-.052)-pitch)<.012)stop()
    }else stop()
    yaw+=limit(theta*(1-Math.exp(-6.25*dt)),-dt*2.83,dt*2.83)
  }
  function tick(now){
    const dt=clock?limit((now-clock)*.001,.001,.12):1/60
    clock=now
    frame=0
    const active=hinges.update(p,dt)
    if(trip)routeTick(dt)
    else {
      const key=(a,b)=>Number(keys.has(a))-Number(keys.has(b))
      yaw+=key('ArrowRight','ArrowLeft')*dt*1.88
      const f=key('KeyW','KeyS')+key('ArrowUp','ArrowDown')+pad.y
      const r=key('KeyD','KeyA')+pad.x
      if(f||r){
        const s=(keys.has('ShiftLeft')?3.29:1.88)*dt/Math.max(1,Math.hypot(f,r))
        p=world.move(p,(f*Math.sin(yaw)+r*Math.cos(yaw))*s,
          (f*Math.cos(yaw)-r*Math.sin(yaw))*s,hinges.blocked)
      }
    }
    const floor=world.height(p)
    z=lerp(z,floor,1-Math.exp(-18*dt))
    const {h,where,floor:level}=describe(world,p)
    if(h!==focus)select(h)
    const inside=!!world.address(p)
    const label=where+' · '+(inside?(level?'Floor '+level:'Ground floor'):(h.full?'Open':'Exterior only'))
    if(locationLabel!==label){
      el('here').textContent=locationLabel=label
      el('enter').textContent=inside?'Go outside':h.full?'Enter shop':'Next open shop'
      el('up').textContent=level?'Downstairs':'Upstairs'
      el('up').hidden=!h.full
      el('window').textContent=inside?'Front window':'Window'
    }
    const info=scene.draw(p,yaw,pitch,z)
    map(p,yaw,trip?.path)
    canvas.dataset.state=JSON.stringify({x:p.x,y:p.y,z,layer:p.layer,yaw,pitch,focus:focus.key,walk:!!trip,
      moving:active,open:hinges.doors.filter(d=>d.t===1).length,triangles:info.triangles,calls:info.calls})
    if(active||trip||keys.size||pad.x||pad.y||Math.abs(z-floor)>.001)wake()
    else clock=undefined
  }
  function select(h) {
    focus=h
    el('shops').value=h.key
    el('street').textContent=data.rows.length>1?(h.sign===1?'North side':'South side')+' · '+h.id:'Market Street · '+h.id
    el('name').textContent=h.title
    const pick=el('rooms')
    pick.replaceChildren(new Option('Walk to…',''))
    pick.add(new Option('Pavement','front'))
    pick.add(new Option('Rear lane','back'))
    let group
    for(const [i,r] of h.rooms.entries()){
      const level=Number(r.level.slice(1))
      const label=level?'Floor '+level:'Ground floor'
      if(group?.label!==label){
        group=document.createElement('optgroup')
        group.label=label
        pick.append(group)
      }
      group.append(new Option(r.name,String(i)))
    }
  }
  for(const h of data.lots){
    const side=data.rows.length===1?'':h.sign===1?'North · ':'South · '
    el('shops').add(new Option(side+h.title+(h.full?'':'  (exterior)'),h.key))
  }
  el('shops').onchange=e=>{jump(world.homes.get(e.target.value));canvas.focus()}
  el('rooms').onchange=e=>{
    const room=e.target.value
    if(room==='front')outside(focus)
    else if(room==='back'){
      const h=focus
      go(world.nearest(location(h,h.w*.5,h.depth+h.wing+3)),'Rear lane',
        {...location(h,h.w*.5,h.depth),pitch:.27})
    }else if(room!=='')walkRoom(focus,focus.rooms[Number(room)])
    e.target.selectedIndex=0
    canvas.focus()
  }
  on('enter',()=>{
    if(world.address(p))outside(focus)
    else if(focus.full)walkRoom(focus,focus.rooms[0])
    else{
      const homes=data.lots.filter(h=>h.full)
      const dist=h=>distance(p,location(h,h.shop,0))
      const h=homes.sort((a,b)=>dist(a)-dist(b))[0]
      walkRoom(h,h.rooms[0])
    }
  })
  on('up',()=>{
    const level=world.grids[p.layer].floor
    walkRoom(focus,focus.rooms.find(r=>r.level===(level?'F0':'F1')))
  })
  on('window',()=>{
    const {q,look}=windowAt(focus)
    go(q,'Front window',look)
  })
  on('stop',stop)
  on('light',()=>{
    day=!day
    scene.time(day)
    el('light').querySelector('span').textContent=day?'Dusk':'Day'
    wake()
  })
  on('reset',()=>jump())
  function drop(){
    keys.clear()
    looking=undefined
    pad.x=pad.y=0
    pad.id=null
    el('joy').firstElementChild.style.transform=''
  }
  addEventListener('blur',drop)
  addEventListener('resize',()=>{scene.resize();wake()})
  addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.target.tagName==='SELECT')return
    if(['ArrowRight','ArrowLeft','ArrowUp','ArrowDown','KeyW','KeyA','KeyS','KeyD','ShiftLeft'].includes(e.code)){
      e.preventDefault()
      stop()
      keys.add(e.code)
      wake()
      return
    }
    if(e.repeat)return
    if(e.code==='Escape')stop()
    if(e.code==='KeyR')jump()
    if(e.code==='KeyH')el('hud').hidden=!el('hud').hidden
    if(e.code==='KeyL')el('light').click()
  })
  addEventListener('keyup',e=>keys.delete(e.code))
  canvas.onpointerdown=e=>{
    if(e.button!==0)return
    canvas.focus()
    stop()
    canvas.setPointerCapture(e.pointerId)
    looking={id:e.pointerId,x:e.clientX,y:e.clientY}
  }
  canvas.onpointermove=e=>{
    if(e.pointerId!==looking?.id)return
    const k=2.24/Math.max(400,Math.min(innerWidth,innerHeight*1.37))
    yaw-=(e.clientX-looking.x)*k
    pitch=limit(pitch+(e.clientY-looking.y)*k,-1.46,1.46)
    looking.x=e.clientX
    looking.y=e.clientY
    wake()
  }
  canvas.onlostpointercapture=()=>{looking=undefined}
  const joy=el('joy')
  joy.onpointerdown=e=>{
    pad.id=e.pointerId
    joy.setPointerCapture(e.pointerId)
    stop()
    joy.onpointermove(e)
  }
  joy.onpointermove=e=>{
    if(pad.id!==e.pointerId)return
    const rect=joy.getBoundingClientRect()
    const dx=e.clientX-rect.x-rect.width*.5,dy=e.clientY-rect.y-rect.height*.5
    const size=Math.max(32,Math.hypot(dx,dy))
    pad.x=dx/size
    pad.y=-dy/size
    joy.firstElementChild.style.transform='translate('+pad.x*30+'px,'+(-pad.y*30)+'px)'
    wake()
  }
  joy.onlostpointercapture=drop
  progress('Lighting the rooms…')
  function deepLink(){
    const [row,id,spot]=window.location.hash.slice(1).split('/')
    jump(world.homes.get(row+'/'+id)??first,spot)
  }
  addEventListener('hashchange',deepLink)
  deepLink()
  el('hud').hidden=false
  requestAnimationFrame(()=>{el('loading').hidden=true;canvas.focus()})
}

start().catch(e=>{
  console.error(e)
  progress('Could not open the street. '+e.message)
})
