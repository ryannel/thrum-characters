// Coordinates stay lot-local until the whole house is placed as a rigid instance.
import * as T from 'three'
import { portraitPlan,shavingMirror } from './interior-view.mjs'
import { omitShell } from './mask-slot.mjs'
import { walkLine,guidedPose,shopPose } from './route.mjs'

const el=id=>document.getElementById(id)
const vec=([x,y,z])=>new T.Vector3(x,z,-y)
const text=s=>s.toLowerCase().replace(/\b[a-z]/g,k=>k.toUpperCase()).replace(/ +/g,' ')
const leafAngle=T.MathUtils.degToRad

export function mount({house,cell,choice,outer,scene,camera,renderer,controls,sun,refresh,dispose}){
  const v=choice
  const name=o=>o.userData.name||o.name
  const doors=[]
  house.traverse(o=>{if(o.userData.swing_degrees)doors.push(o)})
  if(doors.length!==v.hinges)throw Error('House pivots are missing')
  const direction=cell.opposite?-1:1
  const origin=cell.x+direction*v.offset
  house.position.set(origin,0,-cell.y)
  house.rotation.y=cell.opposite?Math.PI:0
  house.updateMatrixWorld(true)
  const map=p=>p.applyMatrix4(house.matrixWorld)
  const route=walkLine(v)
  const lamps=Array.from({length:5},()=>new T.PointLight(0xffd69a,0,6.6,2))
  const lights=v.lights.map(l=>({...l,point:map(vec(l.position))}))
  const cut=omitShell(outer,v)
  const mirror=v.side_lobby_m?shavingMirror(house,v.lot):undefined
  scene.add(house,...lamps)
  document.body.classList.add('visiting')
  el('panel').dataset.visit=cell.id+'/'+v.lot
  el('panel').dataset.replaced=String(cut.parts)
  el('panel').dataset.replacedTriangles=String(cut.triangles)
  el('panel').dataset.loadedTriangles=String(v.asset.triangles)
  el('inside').querySelector('[value="Bookshop"]').textContent=v.rooms[0].name
  el('inside').querySelector('[value="Workshop"]').textContent=v.rooms[4].name
  el('inside').value='At the door'
  el('stride').value=0
  el('doors').value=0
  el('level').replaceChildren()
  v.levels.forEach((_,i)=>el('level').add(new Option(i?'Storey '+(i+1):'Ground floor',i)))
  function swing(){
    const a=Number(el('doors').value)/90
    for(const door of doors)door.rotation.y=leafAngle(door.userData.swing_degrees)*a
    refresh()
  }
  function frame(){
    const {w,d,levels}=v
    const view=el('inside').value
    const section=view==='Cutaway',floor=view==='Floor',walk=view==='Walk upstairs'
    const isolated=section||floor
    const level=Number(el('level').value)
    el('strideLabel').hidden=!walk
    el('doorsLabel').hidden=walk
    el('level').hidden=!floor
    el('panel').dataset.room=view
    // Isolate only for sectional views. The orbit and door shots keep the street.
    for(const item of scene.children){
      if(item!==house&&item.isGroup)item.visible=!isolated&&item.userData.visitVisible
    }
    for(const obj of house.children){
      const id=name(obj)
      const part=id.split('.')[2]
      obj.visible=(!section||(!id.includes('.Roof.')&&!['Parties','LiningSides'].includes(part)&&!id.endsWith('.F'+(levels.length-1)+'.Lamps')))
          &&(!floor||(id.includes('.F'+level+'.')&&!(camera.aspect<.87?['Lamps','Sconce']:['Parties','LiningSides','Lamps','Sconce']).includes(part)))
    }
    const aim=(from,to,fov)=>{
      camera.position.copy(map(vec(from)))
      controls.target.copy(map(vec(to)))
      camera.fov=fov
    }
    switch(view){
      case 'At the door':aim([w*.55,-8.756,1.682],[w*.48,.6,2.528],43);break
      case 'Bookshop':aim(...shopPose(v));break
      case 'Workshop':aim([w*.362,d+.477,1.61],[.665,d+(v.wing??3.9)*.618,1.261],67);break
      case 'Living room':aim([4.81,.75,levels[1]+1.43],[1.786,2.13,levels[1]+1.142],62);break
      case 'Kitchen':aim([w*.46,d+.41,levels[1]+1.54],[.71,d+2.18,levels[1]+1.06],69);break
      case 'Bedroom':aim([4.7,.74,levels[2]+1.482],[1.41,1.946,levels[2]+.91],62);break
      case 'Floor':aim([w+8,-5.8,20.7+levels[level]],[w*.51,7.55,.31+levels[level]],43);break
      case 'Cutaway':aim([w+18.74,-12.549,16.663],[w*.5,7.28,levels.at(-1)*.545],45);break
      case 'Walk upstairs':{
        const {position,target}=guidedPose(route,Number(el('stride').value)/1000)
        camera.position.copy(map(position))
        controls.target.copy(map(target))
        camera.fov=74
        el('doors').value=90
        break
      }
    }
    mirror?.active(view==='Bookshop'||walk&&camera.position.y<3)
    if(floor&&camera.aspect<.87){
      aim(...portraitPlan(v,camera.aspect,level))
    }else if(isolated&&camera.aspect<1.11){
      camera.position.sub(controls.target).multiplyScalar(1.11/camera.aspect).add(controls.target)
    }
    camera.updateProjectionMatrix()
    controls.update()
    const inside=!(isolated||view==='At the door')
    renderer.toneMappingExposure=inside?1.31:1.04
    const q=lights.slice().sort((a,b)=>a.point.distanceToSquared(camera.position)-b.point.distanceToSquared(camera.position))
    lamps.forEach((light,i)=>{
      const item=q[i]
      light.visible=!!item&&inside
      if(item){
        light.position.copy(item.point)
        light.intensity=item.energy*(item.soft===.21?.07:.16)
      }
    })
    sun.target.position.copy(map(vec([w/2,4.93,6])))
    const a=leafAngle(Number(el('sun').value))
    const offset=new T.Vector3(direction*32*Math.sin(a),26.88,direction*32*Math.cos(a))
    sun.position.copy(sun.target.position).add(offset)
    Object.assign(sun.shadow.camera,{left:-16,right:16,top:16,bottom:-16})
    sun.shadow.camera.updateProjectionMatrix()
    sun.intensity=inside?1.85:3.58
    el('title').textContent=text(v.label)+' · '+el('inside').selectedOptions[0].textContent
    el('strap').textContent=cell.id+'/'+v.lot+'   /   '+levels.length+' storeys'
    el('status').textContent=floor?v.rooms.filter(r=>r.level==='F'+level).map(r=>r.name).join(' · ')
      :v.rooms.length+' spaces · '+v.hinges+' doors · '+v.asset.triangles.toLocaleString('en-US')+' house triangles'
    swing()
  }
  for(const item of scene.children)if(item!==house&&item.isGroup)item.userData.visitVisible=item.visible
  el('inside').onchange=()=>{
    el('doors').value=['Walk upstairs','Cutaway','Floor'].includes(el('inside').value)?90:0
    el('stride').value=0
    frame()
  }
  el('level').onchange=frame
  el('stride').oninput=frame
  el('doors').oninput=swing
  frame()
  return {
    frame,
    leave(){
      scene.remove(...lamps)
      mirror?.dispose()
      dispose(house)
      for(const item of scene.children)if(item.isGroup){
        item.visible=item.userData.visitVisible
        delete item.userData.visitVisible
      }
      cut.restore()
      document.body.classList.remove('visiting')
      for(const key of ['visit','room','replaced','replacedTriangles','loadedTriangles'])delete el('panel').dataset[key]
      for(const key of ['inside','stride','doors','level'])el(key).oninput=el(key).onchange=null
      renderer.toneMappingExposure=1.032
      sun.intensity=3.98
      Object.assign(sun.shadow.camera,{left:-48,right:48,top:48,bottom:-48})
      sun.shadow.camera.updateProjectionMatrix()
    }
  }
}
