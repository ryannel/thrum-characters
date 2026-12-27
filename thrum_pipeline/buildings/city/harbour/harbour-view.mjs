// The paired GLBs work without this rig. Use the actual water normal and the
// authored fixture anchors when previewing right here in the browser.
import * as T from 'three'
import { Water } from 'three/addons/objects/Water.js'

export function cameras(add,d){
  const m=d/2, step=Math.min(d/80,1)
  add('Street',[m-15*step,-31.5,2.1],[m+2.7*step,0,6.7],39)
  add('Opposite bank',[m+13*step,-28.3,1.67],[m-6.2*step,0,6.25],37)
  add('Elevation',[m,-d*1.05,9.3],[m,0,9.3],38)
  add('Pavement',[d*.84,-6.69,1.71],[d*.84-13,-2.61,4.43],55,'road')
  add('Shops',[m+.94,-7.88,1.7],[m+6.6*step,0,2.74],37)
  add('Corner',[m+30*step,-8.57,2.18],[m+10*step,-2.47,5.08],47)
  add('Rooftops',[m-21.91*step,-32.78,37.18],[m+2,1.14,8.98],46)
  add('Roof detail',[m+2*step,-9.43,20.36],[m+13.8*step,2.61,14.4],32)
  add('Windows',[m-8.5*step,-7.21,6.35],[m-1.61*step,0,6.49],29)
}

export function harbour({data,near,renderer,scene,sun,ambient,camera,draw,refresh}){
  let plane=null, water=null, night=false, motion=false, frame=null
  const materials=new Set()
  const id=key=>document.getElementById(key)
  const dusk=id('dusk'), ripple=id('ripples')
  const sources=(data.fixtures||[]).map(r=>({
    at:new T.Vector3(r[0],r[2],-r[1]), power:r[3]
  }))
  const active=Array.from({length:Math.min(7,sources.length)},()=>{
    const point=new T.PointLight(0xffb978,0,7.4,2)
    point.visible=false
    scene.add(point)
    return point
  })
  near.traverse(obj=>{
    if(!obj.isMesh)return
    materials.add(obj.material)
    if(obj.material.name==='Sea')plane=obj
  })
  if(plane && plane.material.normalMap && renderer.extensions.has('EXT_color_buffer_float')){
    const box=new T.Box3().setFromObject(plane), center=box.getCenter(new T.Vector3())
    const size=box.getSize(new T.Vector3())
    const waves=plane.material.normalMap
    waves.wrapS=waves.wrapT=T.RepeatWrapping
    const width=innerWidth<600?512:1024
    water=new Water(new T.PlaneGeometry(size.x,size.z),{
      waterNormals:waves, textureWidth:width, textureHeight:width/2,
      waterColor:0x26657a, sunColor:0xfff0cc, distortionScale:3.26, clipBias:.003
    })
    water.material.uniforms.size.value=10.4
    water.rotation.x=-Math.PI*.5
    water.position.copy(center)
    water.receiveShadow=true
    // Keep the original mesh in the model only as an unlit fallback.
    plane.removeFromParent()
    near.add(water)
  }
  function update(){
    scene.background.setHex(night?0x40567c:0xb1d6ef)
    sun.intensity=night?.48:3.58
    ambient.intensity=night?.41:1.04
    ambient.color.setHex(night?0x8db0ff:0xfffaff)
    sun.color.setHex(night?0xaecaff:0xffe6c6)
    scene.environmentIntensity=night?.058:.16
    renderer.toneMappingExposure=night?1.19:1.025
    const colour={LanternScreen:0xffc882,RoomHoney:0xffbc64,RoomAmber:0xed8a38,ShopInterior:0xcd6823,Light:0xffd284}
    for(const mat of materials)if(Object.hasOwn(colour,mat.name)){
      mat.emissive.setHex(colour[mat.name])
      mat.emissiveIntensity=night?(mat.name==='Light'?3.4:1.45):(mat.name==='Light'?.87:0)
    }
    const shortlist=sources.map(p=>[p,p.at.distanceToSquared(camera.position)])
      .sort((a,b)=>a[1]/a[0].power-b[1]/b[0].power)
    active.forEach((lamp,i)=>{
      const p=shortlist[i][0]
      lamp.position.copy(p.at)
      lamp.intensity=p.power*.28
      lamp.visible=night&&near.visible
    })
    if(water){
      const params=water.material.uniforms
      params.sunDirection.value.copy(sun.position).sub(sun.target.position).normalize()
      params.sunColor.value.setHex(night?0x4d5274:0xffecb8)
      params.waterColor.value.setHex(night?0x0d334b:0x25626d)
    }
    dusk.hidden=!near.visible
    ripple.hidden=!water||!near.visible
  }
  function animate(now){
    if(!motion)return
    if(near.visible&&water){
      water.material.uniforms.time.value=now*.00037
      draw()
    }
    frame=requestAnimationFrame(animate)
  }
  function run(enabled){
    motion=enabled
    ripple.setAttribute('aria-pressed',String(enabled))
    ripple.textContent=enabled?'Still water':'Ripples'
    cancelAnimationFrame(frame)
    if(enabled)frame=requestAnimationFrame(animate)
  }
  function light(value){
    night=value
    dusk.textContent=night?'Daylight':'Dusk'
    dusk.setAttribute('aria-pressed',String(night))
    update()
    refresh()
  }
  ripple.onclick=()=>run(!motion)
  dusk.onclick=()=>light(!night)
  return {update,reset(){run(false);light(false)}}
}
