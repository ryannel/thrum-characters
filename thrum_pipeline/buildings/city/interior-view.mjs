// Additional rendering for the active house only. Neither routine changes
// the imported mesh, room coordinates or the audited pedestrian trajectory.
import { Reflector } from 'three/addons/objects/Reflector.js'

export function portraitPlan(v,aspect,level){
  const depth=v.d+(v.wing??v.y??3.9)
  const span=Math.max((v.w+1.5)/aspect,(depth+1)*1.744)
  const h=span/(2*Math.tan(24*Math.PI/180))
  const centre=depth*.444
  const z=v.levels[level]
  return [[v.w*.5,centre-.125,z+h],[v.w*.5,centre,z],48]
}

export function shavingMirror(group,id){
  // The three coplanar faces are one primitive, in the local frame of
  // the lot. The reflective pass also works on the opposite side of the street.
  const part=group.children.find(o=>(o.userData.name||o.name)===id+'.F0.ShavingMirror')
  if(!part)return
  let plate
  part.traverse(o=>{if(o.isMesh&&o.material.name==='Silvered')plate=o})
  if(!plate)return
  const g=plate.geometry.clone()
  g.computeBoundingBox()
  const x=g.boundingBox.max.x
  // Reflector uses its local +Z normal and object origin as the clipping plane.
  g.translate(-x,0,0).rotateY(-Math.PI/2)
  const mirror=new Reflector(g,{textureWidth:640,textureHeight:480,
    clipBias:.00012,color:0x838280,multisample:0})
  mirror.rotation.y=Math.PI/2
  mirror.position.x=x
  mirror.visible=false
  plate.parent.add(mirror)
  return {
    active(enabled){
      plate.visible=!enabled
      mirror.visible=enabled
    },
    dispose(){
      mirror.removeFromParent()
      plate.visible=true
      mirror.dispose()
      g.dispose()
    }
  }
}
