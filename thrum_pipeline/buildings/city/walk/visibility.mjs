import * as T from 'three'
import {local} from './movement.mjs'

// A straight row has no openings in party walls. Cull interior primitives in
// neighbouring lots only when the camera cannot see them through the facade.
// Outside details, hinges and offset rear wings remain visible.
export function visibility(world,models,camera) {
  const box=new T.Box3()
  const items=[]
  const frustum=new T.Frustum()
  const pv=new T.Matrix4()
  for(const [index,root] of models.entries()){
    const row=world.data.rows[index]
    for(const node of root.children){
      if(node.userData.swing_degrees)continue
      const [id]= (node.userData.name||node.name).split('.')
      const h=world.homes.get(row.id+'/'+id)
      node.traverse(obj=>{
        if(!obj.isMesh||obj.isReflector||obj.material.name==='Silvered')return
        const geo=obj.geometry
        if(!geo.boundingBox)geo.computeBoundingBox()
        box.copy(geo.boundingBox).applyMatrix4(obj.matrixWorld)
        const outside=!h||box.isEmpty()
        const [u0,y0]=outside?[0,0]:local(h,{x:box.min.x,y:-box.max.z})
        const [u1,y1]=outside?[0,0]:local(h,{x:box.max.x,y:-box.min.z})
        const hiddenByParty=!outside&&Math.min(y0,y1)>.302&&Math.max(y0,y1)<h.depth-.23&&
          Math.min(u0,u1)>.02&&Math.max(u0,u1)<h.w-.02
        items.push({obj,h,bounds:box.clone(),hiddenByParty,u:Math.min(u0,u1),v:Math.min(y0,y1),right:Math.max(u0,u1)})
      })
    }
  }
  return function cull(p,unrestricted){
    camera.updateMatrixWorld()
    pv.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse)
    frustum.setFromProjectionMatrix(pv)
    const home=world.address(p)
    const inside=home&&local(home,p)[1]>.22&&local(home,p)[1]<home.depth-.22
    const stair=inside&&world.stairAt(p)
    const storey=world.grids[p.layer].floor
    for(const a of items){
      if(unrestricted){a.obj.visible=true;continue}
      const {obj,h,bounds}=a
      obj.visible=frustum.intersectsBox(bounds)
      if(!obj.visible||!a.hiddenByParty)continue
      if(inside&&home.sign===h.sign){
        if(h!==home){
          obj.visible=false
          continue
        }
        // Floor slabs mask whole levels except through the stairwell.
        if(!stair && local(home,p)[1]<3.05 && (bounds.min.y>h.levels[storey+1]+.01||
          bounds.max.y<h.levels[storey]-.24))obj.visible=false
      }else{
        const [u,v]=local(h,p)
        if(v<-.03){
          const q=-v/(a.v-v)
          if(u<0&&u+(a.right-u)*q<-.035)obj.visible=false
          if(u>h.w&&u+(a.u-u)*q>h.w+.035)obj.visible=false
        }
      }
    }
  }
}
