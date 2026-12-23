import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {modes} from './state.js'
import {outline} from './overlay.js'

const link=name=>'data/'+name

export const legends={
  clay:'Smooth shading · local GLB',facets:'Face normals · local GLB',mask:'White = silhouette',
  normal:'Camera normals · left is red, up is green',depth:'Calibrated depth · brighter is nearer',
  support:'Teal ≥ 2 cameras · blue 1 · amber 0 · pink supplied',
  errors:'Blue missing · orange outside · grey matched'
}
const vertexShader=`
attribute float _support;
attribute float _prior;
varying vec3 pos;
varying vec3 axis;
varying vec2 proof;
void main(){
  pos=(modelViewMatrix*vec4(position,1.)).xyz;
  axis=normalMatrix*normal;
  proof=vec2(_support,_prior);
  gl_Position=projectionMatrix*vec4(pos,1.);
}`
const fragmentShader=`
varying vec3 pos;
varying vec3 axis;
varying vec2 proof;
uniform float span;
uniform float distanceToOrigin;
uniform float light;
uniform int mode;
uniform bool added;
void main(){
  vec3 tri=normalize(cross(dFdx(pos),dFdy(pos)))*(gl_FrontFacing?1.:-1.);
  vec3 n=mode==1?tri:normalize(axis);
  vec3 dir=normalize(vec3(-sin(light),.68,cos(light)));
  float lambert=max(0.,dot(n,dir));
  float rim=pow(1.-clamp(n.z,0.,1.),3.);
  vec3 color=vec3(.76,.81,.82)*(.32+.68*lambert)+vec3(.09,.11,.14)*rim
    +vec3(.09)*pow(max(0.,dot(n,normalize(dir+vec3(0.,0.,1.)))),20.);
  if(mode==2)color=vec3(1.);
  if(mode==3)color=vec3(clamp((128.+224.*(pos.z+distanceToOrigin)/span)/255.,0.,1.));
  if(mode==4)color=.5+.5*tri*vec3(-1.,1.,1.);
  if(mode==5)color=(proof.y>.1?vec3(1.,.34,.66):proof.x<.5?vec3(1.,.64,.20):
    proof.x<1.5?vec3(.37,.63,1.):vec3(.21,.89,.73))*(.61+.39*lambert);
  if(added)color=vec3(1.,.61,.24)*(.46+.54*lambert)+vec3(.09,.045,.02);
  gl_FragColor=vec4(color,1.);
}`
// Use one WebGL context per visible panel. Only a previous/current pair
// should be resident while a reviewer moves through full-resolution GLBs.
export function scene(canvas,fail){
  const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true,preserveDrawingBuffer:true})
  const parallel=new T.OrthographicCamera(),finite=new T.PerspectiveCamera()
  const uniforms={mode:{value:0},light:{value:0},span:{value:1},distanceToOrigin:{value:1}}
  const shader=added=>new T.ShaderMaterial({vertexShader,fragmentShader,
    uniforms:{...uniforms,added:{value:added}},side:T.DoubleSide})
  const clay=shader(false),amber=shader(true)
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio))
  let asset,entry,overlay,geometry,loading,requested,activeCamera,projection
  function clear(){
    overlay?.dispose()
    geometry?.dispose()
    entry=asset=geometry=overlay=undefined
    renderer.clear()
  }
  async function load(next){
    if(loading&&requested===next.glb)return loading
    requested=next.glb
    if(entry?.glb===requested){
      loading=null
      return
    }
    const job=new GLTFLoader().loadAsync(link(next.glb))
    loading=job
    const model=await job
    const mesh=model.scene.children[0]
    if(loading!==job){
      mesh?.geometry?.dispose()
      return
    }
    loading=null
    if(!mesh.geometry?.attributes._support||!mesh.geometry.attributes._prior||
        !mesh.geometry.index||mesh.geometry.index.count!==3*next.stats.topology.triangles)
      throw Error('Missing or inconsistent geometry in the saved sculpt')
    clear()
    entry=next
    asset=model
    geometry=mesh.geometry
    overlay=outline(canvas,geometry,entry,fail)
    mesh.material.dispose()
    mesh.material=[clay,amber]
    uniforms.span.value=entry.span
  }
  function draw(s,frame,w,h,rect,style,from=null,errors=null){
    if(!entry||!w||!h)return
    if(renderer.domElement.clientWidth!==w||renderer.domElement.clientHeight!==h||
       canvas.width!==Math.floor(w*renderer.getPixelRatio())||canvas.height!==Math.floor(h*renderer.getPixelRatio()))
      renderer.setSize(w,h,false)
    const end=geometry.index.count
    const split=from==null?end:3*from
    if(!Number.isInteger(split)||split<0||split>end)throw Error('Invalid earlier triangle count')
    geometry.clearGroups()
    if(split)geometry.addGroup(0,split,0)
    if(split<end)geometry.addGroup(split,end-split,1)
    const camera=rect.lens?finite:parallel
    const distance=rect.lens?rect.lens[2]:entry.span*5
    const rotation=new T.Matrix4().makeBasis(...frame.camera.R.map(row=>new T.Vector3(...row)))
    camera.quaternion.setFromRotationMatrix(rotation)
    camera.rotateY(s.yaw*Math.PI/180)
    camera.rotateX(s.pitch*Math.PI/180)
    camera.position.set(...(rect.lens||[0,0,distance]))
    if(s.pivot&&(s.yaw||s.pitch)){
      // The hit stays at the same camera-space point in both panes.
      // Keep the original frustum, including the off-centre pinhole.
      const fixed=new T.Vector3(...s.pivot)
      const local=fixed.clone().applyMatrix4(rotation.transpose())
      camera.position.sub(local).applyQuaternion(camera.quaternion).add(fixed)
    }else camera.position.applyQuaternion(camera.quaternion)
    camera.near=.001
    camera.far=distance+Math.max(entry.span*2,distance)
    if(rect.lens){
      camera.projectionMatrix.makePerspective(...rect.frustum.map(v=>v*camera.near/distance),camera.near,camera.far)
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert()
    }else{
      ;[camera.left,camera.right,camera.top,camera.bottom]=rect.frustum
      camera.updateProjectionMatrix()
    }
    uniforms.distanceToOrigin.value=distance+frame.camera.offset[2]
    uniforms.light.value=s.light*Math.PI/180
    uniforms.mode.value=Object.keys(modes).indexOf(s.mode)
    activeCamera=camera
    projection={rect,w,h,frame}
    if(s.mode==='errors')return overlay(link(frame.images.mask),frame,style,errors)
    renderer.render(asset.scene,camera)
  }
  function hit(x,y){
    if(!entry||!activeCamera)return null
    const ray=new T.Raycaster()
    activeCamera.updateMatrixWorld()
    asset.scene.updateMatrixWorld()
    ray.setFromCamera(new T.Vector2(x*2-1,1-y*2),activeCamera)
    return ray.intersectObject(asset.scene.children[0],false)[0]
  }
  function release(){
    loading=requested=null
    clear()
  }
  const triangle=(x,y)=>hit(x,y)?.faceIndex??null
  const point=(x,y)=>hit(x,y)?.point.toArray().map(n=>Number(n.toFixed(7)))
  // Probe the same exported triangle the renderer uses, independently of
  // antialiasing and the depth or normal display colours. In particular,
  // keep the interpolated vertex normal separate from the triangle plane.
  function reading(u,v){
    if(!projection)return null
    const {rect,w,h,frame}=projection
    const sample=hit((rect.left+u*rect.width)/w,(rect.top+v*rect.height)/h)
    if(!sample)return null
    const {R,offset}=frame.camera
    const rotation=new T.Matrix3().set(...R.flat())
    const world=new T.Matrix3().getNormalMatrix(sample.object.matrixWorld)
    const direction=n=>n.applyMatrix3(world).applyMatrix3(rotation).normalize()
    const {a,b,c,normal}=sample.face
    const plane=direction(normal.clone())
    const smooth=direction(T.Triangle.getInterpolatedAttribute(geometry.attributes.normal,
      a,b,c,sample.barycoord,new T.Vector3()))
    const z=sample.point.clone().applyMatrix3(rotation).z+offset[2]
    return {triangle:sample.faceIndex,z,plane:plane.toArray(),smooth:smooth.toArray(),
      angle:plane.angleTo(smooth)*180/Math.PI}
  }
  return {draw,load,triangle,point,reading,release}
}
