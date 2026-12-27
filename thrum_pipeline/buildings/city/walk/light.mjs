import * as T from 'three'
import {location,limit} from './movement.mjs'

// A static light volume keeps every room visible from the street, without
// uploading hundreds of individual point lights. It approximates falloff and
// direction, not occlusion. Posts and walls still cast directional shadows.
export function lightVolume(data){
  const [x0,y0,x1,y1]=data.bounds
  const res=3
  const nx=Math.ceil((x1-x0)*res),ny=Math.ceil((y1-y0)*res)
  const nz=Math.ceil((Math.max(...data.lots.flatMap(h=>h.levels))+4)*res)
  const raw=new Float32Array(nx*ny*nz*4)
  function deposit(x,y,z,watts,falloff,h,layer){
    const r=falloff*res
    const a=res*(x-x0),b=res*(y-y0),c=res*z
    const zone=h?.levels?.[layer]??0
    const ceiling=h?.levels?.[layer+1]??(zone+4.4)
    for(let i=Math.max(0,Math.floor(a-r));i<Math.min(nx,a+r);i++){
      const dx=(a-i-.5)/res
      const u=h?(x0+(i+.5)/res-h.x)*h.sign:0
      if(h&&(u<.1||u>h.w-.1))continue
      for(let j=Math.max(0,Math.floor(b-r));j<Math.min(ny,b+r);j++){
        const dy=(b-j-.5)/res
        const v=h?(y0+(j+.5)/res-h.y)*h.sign:0
        if(h&&(v<.05||v>h.depth+(u<h.elbow?h.wing:0)))continue
        for(let k=Math.max(0,Math.floor(c-r));k<Math.min(nz,c+r);k++){
          if(h&&((k+.5)/res<zone-.04||(k+.5)/res>ceiling))continue
          const dz=(c-k-.5)/res
          const dd=dx*dx+dy*dy+dz*dz
          const t=Math.max(0,1-dd/(falloff*falloff))
          const f=watts*t*t/(dd+.59)
          const light=f/Math.sqrt(dd+.01)
          const idx=4*((k*ny+j)*nx+i)
          raw[idx]+=light*dx
          raw[idx+1]+=light*dz
          raw[idx+2]-=light*dy
          raw[idx+3]+=f
        }
      }
    }
  }
  for(const h of data.lots){
    for(const l of h.lamps){
      const [u,v,z]=l.position
      const p=location(h,u,v)
      deposit(p.x,p.y,z,l.energy*.053,5.55,h,Number(l.layer.slice(1)))
    }
  }
  for(const row of data.rows){
    for(let i=0;i<Math.max(1,Math.round(data.length/14));i++){
      const x=(i+.5)*data.length/Math.max(1,Math.round(data.length/14))
      deposit(x,row.y-2.61*row.sign,4.14,9.5,6.65)
    }
  }
  const bytes=new Uint8Array(raw.length)
  for(let i=0;i<bytes.length;i+=4){
    const energy=raw[i+3]
    for(let j=0;j<3;j++)bytes[i+j]=Math.round(127.5+127.5*raw[i+j]/Math.max(.0001,energy))
    bytes[i+3]=Math.round(255*Math.sqrt(limit(energy*.25,0,1)))
  }
  const volume=new T.Data3DTexture(bytes,nx,ny,nz)
  volume.minFilter=volume.magFilter=T.LinearFilter
  volume.needsUpdate=true
  const color={value:new T.Color()}
  const uniforms={roomLux:{value:volume},roomLow:{value:new T.Vector3(x0,y0,0)},
    roomSpan:{value:new T.Vector3(nx/res,ny/res,nz/res)},roomTint:color}
  const lit=new Set()
  const luminous=[]
  function apply(mat){
    if(lit.has(mat)||!mat.isMeshStandardMaterial)return
    lit.add(mat)
    if(mat.name==='Glazing'){
      mat.depthWrite=false
      mat.side=T.DoubleSide
      mat.forceSinglePass=true
      mat.opacity=Math.min(mat.opacity,.158)
      return
    }
    if(['Light','Paper'].includes(mat.name))luminous.push(mat)
    mat.onBeforeCompile=shader=>{
      Object.assign(shader.uniforms,uniforms)
      shader.fragmentShader=shader.fragmentShader.replace('#include <common>',[
        '#include <common>','uniform highp sampler3D roomLux;',
        'uniform vec3 roomLow,roomSpan,roomTint;'
      ].join('\n')).replace('#include <lights_fragment_end>',[
        '#include <lights_fragment_end>',
        'vec3 pos = cameraPosition - vViewPosition * mat3(viewMatrix);',
        'vec3 rn = normal * mat3(viewMatrix);',
        'vec3 uvw = (vec3(pos.x,-pos.z,pos.y)-roomLow)/roomSpan;',
        'vec4 irr = texture(roomLux,uvw);',
        'float diffuse = max(0.,dot(rn,irr.rgb*2.-1.));',
        'reflectedLight.indirectDiffuse += diffuseColor.rgb * roomTint * irr.a * irr.a * (1.25 + 2.98*diffuse);'
      ].join('\n'))
    }
  }
  function change(day){
    color.value.setRGB(...(day?[.69,.502,.338]:[1.07,.712,.412]))
    for(const mat of luminous){
      mat.emissive.set(0xffcd86)
      mat.emissiveIntensity=mat.name==='Paper'?(day?.06:.241):(day?.81:1.75)
    }
  }
  return {apply,change}
}
