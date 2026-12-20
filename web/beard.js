import * as T from 'three'
import {AssetMismatch,inspectPigment} from './assets.js'

// Most beard tips are thinner than a display pixel, even at portrait
// distance. Integrate a smooth pixel filter across the physical ribbon. The
// integral of its opacity is the projected width. Binary depth writes and
// stochastic discard would make single samples flash between frames.
function filament(layer='single'){
  const extended=layer!=='single', front=layer==='facing'
  const material=new T.MeshStandardMaterial({vertexColors:true,roughness:.88,side:T.DoubleSide,
    transparent:true,depthWrite:false,forceSinglePass:true})
  const viewport={value:new T.Vector4()}
  material.onBeforeRender=renderer=>renderer.getCurrentViewport(viewport.value)
  material.customProgramCacheKey=()=>'filament-'+layer
  material.onBeforeCompile=shader=>{
    shader.uniforms.viewRect=viewport
    // At the free ends a line can travel several screen pixels in a
    // short turn. Widen the analytic pixel filter gradually towards a
    // moving free end. Its integral, hence the strand width, is unchanged.
    const filter=extended?'(1.25+.36*smoothstep(.14,.80,shaft.w))':'1.'
    // At a jaw silhouette the tips on the far cheek can project in
    // front of the near cheek. Draw the far roots first. Share a strand
    // smoothly between passes as its moving triangle turns edge-on.
    const side=extended?'varying float facingSide;\n':''
    const facing=extended?`
        vec3 toEye=isOrthographic?vec3(0.,0.,1.):normalize(-(modelViewMatrix*vec4(position-spread.xyz,1.)).xyz);
        facingSide=smoothstep(-.19,.19,dot(normalize(normalMatrix*normal),toEye));`:''
    // Over compositing gives a = near + (1 - near) * far. Reusing the
    // filtered opacity on both passes would darken the turning region.
    const opacity=extended?`
        float frontAlpha=diffuseColor.a*facingSide;
        diffuseColor.a=${front?'frontAlpha':'(diffuseColor.a-frontAlpha)/max(.000001,1.-frontAlpha)'};`:''
    // A flat ribbon turns edge-on on a round chin even when the shaft
    // itself is broadside to the camera. Project the cylinder around the
    // same carried centreline. Retain the checked radius and fade back
    // to the original footprint on short stubble and end-on strands.
    const tube=extended?`
        vec3 local=(modelViewMatrix*vec4(position-spread.xyz,1.)).xyz;
        vec2 axis2=shaft.xy+local.xy*shaft.z/max(.0001,-local.z);
        vec2 tangent=axis2/max(.0001,length(axis2));
        float radial=length(mat3(modelViewMatrix)*spread.xyz);
        float px=radial*projectionMatrix[1][1]*viewRect.w*.5/centre.w;
        float reach=smoothstep(.02,.4,shaft.w)*smoothstep(.06,.3,length(axis2));
        // On a long free end the middle of the shaft still contributes
        // close to its root diameter. Concentrate the optical taper in
        // the final third. Leave the actual pins, tip and maximum diameter
        // untouched, including the crossing tests on the animated ribbon.
        float t=mod(float(gl_VertexID/2),4.)/3.;
        float falloff=(1.-.9*t*t*t)/max(.1,1.-.9*t);
        px*=mix(1.,falloff,reach);
        radius=mix(radius,vec2(-tangent.y,tangent.x)*px*spread.w,reach);
        if(reach>0.)gl_Position.xy=centre.xy+2.*radius*centre.w/viewRect.zw;`:''
    shader.vertexShader=side+'attribute vec4 spread; varying vec2 band; uniform vec4 viewRect;\n'+shader.vertexShader
      .replace('#include <project_vertex>',`#include <project_vertex>
        ${facing}
        vec4 centre=projectionMatrix*modelViewMatrix*vec4(position-spread.xyz,1.);
        vec2 radius=(gl_Position.xy/gl_Position.w-centre.xy/centre.w)*viewRect.zw*.5;
        ${tube}
        float width=length(radius);
        band=vec2(spread.w*(width+${filter}),width);
        gl_Position.xy+=2.*${filter}*radius/max(width,.0001)*gl_Position.w/viewRect.zw;`)
    shader.fragmentShader=side+'varying vec2 band;\n'+shader.fragmentShader
      .replace('#include <normal_fragment_begin>',T.ShaderChunk.normal_fragment_begin.replace('normal *= faceDirection;', ''))
      .replace('vec3 outgoingLight = totalDiffuse + totalSpecular',
        extended?`// Free shafts occlude one another. Keep the observed
          // pigment variation and subdue the unoccluded display glint.
          float shelter=smoothstep(.1,.74,shaft.w);
          vec3 outgoingLight = totalDiffuse*mix(1.,.72,shelter)+totalSpecular*mix(.18,.062,shelter)`:
          'vec3 outgoingLight = totalDiffuse + totalSpecular*.18')
      .replace('#include <opaque_fragment>',`
        diffuseColor.a*=smoothstep(-${filter},${filter},band.x+band.y)-smoothstep(-${filter},${filter},band.x-band.y);
        ${opacity}
        #include <opaque_fragment>`)
    if(extended){
      // Reconstruct the derivative in the carried local basis. Free ends
      // catch light like cylinders even when their roots face the floor.
      shader.vertexShader='attribute vec4 fibre; varying vec4 shaft;\n'+shader.vertexShader
        .replace('#include <beginnormal_vertex>',`#include <beginnormal_vertex>
          vec3 across=normalize(spread.xyz)*spread.w;
          vec3 axis=fibre.x*cross(across,normal)+fibre.y*across+fibre.z*normal;
          shaft=vec4(normalMatrix*axis,fibre.w);`)
      shader.fragmentShader='varying vec4 shaft;\n'+shader.fragmentShader
        .replace('#include <clipping_planes_fragment>',`#include <clipping_planes_fragment>
          if(facingSide${front?'<=0.':'>=1.'})discard;`)
        .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
          vec3 along=shaft.xyz*inversesqrt(max(1.e-8,dot(shaft.xyz,shaft.xyz)));
          vec3 eye=isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition);
          vec3 tube=eye-along*dot(along,eye);
          float facing=smoothstep(.04,.4,length(tube));
          normal=normalize(normal+2.25*shaft.w*facing*tube);`)
    }
  }
  return material
}

// The face has a single Head weight. Rebuild each shaft's local frame on
// its moving triangle, then let Head move all the local coordinates once.
export function beardLayer(face,head,info,bytes,displayMode) {
  const {beard,resources}=info, index=face.geometry.index.array
  const n=beard.count, extended=beard.format===3, stride=extended?16:12
  const matrix=face.skeleton.boneInverses[face.skeleton.bones.indexOf(head)]
  if(!matrix||!Number.isInteger(n)||n<1||![1,2,3].includes(beard.format)||bytes.byteLength!==n*stride*4||
     beard.mesh!==resources['lod0.glb']||beard.sha256!==resources[beard.file])
    throw new AssetMismatch('Beard belongs to a different face')
  const rest=matrix.clone().multiply(face.bindMatrix)
  const data=new Float32Array(bytes)
  const mm=info.ipd/info.pupilSpanMm
  const vertices=new Map(), anchors=[], indices=[]
  const coeff=beard.format>=2?new Float64Array(2*n):null
  const x=new T.Vector3(),y=x.clone(),z=x.clone(),root=x.clone(),along=x.clone(),across=x.clone(),point=x.clone()
  const geometry=new T.BufferGeometry()
  const position=new T.BufferAttribute(new Float32Array(24*n),3)
  const normal=new T.BufferAttribute(new Float32Array(24*n),3)
  const spread=new T.BufferAttribute(new Float32Array(32*n),4)
  const color=new T.BufferAttribute(new Float32Array(24*n),3)
  const fibre=extended?new T.BufferAttribute(new Int8Array(32*n),4,true):null
  const tint=new T.Color()
  if(data.some(x=>!Number.isFinite(x))||!(mm>0))throw new AssetMismatch('Invalid beard')
  for(let i=0;i<n;i++) {
    const k=stride*i, tri=data[k]
    if(!Number.isInteger(tri)||tri<0||tri*3+2>=index.length||
       data[k+1]<-1e-5||data[k+2]<-1e-5||data[k+1]+data[k+2]>1.00001||
       Math.abs(Math.hypot(data[k+3],data[k+4])-1)>.001||
       data[k+5]<=0||data[k+5]>5||Math.abs(data[k+6])>.3||
       data[k+7]<0||data[k+7]>.6||data[k+8]<=0||data[k+8]>.15||
       Math.min(data[k+9],data[k+10],data[k+11])<0||Math.max(data[k+9],data[k+10],data[k+11])>255)
      throw new AssetMismatch('Invalid beard root')
    if(extended){
      const length=Math.hypot(data[k+12],data[k+13],data[k+14])
      if(length>.25*info.pupilSpanMm+.0001||data[k+14]<0||Math.abs(data[k+15])>.19*length+.0001)
        throw new AssetMismatch('Invalid free beard end')
      for(let j=0;j<=3;j++){
        const t=j/3, base=data[k+5], d=.68+.64*t
        point.set(base+d*data[k+12],2*t*base*data[k+6]+d*data[k+13]+4*(1-2*t)*data[k+15],
          base*(1.4-t)*data[k+7]+d*data[k+14]).normalize()
        const exposed=Math.min(1,length/base)*(.44+.56*t)
        for(let l=0;l<=1;l++)fibre.setXYZW(8*i+2*j+l,point.x,point.y,point.z,exposed)
      }
    }
    for(let j=0;j<3;j++){
      const id=index[tri*3+j]
      if(!vertices.has(id))vertices.set(id,new T.Vector3()
        .fromBufferAttribute(face.geometry.attributes.position,id).applyMatrix4(rest))
      anchors.push(vertices.get(id))
    }
    if(coeff){
      const a=anchors[3*i]
      x.subVectors(anchors[3*i+1],a)
      y.subVectors(anchors[3*i+2],a)
      const area=z.crossVectors(x,y).length()
      if(!(area>0))throw new AssetMismatch('Degenerate facial hair anchor')
      coeff[i*2]=area/x.lengthSq()
      coeff[i*2+1]=x.dot(y)/x.lengthSq()
    }
    tint.fromArray(data,k+9).multiplyScalar(1/255).convertSRGBToLinear()
    for(let j=0;j<8;j++)color.setXYZ(8*i+j,tint.r,tint.g,tint.b)
    for(let j=8*i;j<8*i+6;j+=2)indices.push(j,j+1,j+2,j+2,j+1,j+3)
  }
  geometry.setIndex(indices)
  geometry.setAttribute('position',position)
  geometry.setAttribute('normal',normal)
  geometry.setAttribute('spread',spread)
  geometry.setAttribute('color',color)
  if(fibre)geometry.setAttribute('fibre',fibre)
  const material=filament(extended?'away':'single')
  const mesh=new T.Mesh(geometry,material)
  mesh.name='Beard'
  mesh.frustumCulled=false
  const facing=extended?filament('facing'):null
  mesh.receiveShadow=extended
  inspectPigment(material,displayMode)
  inspectPigment(facing,displayMode)
  if(facing){
    // Share every animated buffer and inherit visibility, exactly as for
    // the short single-pass stubble. Both passes precede the scalp hair.
    const near=new T.Mesh(geometry,facing)
    near.name='Beard facing'
    near.receiveShadow=true
    near.frustumCulled=false
    near.renderOrder=.1
    mesh.add(near)
  }
  head.add(mesh)
  const last=new Float64Array(face.morphTargetInfluences.length).fill(NaN)
  let dirty=true
  function update(){
    if(!mesh.visible)return
    const weights=face.morphTargetInfluences
    if(!dirty&&!weights.some((w,i)=>w!==last[i]))return
    dirty=false
    last.set(weights)
    for(const [id,p] of vertices)T.Mesh.prototype.getVertexPosition.call(face,id,p).applyMatrix4(rest)
    for(let i=0;i<n;i++){
      const a=anchors[3*i],b=anchors[3*i+1],c=anchors[3*i+2],k=stride*i
      x.subVectors(b,a)
      y.subVectors(c,a)
      root.copy(a).addScaledVector(x,data[k+1]).addScaledVector(y,data[k+2])
      z.crossVectors(x,y).normalize()
      // Transport by the polar rotation of both edges. A symmetric
      // stretch at a lip corner should have no spin of its own.
      if(coeff){
        y.addScaledVector(x,-coeff[i*2+1]).cross(z)
        x.multiplyScalar(coeff[i*2]).add(y)
      }
      x.normalize()
      y.crossVectors(z,x)
      along.copy(x).multiplyScalar(data[k+3]).addScaledVector(y,data[k+4])
      across.crossVectors(z,along)
      for(let j=0;j<=3;j++){
        const t=j/3, s=mm*data[k+5]*t
        point.copy(root).addScaledVector(along,s).addScaledVector(across,s*t*data[k+6])
          .addScaledVector(z,s*(1.4-.5*t)*data[k+7])
        if(extended){
          const d=mm*t*(.68+.32*t)
          point.addScaledVector(along,d*data[k+12])
            .addScaledVector(across,d*data[k+13]+mm*4*t*(1-t)*data[k+15])
            .addScaledVector(z,d*data[k+14])
        }
        for(let l=0;l<=1;l++){
          const v=8*i+2*j+l, r=(.5-l)*mm*data[k+8]*(1.-.9*t)
          position.setXYZ(v,point.x+r*across.x,point.y+r*across.y,point.z+r*across.z)
          spread.setXYZW(v,r*across.x,r*across.y,r*across.z,1-2*l)
          normal.setXYZ(v,z.x,z.y,z.z)
        }
      }
    }
    position.needsUpdate=normal.needsUpdate=spread.needsUpdate=true
  }
  update()
  return {mesh,update,dispose(){
    mesh.removeFromParent()
    geometry.dispose()
    material.dispose()
    facing?.dispose()
  }}
}
