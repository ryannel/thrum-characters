// Individual strand centres exported from the same curves that feed Blender.
// The camera-facing strip represents the diameter of one hair.
import * as T from 'three'
import {AssetMismatch} from './assets.js'

const width=2048
function texture(buffer,unsigned=true){
  const h=Math.ceil(buffer.length/(4*width))
  const data=new buffer.constructor(h*width*4)
  data.set(buffer)
  const map=new T.DataTexture(data,width,h,unsigned?T.RGBAIntegerFormat:T.RGBAFormat,
    unsigned?T.UnsignedShortType:T.FloatType)
  map.needsUpdate=true
  return map
}

export function decodeRoots(face,bone,profile,bytes){
  const {guides,strands,format=1}=profile.anchors
  const g=face.geometry,index=g.index.array
  if((format!==1&&format!==2)||!Number.isInteger(guides)||!Number.isInteger(strands)||guides<1||strands<1)
    throw new AssetMismatch('Incorrect root count')
  const total=guides+strands
  const strideBytes=format===2?12:8
  if(bytes.byteLength!==strideBytes*total)throw new AssetMismatch('Incorrect root count')
  let pins,triIndex,bary
  if(format===1){
    pins=new Uint16Array(bytes)
  }else{
    const view=new DataView(bytes instanceof ArrayBuffer?bytes:bytes.buffer,
      bytes instanceof ArrayBuffer?0:bytes.byteOffset,bytes.byteLength)
    triIndex=new Uint32Array(total)
    bary=new Uint16Array(total*3)
    for(let i=0;i<total;i++){
      const o=i*12
      triIndex[i]=view.getUint32(o,true)
      bary[i*3]=view.getUint16(o+4,true)
      bary[i*3+1]=view.getUint16(o+6,true)
      bary[i*3+2]=view.getUint16(o+8,true)
    }
    pins={tri:triIndex,bary}
  }
  const rest=face.skeleton.boneInverses[face.skeleton.bones.indexOf(bone)].clone().multiply(face.bindMatrix)
  const vertices=new Float32Array(g.attributes.position.count*3)
  const q=new T.Vector3()
  for(let i=0;i<g.attributes.position.count;i++)
    q.fromBufferAttribute(g.attributes.position,i).applyMatrix4(rest).toArray(vertices,i*3)
  const base=new Float32Array(total*3)
  function apply(out,values,offset=0){
    const count=out.length/3
    for(let idx=0;idx<count;idx++){
      const r=offset+idx
      let k,x,y,z
      if(format===1){
        const j=r*4
        k=pins[j]*3
        x=pins[j+1];y=pins[j+2];z=pins[j+3]
      }else{
        k=triIndex[r]*3
        x=bary[r*3];y=bary[r*3+1];z=bary[r*3+2]
      }
      const sum=x+y+z
      if(k+2>=index.length||sum<65534||sum>65536)throw new AssetMismatch('Invalid strand attachment')
      const a=3*index[k],b=3*index[k+1],c=3*index[k+2]
      const i=idx*3
      for(let d=0;d<3;d++)out[i+d]=(values[a+d]*x+values[b+d]*y+values[c+d]*z)/sum
    }
  }
  apply(base,vertices)
  return {pins,base,apply,guides,strands,format}
}

export function rootPositions(anchors,kind,delta,target){
  const skip=kind==='guides'?0:anchors.guides
  const rest=anchors.base.subarray(skip*3,skip*3+target.array.length)
  anchors.apply(target.array,delta,skip)
  for(let i=0;i<rest.length;i++)target.array[i]+=rest[i]
  target.needsUpdate=true
}

// The writer sorts followers by guide. Contiguous phases identify a lock,
// even when two distant guides quantize to the same phase. Lighting can
// then borrow the *direction* of a lock without moving a single control.
// The mean of unit tangents shortens as the hairs diverge. At crossings,
// on lone whiskers and on old unsorted streams keep the individual axis.
export function lockFlow(controls,traits,{points,step},guides){
  const n=traits.length/4,index=new Float32Array(n)
  let count=0
  for(let i=0;i<n;i++){
    if(i===0||traits[i*4]!==traits[i*4-4])count++
    index[i]=(count-1)*points
  }
  if(count!==guides)return {index:index.fill(0),flow:new Float32Array(4*points)}
  const flow=new Float32Array(4*points*count)
  for(let i=0;i<n;i++){
    if(traits[4*i+3]>1.5)continue
    for(let j=0;j<points;j++){
      const lo=4*(i*points+Math.max(0,j-2)),hi=4*(i*points+Math.min(points-1,j+2))
      const x=(controls[hi]-controls[lo])*step[0]
      const y=(controls[hi+1]-controls[lo+1])*step[1]
      const z=(controls[hi+2]-controls[lo+2])*step[2]
      const d=Math.sqrt(x*x+y*y+z*z)
      if(!d)continue
      const k=(index[i]+j)*4
      flow[k]+=x/d
      flow[k+1]+=y/d
      flow[k+2]+=z/d
      flow[k+3]++
    }
  }
  for(let k=0;k<flow.length;k+=4){
    const members=flow[k+3]
    if(!members)continue
    for(let c=k;c<k+3;c++)flow[c]/=members
    flow[k+3]=1.-1./members
  }
  return {index,flow}
}

// Estimate the optical depth over a short path in the groom. A card
// shadow sees sheets. This also sees gaps, individual curls and the
// volume *between* the sheets. Work in metres and accumulate projected
// area, so doubling the number of segments cannot double the shadow.
// The signed mean direction fades at crossings. Keep the fine direction
// and the actual silhouette on the original moving strands.
export function fibreVolume(controls,traits,{points,step}){
  const pitch=Math.max(.0036,Math.max(...step)*65535/88)
  const [nx,ny,nz]=step.map(s=>Math.ceil(s*65535/pitch)+4)
  const n=nx*ny*nz
  const data=new Float32Array(4*n),work=new Float32Array(4*n)
  const [sx,sy,sz]=step.map(s=>s/pitch)
  for(let i=0;i<traits.length;i+=4){
    const diameter=2*traits[i+1]/pitch
    let k=i*points
    let x=controls[k]*sx,y=controls[k+1]*sy,z=controls[k+2]*sz
    for(let j=1;j<points;j++){
      k+=4
      const a=controls[k]*sx,b=controls[k+1]*sy,c=controls[k+2]*sz
      const dx=a-x,dy=b-y,dz=c-z
      const d=Math.sqrt(dx*dx+dy*dy+dz*dz)
      const steps=Math.max(1,Math.ceil(d))
      const t=(j-.5)/(points-1)
      const taper=Math.max(0,1-(1-t)/(traits[i+3]>1.5?.11:.28))
      const w=diameter*(1-.14*t-.81*taper*taper*(3-2*taper))/steps
      for(let q=0;q<steps;q++){
        const f=(q+.5)/steps
        const cell=4*((2+x+f*dx|0)+nx*((2+y+f*dy|0)+ny*(2+z+f*dz|0)))
        data[cell]+=dx*w
        data[cell+1]+=dy*w
        data[cell+2]+=dz*w
        data[cell+3]+=d*w
      }
      x=a;y=b;z=c
    }
  }
  // Two empty border cells keep the separable kernel away from the
  // opposite side of the volume. The GPU interpolates between samples.
  function blur(a,b,stride){
    for(let k=stride;k<a.length-stride;k++)
      b[k]=.25*(a[k-stride]+a[k+stride])+.5*a[k]
  }
  blur(data,work,4)
  blur(work,data,4*nx)
  blur(data,work,4*nx*ny)
  const field=new Uint8Array(4*n)
  for(let k=0;k<field.length;k+=4){
    const depth=work[k+3],scale=127/Math.max(.02,depth)
    for(let c=k;c<k+3;c++)field[c]=Math.round(128+scale*work[c])
    field[k+3]=Math.round(255*(1-Math.exp(-depth)))
  }
  return {field,size:[nx,ny,nz],pitch}
}

function decode(bytes,anchors,meta,tri){
  const {points,format,links}=meta,n=anchors.strands
  const header=n*(format===2?20:16)
  if((format!==1&&format!==2)||!Number.isInteger(points)||points<2||points>128||
     !Number.isInteger(links)||links<0||links>points*n||
     bytes.byteLength!==header+8*(points*n+links))throw new AssetMismatch('Invalid fibre data')
  const traits=new Float32Array(bytes,0,n*4)
  // v2 carries the same signed pigment sample as the Blender curves.
  // Legacy files use zero to request the original procedural distribution.
  const tone=format===2?new Float32Array(bytes,n*16,n).slice():new Float32Array(n)
  if(format===2&&tone.some(v=>!Number.isFinite(v)||!v||Math.abs(v)>1))
    throw new AssetMismatch('Invalid strand pigment')
  const controls=new Uint16Array(bytes,header,n*points*4)
  const thin=new Uint16Array(bytes,header+n*points*8,links*4)
  const packed=new Uint16Array(n*points*4)
  let j=0
  for(let i=0;i<controls.length;i+=4){
    if(controls[i+3]<32768)continue
    if(3*thin[j]+2>=tri.length||j>=thin.length)throw new AssetMismatch('Invalid fibre triangle')
    packed[i]=thin[j++]
    packed[i+1]=thin[j++]
    packed[i+2]=thin[j++]
    packed[i+3]=thin[j++]
  }
  if(j!==thin.length)throw new AssetMismatch('Unexpected fibre links')
  const {flow,index}=lockFlow(controls,traits,meta,anchors.guides)
  const {field,size,pitch}=fibreVolume(controls,traits,meta)
  const volume=new T.Data3DTexture(field,...size)
  volume.minFilter=volume.magFilter=T.LinearFilter
  volume.needsUpdate=true
  return {tone,traits:traits.slice(),controls:texture(controls),skin:texture(packed),
    flow:texture(flow,false),index,volume,pitch}
}

export function strands(face,cards,anchors,bytes,profile,length,inspectMode={value:0}){
  const meta=profile.strands
  const tri=face.geometry.index.array
  const {controls,skin,traits,tone,flow,index,volume,pitch}=decode(bytes,anchors,meta,tri)
  const pose=texture(new Float32Array(tri.length*4),false)
  const geom=new T.InstancedBufferGeometry()
  const point=meta.points
  const indices=[]
  for(let i=0;i<point-1;i++){
    const j=i*2
    indices.push(j,j+1,j+3,j,j+3,j+2)
  }
  geom.setIndex(indices)
  geom.setAttribute('position',new T.BufferAttribute(new Float32Array(point*6),3))
  geom.setAttribute('anchor',new T.InstancedBufferAttribute(anchors.base.slice(anchors.guides*3),3))
  geom.setAttribute('tone',new T.InstancedBufferAttribute(tone,1))
  geom.setAttribute('lockOffset',new T.InstancedBufferAttribute(index,1))
  geom.setAttribute('traits',new T.InstancedBufferAttribute(traits,4))
  geom.instanceCount=anchors.strands
  const vec=a=>new T.Vector3().fromArray(a)
  const uniforms={...T.UniformsUtils.clone(T.UniformsLib.lights),
    fibreData:{value:controls},skinData:{value:skin},poseData:{value:pose},lockData:{value:flow},
    lower:{value:vec(meta.origin)},stepSize:{value:vec(meta.step)},wind:{value:vec(meta.wind)},
    hairVolume:{value:volume},pitch:{value:pitch},
    drive:{value:new T.Vector3()},pixels:{value:1},cut:length,traced:{value:false},
    fibreRoughness:{value:profile.roughness??.32},inspectMode,
    hairColor:{value:new T.Color(profile.color)},silver:{value:profile.silver||0}}
  const mat=new T.ShaderMaterial({lights:true,transparent:true,side:T.DoubleSide,
    uniforms,defines:{NODES:point},vertexShader,fragmentShader})
  mat.forceSinglePass=true
  const mesh=new T.Mesh(geom,mat)
  mesh.name='Render Strands'
  // The animated, alpha-tested cards already cast the shadow of each
  // bundle. Sample that field at the moving fibre, never at the rest pin.
  mesh.receiveShadow=true
  let count=0
  for(let i=3;i<traits.length;i+=4)if(traits[i]>1.5)count++
  mesh.userData.traceCount=count
  mesh.frustumCulled=false
  mesh.renderOrder=2
  const viewport=new T.Vector2()
  mesh.onBeforeRender=renderer=>{
    uniforms.pixels.value=.5*renderer.getDrawingBufferSize(viewport).y
    uniforms.drive.value.fromArray(cards.morphTargetInfluences)
  }
  mesh.userData.deform=delta=>{
    const dst=pose.image.data
    for(let i=0;i<tri.length;i++){
      const j=tri[i]*3
      dst[4*i]=delta[j]
      dst[4*i+1]=delta[j+1]
      dst[4*i+2]=delta[j+2]
    }
    pose.needsUpdate=true
  }
  mat.addEventListener('dispose',()=>{controls.dispose();skin.dispose();pose.dispose();flow.dispose();volume.dispose()})
  cards.add(mesh)
  return mesh
}

const vertexShader=`
  #include <shadowmap_pars_vertex>
  uniform highp usampler2D fibreData;
  uniform highp usampler2D skinData;
  uniform highp sampler2D poseData;
  uniform highp sampler2D lockData;
  uniform highp sampler3D hairVolume;
  uniform float pitch,cut;
  #if NUM_DIR_LIGHTS > 0
    struct DirectionalLight {vec3 direction;vec3 color;};
    uniform DirectionalLight directionalLights[NUM_DIR_LIGHTS];
  #endif
  varying vec3 bundle;
  attribute float lockOffset;
  uniform vec3 lower,stepSize,wind,drive;
  uniform float pixels;
  uniform bool traced;
  attribute vec4 traits;
  attribute float tone;
  attribute vec3 anchor;
  varying vec3 fibreAxis;
  varying vec3 radial;
  varying vec3 viewDir;
  varying vec4 attributes;
  varying vec2 stroke;
  varying float loose;
  ivec2 at(int k){return ivec2(k & 2047, k >> 11);}
  vec3 skinAt(int i){
    uvec4 pin=texelFetch(skinData,at(i),0);
    int base=int(pin.x)*3;
    vec3 w=vec3(pin.yzw);
    float sum=w.x+w.y+w.z;
    w/=sum>=65534.?sum:65535.;
    return texelFetch(poseData,at(base),0).xyz*w.x+
           texelFetch(poseData,at(base+1),0).xyz*w.y+
           texelFetch(poseData,at(base+2),0).xyz*w.z;
  }
  vec3 center(int idx,int j,out float ao){
    uvec4 record=texelFetch(fibreData,at(idx+j),0);
    vec3 p=j==0?anchor:lower+vec3(record.xyz)*stepSize;
    if(record.w>=32768u)p+=skinAt(idx+j);
    ao=float((record.w>>10u)&31u)/31.;
    float phase=traits.x*.21-float(j)*(.92/float(NODES-1));
    float load=dot(drive,vec3(1.,cos(phase),sin(phase)));
    return p+wind*(load*float(record.w&1023u)/768.);
  }
  float noise1(uint q){
    q=(q^(q>>16u))*0x7feb352du;
    q=(q^(q>>15u))*0x846ca68bu;
    return float((q^(q>>16u))>>8u)*(1./16777216.);
  }
  void main(){
    int j=gl_VertexID/2;
    int idx=gl_InstanceID*NODES;
    float t=float(j)/float(NODES-1),ao,unused;
    vec3 p=center(idx,j,ao);
    vec3 nextPoint=center(idx,min(j+1,NODES-1),unused);
    vec3 backPoint=center(idx,max(j-1,0),unused);
    vec3 d=nextPoint-backPoint;
    vec4 mv=modelViewMatrix*vec4(p,1.);
    fibreAxis=normalize(normalMatrix*d);
    viewDir=normalize(-mv.xyz);
    float rand=tone==0.?noise1(uint(gl_InstanceID)):abs(tone);
    float taper=traits.w>1.5?.89:.72;
    float radius=mix(traits.z,traits.y,smoothstep(.0,.08,t))*(1.-.14*t-.81*smoothstep(taper,1.,t));
    float nativeRadius=pixels*projectionMatrix[1][1]*radius/max(-mv.z,.0001);
    // Cover a subpixel strand continuously and conserve area with opacity.
    float halfWidth=max(nativeRadius+.5,1.14);
    loose=step(1.5,traits.w);
    if(traced&&loose>.5)halfWidth=max(halfWidth,1.5);
    float side=float(gl_VertexID&1)*2.-1.;
    vec2 axis=fibreAxis.xy-viewDir.xy*fibreAxis.z/max(viewDir.z,.0001);
    vec2 normal=vec2(-axis.y,axis.x)/max(.00001,length(axis));
    gl_Position=projectionMatrix*mv;
    gl_Position.xy+=normal*side*halfWidth*gl_Position.w/pixels*
      vec2(projectionMatrix[0][0]/projectionMatrix[1][1],1.);
    vec3 outward=normalize(p-(lower+stepSize*32767.5));
    #if defined(USE_SHADOWMAP) && NUM_DIR_LIGHT_SHADOWS > 0
      vec4 world=modelMatrix*vec4(p,1.);
      world.xyz+=normalize(mat3(modelMatrix)*outward)*directionalLightShadows[0].shadowNormalBias;
      vDirectionalShadowCoord[0]=directionalShadowMatrix[0]*world;
    #endif
    vec3 bend=(p-backPoint)/max(1e-6,length(p-backPoint))-(nextPoint-p)/max(1e-6,length(nextPoint-p));
    bend*=smoothstep(.0,.11,t)*(1.-smoothstep(.92,1.,t));
    vec4 group=texelFetch(lockData,at(int(lockOffset)+j),0);
    mat3 orientation=normalMatrix/max(1e-8,length(normalMatrix[0]));
    vec3 guide=orientation*group.xyz;
    float aligned=group.w*(1.-loose)*smoothstep(.42,.93,dot(guide,fibreAxis));
    fibreAxis=normalize(mix(fibreAxis,guide,.79*aligned));
    // Transport the light sample with its anchor. Sampling the rest
    // field in world space would slide highlights over the moving locks.
    vec3 size=vec3(textureSize(hairVolume,0));
    vec3 uvw=(2.+vec3(texelFetch(fibreData,at(idx+j),0).xyz)*stepSize/pitch)/size;
    vec4 tuft=texture(hairVolume,uvw);
    vec3 flow=orientation*((tuft.xyz*255.-128.)/127.);
    float agreement=smoothstep(.55,.93,dot(flow,fibreAxis))*smoothstep(.02,.23,tuft.a)*(1.-loose);
    fibreAxis=normalize(mix(fibreAxis,flow,.64*agreement));
    float lit=1.;
    #if NUM_DIR_LIGHTS > 0
      vec3 stepToLight=normalize(transpose(orientation)*directionalLights[0].direction)/size;
      float first=texture(hairVolume,uvw+.94*stepToLight).a;
      float second=texture(hairVolume,uvw+2.42*stepToLight).a;
      float third=texture(hairVolume,uvw+4.57*stepToLight).a;
      lit=(1.-first)*(1.-second)*(1.-third);
    #endif
    // At a shortened preview length the rest volume overestimates the
    // amount of hair between a root and the light. The live card shadow
    // still follows the exact position of the moving, cut surface.
    bundle=vec3(tuft.a*cut,agreement,mix(1.,lit,cut));
    radial=normalize(normalMatrix*(outward+bend*((.44-.28*aligned)/max(.166,length(bend)))));
    // Followers share a guide and a correlated base pigment.
    float family=.5+.5*sin(traits.x);
    // Keep family differences. A smaller contrast within a lock avoids
    // alternating dark and bright wires in the same specular reflection.
    float toneSample=mix(mix(rand,.53,.64*aligned),family,.24+.17*aligned);
    attributes=vec4(ao,toneSample,t,clamp(nativeRadius/halfWidth,.01,1.));
    stroke=vec2(side,tone==0.?noise1(uint(gl_InstanceID)+200071u):(tone<0.?1.:-1.));
  }
`


const fragmentShader=`
  #include <common>
  #include <packing>
  #include <lights_pars_begin>
  #include <shadowmap_pars_fragment>
  uniform vec3 hairColor;
  uniform int inspectMode;
  uniform float silver,cut,fibreRoughness;
  varying vec3 bundle;
  uniform bool traced;
  varying float loose;
  varying vec3 fibreAxis;
  varying vec3 radial;
  varying vec3 viewDir;
  varying vec4 attributes;
  varying vec2 stroke;
  void main(){
    if(attributes.z>cut)discard;
    // At a dense crossing the depth buffer keeps the frontmost fibre.
    // Include the local opacity of the fibres just underneath it. Preserve
    // analytic subpixel coverage for isolated strands and wispy ends.
    float coverage=smoothstep(.0,.09,1.-attributes.x);
    coverage=max(coverage,smoothstep(.045,.41,bundle.x)*(1.-loose));
    float taper=loose*smoothstep(.56,.96,attributes.z);
    coverage*=1.-.88*taper;
    float alpha=min(1.,attributes.w*mix(2.94-1.82*taper,12.,coverage))*(1.-smoothstep(.19,1.03,abs(stroke.x)));
    if(traced&&loose>.5)alpha=1.-smoothstep(.34,1.,abs(stroke.x));
    if(alpha<.265*coverage)discard;
    alpha=max(alpha,.67*coverage);
    alpha*=1.-smoothstep(cut-.026,cut,attributes.z);
    if(alpha<.025)discard;
    vec3 axis=normalize(fibreAxis);
    vec3 eye=normalize(viewDir);
    vec3 outward=normalize(radial);
    float hue=attributes.y;
    float ao=attributes.x;
    float root=mix(.78,1.,smoothstep(.0,.19,attributes.z))*(1.+.09*smoothstep(.43,1.,attributes.z));
    vec3 pigment=mix(hairColor,vec3(.54,.51,.47),step(1.-silver,stroke.y));
    vec3 color=pigment*(.234+2.22*hue*hue)*root*mix(.72,.94,smoothstep(.03,.095,hairColor.r));
    // Width follows the authored roughness. Compensate the peak as
    // the lobe broadens, and scatter more transmitted light at free ends.
    float spread=clamp(fibreRoughness,.18,.60)/.32;
    float density=1.-smoothstep(.50,1.,ao);
    // A broad white reflection can wash out dark, nearly neutral locks.
    // Preserve more of the warm scattered light in saturated dark fibres.
    // Use the unlit pigment so turning the head cannot change hair type.
    float highest=max(.001,max(hairColor.r,max(hairColor.g,hairColor.b)));
    float lowChroma=smoothstep(.35,.8,min(hairColor.r,min(hairColor.g,hairColor.b))/highest);
    float dark=lowChroma*(1.-smoothstep(.021,.068,highest));
    float soft=(1.-smoothstep(.009,.034,highest))*(1.-lowChroma);
    float warm=smoothstep(.04,.12,highest)*(1.-lowChroma);
    // Both cards and fibres see the same broad room light. Even a very
    // absorbing pigment has a dielectric surface return. Give that lobe
    // the colour of the surroundings, not the underlying pigment.
    vec3 indirect=ambientLightColor;
    #if NUM_HEMI_LIGHTS > 0
      for(int i=0;i<NUM_HEMI_LIGHTS;i++){
        indirect+=getHemisphereLightIrradiance(hemisphereLights[i],outward);
      }
    #endif
    vec3 fresnel=vec3(.045,.044,.042);
    // Average over the narrow longitudinal band. The coloured secondary
    // return goes through the fibre, losing more of the absorbed wavelengths.
    vec3 reflected=fresnel*.32*mix(vec3(1.),.19+.81*sqrt(pigment/highest),warm);
    vec3 result=indirect*RECIPROCAL_PI*(color*.49+reflected*(1.-.53*bundle.x));
    float keyVisible=1.;
    #if defined(USE_SHADOWMAP) && NUM_DIR_LIGHT_SHADOWS > 0
      DirectionalLightShadow key=directionalLightShadows[0];
      if(receiveShadow)keyVisible=getShadow(directionalShadowMap[0],key.shadowMapSize,
          key.shadowIntensity,key.shadowBias,key.shadowRadius,vDirectionalShadowCoord[0]);
    #endif
    #if NUM_DIR_LIGHTS > 0
    for(int i=0;i<NUM_DIR_LIGHTS;i++){
      vec3 l=directionalLights[i].direction;
      vec3 h=normalize(eye+l);
      float transmission=sqrt(max(.0,1.-dot(l,axis)*dot(l,axis)));
      float dotNL=.137+.735*max(.0,dot(l,outward));
      float a=dot(axis,h)+.052*(hue-.5);
      float primary=exp(-pow(abs(a+.066)/spread,2.)*97.);
      float secondary=exp(-pow(abs(a-.109)/spread,2.)*42.);
      // Separate the neutral surface glint from light that has travelled
      // through pigment twice. Preserve highlights on the illuminated
      // side without a veil of grey on the shadowed side of a lock.
      vec3 spec=(fresnel*primary+sqrt(pigment)*vec3(.118,.111,.084)*secondary)*(.62+.59*hue)*(1.-.43*dark+.17*soft);
      float rim=max(0.,-dot(l,eye))*(1.-density);
      vec3 scatter=color*pow(transmission,4.35)*(.44*dotNL+.126*rim+.097*warm*smoothstep(.081,.48,attributes.z)*pow(1.-clamp(dot(l,outward),0.,1.),2.));
      // Fine fibres both absorb and return light. Attenuate the direct
      // reflection more than the multiply scattered light. A moving card
      // and the optical volume can represent the same blocker.
      float light=i==0?min(keyVisible,.25+.75*bundle.z):1.-.47*bundle.x;
      vec3 incident=directionalLights[i].color;
      // Give the secondary lobe the pigment of the lock. A white
      // boost across both lobes makes bright hair look metallic.
      float absorb=1.-smoothstep(.008,.07,highest);
      spec*=(1.+.37*bundle.y)*(1.-.39*absorb);
      spec*=mix(vec3(1.),.49+.51*sqrt(pigment/highest),warm*bundle.y);
      result+=incident*(scatter*mix(.34,1.,light)+light*dotNL*spec*ao*inversesqrt(spread)*mix(1.,.51+.49*root,warm));
    }
    #endif
    gl_FragColor=vec4(result*1.21*(1.-.096*dark+.185*soft+.073*warm)*pow(ao,1.57-.14*warm)*1.053*(1.-.13*bundle.x),alpha);
    if(traced&&loose>.5)gl_FragColor.rgb=vec3(.055,.90,.72);
    #include <tonemapping_fragment>
    if(inspectMode==1)gl_FragColor.rgb=pigment*(.234+2.22*hue*hue);
    #include <colorspace_fragment>
  }
`
