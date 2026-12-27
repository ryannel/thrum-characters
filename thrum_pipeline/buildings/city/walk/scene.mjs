import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { shavingMirror } from '../interior-view.mjs'
import {lightVolume} from './light.mjs'
import {visibility} from './visibility.mjs'
import {smooth} from './movement.mjs'

const vec=(x,y,z)=>new T.Vector3(x,z,-y)
export const el=id=>document.getElementById(id)
export async function inflate(id,kind='gzip'){
  const block=el(id)
  const str=block.textContent.trim()
  const pieces=[]
  for(let i=0;i<str.length;i+=65536){
    const val=atob(str.slice(i,i+65536)),bytes=new Uint8Array(val.length)
    for(let j=0;j<val.length;j++)bytes[j]=val.charCodeAt(j)
    pieces.push(bytes)
  }
  block.remove()
  const stream=new Blob(pieces).stream().pipeThrough(new DecompressionStream(kind))
  return new Uint8Array(await new Response(stream).arrayBuffer())
}

// The return lane and distant context are viewer scenery. The playable parcels,
// market and carriageway are the original, unmodified GLBs.
function surround(scene,data){
  const [x0,y0,x1,y1]=data.bounds
  const boxes=[],trees=[]
  function part(x,y,z,w,d,h,color){boxes.push({x,y,z,w,d,h,color})}
  function tree(x,y,height,seed){
    part(x,y,height*.3,.26,.26,height*.65,0x55403a)
    for(let j=0;j<6;j++){
      const a=j*6.283/5+seed
      const k=j===5?0:1.04
      trees.push({x:x+k*Math.cos(a),y:y+k*Math.sin(a),z:height*(j===5?.96:.73)+.35*Math.cos(a),
        w:1.52+.16*Math.sin(a),d:1.34+.1*Math.sin(a),h:1.72+.35*Math.cos(a),
        color:[0x586140,0x56643e,0x455b43,0x617249][(j+seed)%4]})
    }
  }
  let seed=184
  const random=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
  const length=data.length
  part(length/2,-7,-.34,410,410,.34,0x6a6560)
  for(const row of data.rows){
    const sign=row.sign
    const end=sign===1?y1:y0
    const d=Math.abs(end-row.y)
    // Pavers form a single strip behind and beside the two L-shaped rows.
    const n=Math.ceil((length+8.4)/.94)
    const m=Math.ceil(d/1.26)
    for(let i=0;i<n;i++)for(let j=0;j<m;j++){
      const u=x0+(i+.5)*(length+8.4)/n,v=(j+.5)*d/m
      if(u>1&&u<length-1&&v<9)continue
      part(u,row.y+v*sign,-.093,(length+8.4)/n-.017,d/m-.018,.18,
        [0xa59c89,0xa69b8a,0x9f9586,0xa69e90][Math.floor(random()*4)])
    }
    part(length/2,end+sign*.17,.722,length+9,.34,1.44,0x915e47)
    part(length/2,end+sign*.17,1.49,length+9,.392,.11,0xd4bea0)
    for(let i=x0;i<=x1;i+=3.07){
      part(i,end+sign*.135,.792,.46,.54,1.58,0x83573f)
      part(i,end+sign*.135,1.61,.53,.62,.107,0xe3d1ac)
      if(random()>.41)tree(i,end+sign*(1.9+random()*3),4.5+random()*5,Math.round(random()*8))
    }
    for(const x of [x0-.14,x1+.14]){
      part(x,row.y+sign*(d*.5+.6),.33,.26,d-1.2,.69,0x857663)
      part(x,row.y+sign*(d*.5+.6),.732,.3,d-1.2,.111,0xccba97)
      for(let j=3;j<d;j+=6.4)tree(x+Math.sign(x)*2.46,row.y+sign*j,5.6+random()*2.75,j*10|0)
    }
    for(let i=0;i<9;i++){
      const u=-14+(length+28)*i/9
      const size=(length+28)/9,h=6.4+random()*7
      part(u,end+sign*16,h*.5,size-.02,7,h,0x95836d)
      part(u,end+sign*16,h+.145,size+.13,7.23,.29,0x594d48)
    }
  }
  for(const x of [x0-18,x1+18]){
    for(let j=-38;j<=27;j+=6.36){
      const h=7.6+random()*7.8
      part(x,j,h*.5,10,6.32,h,[0xc5ac88,0x946756,0xbcae9c][Math.floor(random()*3)])
      part(x,j,h+.1,10.22,6.49,.22,0x393e3d)
      for(let z=1.65;z<h-1;z+=3.28)for(const y of [j-1.5,j+1.5])
        part(x-5*Math.sign(x),y,z,.18,1.36,1.85,0x485153)
      if(random()>.3)tree(x-Math.sign(x)*7.91,j,6+random()*4,Math.round(9*random()))
    }
  }
  for(const [g,list] of [[new T.BoxGeometry(),boxes],[new T.IcosahedronGeometry(1,1),trees]]){
    const mesh=new T.InstancedMesh(g,new T.MeshStandardMaterial({roughness:.96}),list.length)
    const o=new T.Object3D()
    list.forEach(({x,y,z,w,d,h,color},i)=>{
      o.position.copy(vec(x,y,z))
      o.scale.set(w,h,d)
      if(list===trees)o.rotation.y=random()*6
      o.updateMatrix()
      mesh.setMatrixAt(i,o.matrix)
      mesh.setColorAt(i,new T.Color(color))
    })
    mesh.castShadow=mesh.receiveShadow=true
    scene.add(mesh)
  }
}

export async function environment(world,controls,progress){
  const data=world.data
  const canvas=el('view')
  const renderer=new T.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance'})
  renderer.setPixelRatio(Math.min(1.45,devicePixelRatio))
  renderer.toneMapping=T.ACESFilmicToneMapping
  renderer.shadowMap.enabled=true
  renderer.shadowMap.autoUpdate=false
  renderer.shadowMap.type=T.PCFShadowMap
  const camera=new T.PerspectiveCamera(64,1,.034,192)
  camera.rotation.order='YXZ'
  const scene=new T.Scene()
  const pmrem=new T.PMREMGenerator(renderer)
  const env=new RoomEnvironment()
  scene.environment=pmrem.fromScene(env,.04).texture
  env.dispose()
  pmrem.dispose()
  const sun=new T.DirectionalLight(0xffe6c6,3.54)
  sun.target.position.copy(vec(data.length*.5,-10,2.4))
  const ambient=new T.HemisphereLight(0xfffaff,0xfde5cd,1)
  sun.castShadow=true
  sun.shadow.mapSize.set(2048,2048)
  const span=Math.max(data.length*.64,42)
  Object.assign(sun.shadow.camera,{left:-span,right:span,top:span,bottom:-span,near:.1,far:180})
  sun.shadow.camera.updateProjectionMatrix()
  sun.shadow.bias=-.00009
  sun.shadow.normalBias=.018
  scene.add(sun,sun.target,ambient)
  surround(scene,data)
  const lighting=lightVolume(data)
  const hinges=new Map(),mirrors=[]
  const roots=[]
  for(const [i,row] of data.rows.entries()){
    progress('Opening '+(i?'the opposite':'the first')+' row…')
    const bytes=await inflate('row'+i)
    const model=(await new GLTFLoader().parseAsync(bytes.buffer,'')).scene
    model.position.copy(vec(row.x,row.y,0))
    model.rotation.y=row.sign===1?0:Math.PI
    model.updateMatrixWorld(true)
    for(const node of model.children){
      const name=node.userData.name||node.name
      if(node.userData.swing_degrees)hinges.set(row.id+'/'+name,node)
      node.traverse(obj=>{
        if(!obj.isMesh)return
        obj.castShadow=obj.material.name!=='Glazing'&&!node.userData.swing_degrees
        obj.receiveShadow=true
        lighting.apply(obj.material)
      })
    }
    for(const h of data.lots.filter(h=>h.sign===row.sign&&h.trade==='Barbershop'&&h.full)){
      const mirror=shavingMirror(model,h.id)
      if(mirror)mirrors.push({mirror,h})
    }
    scene.add(model)
    roots.push(model)
  }
  for(const d of controls.doors){
    const node=hinges.get(d.house.key[0]+'/'+d.name)
    if(!node||Math.abs(node.userData.swing_degrees*Math.PI/180-d.angle)>.0001)
      throw Error('Door export mismatch at '+d.name)
    const origin=node.getWorldPosition(new T.Vector3())
    if(origin.distanceTo(vec(...d.origin))>.0005)throw Error('Hinge moved at '+d.name)
    d.node=node
  }
  const cull=visibility(world,roots,camera)
  function resize(){
    const aspect=innerWidth/innerHeight
    camera.aspect=aspect
    camera.fov=aspect<1?79:aspect>2.2?57:65
    camera.updateProjectionMatrix()
    renderer.setSize(innerWidth,innerHeight,false)
  }
  let daylight=false
  function time(day){
    daylight=day
    scene.background=new T.Color(day?0xd4e3ed:0x788698)
    scene.fog=new T.Fog(day?0xc0cfd2:0x727c8a,day?27:17,day?105:82)
    scene.environmentIntensity=day?.135:.07
    sun.position.copy(sun.target.position).add(vec(day?32:-24,day?-52:-24,day?52:17))
    sun.color.set(day?0xffead1:0xffd0ac)
    sun.intensity=day?3.38:.48
    ambient.color.set(day?0xe4f0ff:0x9bbbea)
    ambient.groundColor.set(day?0xdfd4c7:0xd9b7a3)
    ambient.intensity=day?1.08:.62
    lighting.change(day)
    renderer.shadowMap.needsUpdate=true
  }
  function draw(p,yaw,pitch,z){
    camera.position.copy(vec(p.x,p.y,z+1.626))
    camera.rotation.set(pitch,-yaw,0)
    for(const d of controls.doors)d.node.rotation.y=d.angle*smooth(d.t)
    const home=world.address(p)
    for(const {mirror,h} of mirrors)mirror.active(home===h&&p.layer===0)
    renderer.toneMappingExposure=daylight?(home?1.18:1.03):(home?1.35:1.45)
    cull(p,renderer.shadowMap.needsUpdate || home?.trade==="Barbershop" && !p.layer)
    renderer.render(scene,camera)
    return renderer.info.render
  }
  resize()
  time(false)
  return {draw,resize,time}
}
