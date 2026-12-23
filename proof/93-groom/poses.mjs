// Sample the exported skin, outfit and optional groom in bind-head space.
// Re-export and independent checks use the same positions, including morphs.
import fs from 'node:fs'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {AnimationMixer, Vector3, LoopOnce} from 'three'
import assert from 'node:assert/strict'
globalThis.self=globalThis
globalThis.createImageBitmap=async()=>({width:1,height:1})
const [file,clip,objects,...args]=process.argv.slice(2)
const wind=Number(process.env.GROOM_WIND||0)
assert.ok(Number.isFinite(wind)&&Math.abs(wind)<=1)
const bytes=fs.readFileSync(file)
const {scene,animations}=await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),'')
const mixer=new AnimationMixer(scene)
mixer.clipAction(animations.find(a=>a.name===clip)).setLoop(LoopOnce,1).play().clampWhenFinished=true
const parts=objects.split(',').map(k=>scene.getObjectByName(k))
const head=scene.getObjectByName('Head')
const skeleton=parts[0].skeleton
const headRest=skeleton.boneInverses[skeleton.bones.indexOf(head)].clone().invert()
const point=new Vector3()
function emit(a){
 const data=Buffer.from(a.buffer,a.byteOffset,a.byteLength)
 for(let i=0;i<data.length;)i+=fs.writeSync(1,data,i,data.length-i)
}
for(const part of parts){
 const attr=part.geometry.attributes.position
 const indices=part.geometry.index.array
 emit(new Int32Array([attr.count,indices.length]))
 emit(new Int32Array(indices))
 emit(attr.array)
}
for(const t of args.map(Number)){
 mixer.setTime(t)
 scene.updateMatrixWorld(true)
 const inv=headRest.clone().multiply(head.matrixWorld.clone().invert())
 for(const o of parts){
  if(o.morphTargetDictionary?.Profile!==undefined)assert.equal(o.morphTargetInfluences[o.morphTargetDictionary.Profile],1)
  if(o.name==='Locks'&&wind){
   const idx=o.morphTargetDictionary
   o.morphTargetInfluences[idx.SwayA]=Math.max(0,wind)
   o.morphTargetInfluences[idx.SwayB]=Math.max(0,-wind)
  }
  const verts=new Float32Array(3*o.geometry.attributes.position.count)
  const local=inv.clone().multiply(o.matrixWorld)
  for(let i=0;i<verts.length/3;i++)o.getVertexPosition(i,point).applyMatrix4(local).multiplyScalar(1000).toArray(verts,i*3)
  emit(verts)
 }
}
