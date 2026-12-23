// Stream actual skinned vertices in the head frame for the depth test.
import fs from 'node:fs'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {AnimationMixer, Vector3, LoopOnce} from 'three'
import assert from 'node:assert/strict'
globalThis.self=globalThis
globalThis.createImageBitmap=async()=>({width:1,height:1})
const bytes=fs.readFileSync(process.argv[2])
const {scene,animations}=await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),'')
const mixer=new AnimationMixer(scene)
mixer.clipAction(animations.find(a=>a.name==='Approach')).setLoop(LoopOnce,1).play().clampWhenFinished=true
const parts=['Body','Globe0','Globe1'].map(k=>scene.getObjectByName(k))
const times=process.argv.slice(3).map(Number)
const v=new Vector3()
function emit(a){
 const data=Buffer.from(a.buffer,a.byteOffset,a.byteLength)
 for(let i=0;i<data.length;)i+=fs.writeSync(1,data,i,data.length-i)
}
for(const part of parts){
 const attr=part.geometry.attributes.position
 const indices=part.geometry.index.array
 emit(new Int32Array([attr.count,indices.length]))
 emit(new Int32Array(indices))
}
for(const t of times){
 mixer.setTime(t)
 scene.updateMatrixWorld(true)
 const inv=scene.getObjectByName('Head').matrixWorld.clone().invert()
 for(const o of parts){
  if(o.morphTargetDictionary?.Profile!==undefined)assert.equal(o.morphTargetInfluences[o.morphTargetDictionary.Profile],1)
  if(process.env.NO_PROFILE==='1'&&o.morphTargetDictionary?.Profile!==undefined)o.morphTargetInfluences[o.morphTargetDictionary.Profile]=0
  const verts=new Float32Array(3*o.geometry.attributes.position.count)
  const local=inv.clone().multiply(o.matrixWorld)
  for(let i=0;i<verts.length/3;i++)o.getVertexPosition(i,v).applyMatrix4(local).multiplyScalar(1000).toArray(verts,i*3)
  emit(verts)
 }
}
