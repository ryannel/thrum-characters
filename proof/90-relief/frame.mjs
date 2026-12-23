// Sample the exported data including sparse Profile and the true split tangent basis.
import fs from 'node:fs'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {Vector3} from 'three'
import assert from 'node:assert/strict'
globalThis.self=globalThis
globalThis.createImageBitmap=async()=>({width:1,height:1})
const bytes=fs.readFileSync(process.argv[2])
const {scene}=await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),'')
scene.updateMatrixWorld(true)
const body=scene.getObjectByName('Body'),g=body.geometry
const profile=body.morphTargetDictionary.Profile
const sculpt=body.morphTargetDictionary.Sculpt
assert.equal(body.morphTargetInfluences[profile],1)
if(sculpt!==undefined)assert.equal(body.morphTargetInfluences[sculpt],1)
assert.ok(g.morphTargetsRelative)
const p=new Vector3(),q=new Vector3()
const a=new Float32Array(12*g.attributes.position.count)
for(let i=0;i<g.attributes.position.count;i++){
 for(const [name,off] of [['position',0],['normal',3]]){
  p.fromBufferAttribute(g.attributes[name],i).add(q.fromBufferAttribute(g.morphAttributes[name][profile],i))
  if(sculpt!==undefined)p.add(q.fromBufferAttribute(g.morphAttributes[name][sculpt],i))
  if(name==='normal')p.normalize()
  p.toArray(a,12*i+off)
 }
 a.set(g.attributes.tangent.array.subarray(i*4,i*4+4),12*i+6)
 a.set(g.attributes.uv.array.subarray(i*2,i*2+2),12*i+10)
}
fs.writeFileSync(process.argv[3]+'/frame.bin',Buffer.from(a.buffer))
fs.writeFileSync(process.argv[3]+'/tri.bin',Buffer.from(new Uint32Array(g.index.array).buffer))
