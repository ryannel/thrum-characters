// Stream every deformed vertex of the skin in file order. Materials are
// inspected separately in the real renderer and play no role in this test.
import fs from 'node:fs'
import { once } from 'node:events'
import assert from 'node:assert/strict'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { AnimationMixer, Vector3, LoopOnce } from 'three'
globalThis.self=globalThis
globalThis.createImageBitmap=async()=>({width:1,height:1})
const bytes=fs.readFileSync(process.argv[2])
const {scene,animations}=await new GLTFLoader().parseAsync(
  bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),''
)
const clip=animations.find(x=>x.name===process.argv[3])
assert.ok(clip)
const mixer=new AnimationMixer(scene)
mixer.clipAction(clip).setLoop(LoopOnce,1).play().clampWhenFinished=true
const times=process.argv.slice(4).map(Number)
assert.ok(times.length && times[0]===0)
const parts=[]
scene.traverse(o=>{ if(o.isMesh)parts.push(o) })
async function emit(a) {
  const block=Buffer.from(a.buffer,a.byteOffset,a.byteLength)
  if(!process.stdout.write(block))await once(process.stdout,'drain')
}
const counts=parts.map(p=>({name:p.name,points:p.geometry.attributes.position.count,indices:p.geometry.index.count}))
const header=Buffer.from(JSON.stringify(counts))
await emit(new Int32Array([header.length]))
await emit(header)
for(const part of parts)await emit(new Int32Array(part.geometry.index.array))
const point=new Vector3()
for(const time of times) {
  assert.ok(time>=0 && time<=clip.duration+1e-5)
  mixer.setTime(time)
  scene.updateMatrixWorld(true)
  for(const node of parts) {
    const xyz=new Float32Array(node.geometry.attributes.position.count*3)
    for(let i=0;i<xyz.length/3;i++) {
      node.getVertexPosition(i,point).applyMatrix4(node.matrixWorld).multiplyScalar(1000).toArray(xyz,i*3)
    }
    await emit(xyz)
  }
}
