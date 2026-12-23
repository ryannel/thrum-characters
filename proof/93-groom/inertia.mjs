// World-space trajectory of an occipital marker on the real head.
import fs from 'node:fs'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {AnimationMixer, Vector3, LoopOnce} from 'three'
globalThis.self=globalThis
globalThis.createImageBitmap=async()=>({width:1,height:1})
const bytes=fs.readFileSync(process.argv[2])
const {scene,animations}=await new GLTFLoader().parseAsync(new Uint8Array(bytes).buffer,'')
const mixer=new AnimationMixer(scene)
const head=scene.getObjectByName('Head')
const skeleton=scene.getObjectByName('Body').skeleton
const inv=skeleton.boneInverses[skeleton.bones.indexOf(head)]
const marker=new Vector3(...process.argv.slice(3).map(Number)).multiplyScalar(.001).applyMatrix4(inv)
const result={}
for(const clip of animations){
 mixer.stopAllAction()
 mixer.clipAction(clip).setLoop(LoopOnce,1).play().clampWhenFinished=true
 const path=[]
 for(let i=0;i<421;i++){
  mixer.setTime(i/60)
  scene.updateMatrixWorld(true)
  path.push(marker.clone().applyMatrix4(head.matrixWorld).toArray())
 }
 result[clip.name]=path
}
console.log(JSON.stringify(result))
