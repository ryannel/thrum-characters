// Sample the same decoded GLB in a separate implementation at exactly 120 Hz.
import fs from 'node:fs'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {AnimationMixer, LoopOnce, Vector3} from 'three'
import assert from 'node:assert/strict'
globalThis.self=globalThis
globalThis.createImageBitmap=async()=>({width:1,height:1})
const [path,out]=process.argv.slice(2)
const buf=fs.readFileSync(path)
const {scene,animations}=await new GLTFLoader().parseAsync(buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.length),'')
const body=scene.getObjectByName('Body'),locks=scene.getObjectByName('Locks')
const bones=['Head','LeftFoot','RightFoot'].map(k=>scene.getObjectByName(k))
const channels=['Profile','Sculpt','eyeBlinkLeft','jawOpen','mouthSmileLeft','speechPress']
const report={}
for(const clip of animations){
 const src=fs.readFileSync(out+'/'+clip.name+'.f32')
 const obs=new Float32Array(src.buffer,src.byteOffset,src.byteLength/4)
 assert.equal(obs.length,841*16)
 const mix=new AnimationMixer(scene)
 mix.clipAction(clip).setLoop(LoopOnce,1).play().clampWhenFinished=true
 const p=new Vector3(),q=new Vector3(),errors={},gait=[null,null]
 let drift=0
 function max(k,v){
  assert.ok(Number.isFinite(v))
  errors[k]=Math.max(Math.abs(v),errors[k]||0)
 }
 for(let i=0;i<841;i++){
  const t=i/120
  mix.setTime(t)
  scene.updateMatrixWorld(true)
  let c=i*16
  for(const [j,bone] of bones.entries()){
   q.fromArray(obs,c)
   c+=3
   max(bone.name+'Mm',bone.getWorldPosition(p).distanceTo(q)*1000)
   if(j===0)continue
   const phase=(t-1.8)/.61
   if(phase<0||phase>=4||Math.floor(phase)%2!==j-1){
    const first=gait[j-1]??=q.clone()
    drift=Math.max(drift,q.distanceTo(first)*1000)
   }else gait[j-1]=null
  }
  for(const name of channels){
   const index=body.morphTargetDictionary[name]
   max(name,(index===undefined?0:body.morphTargetInfluences[index])-obs[c++])
  }
  max('SwayA',locks.morphTargetInfluences[locks.morphTargetDictionary.SwayA]-obs[c++])
 }
 mix.stopAllAction()
 report[clip.name]={...errors,drift}
}
fs.writeFileSync(out+'/difference.json',JSON.stringify(report,null,2))
console.log(report.Approach)
