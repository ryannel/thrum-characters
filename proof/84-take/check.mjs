import fs from 'node:fs'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {AnimationMixer, Vector3, LoopOnce} from 'three'
import validator from 'gltf-validator'
import assert from 'node:assert/strict'

// Geometry-only independent readback. The browser review loads real images.
globalThis.self=globalThis
globalThis.createImageBitmap=async()=>({width:1,height:1})
for(const person of process.argv.slice(2)){
 const dir='.cache/take84/'+person+'/'
 const study={85:'shape85',87:'light87',88:'eyes88',90:'relief90'}[process.env.STUDY]
 const source=study?'.cache/'+study+'/'+person+'/':dir
 const bytes=fs.readFileSync(source+(source===dir?'take.glb':'roundtrip.glb'))
 const {issues}=await validator.validateBytes(bytes)
 assert.equal(issues.numErrors+issues.numWarnings,0,JSON.stringify(issues.messages.slice(0,4)))
 const {scene,animations}=await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),'')
 const get=k=>scene.getObjectByName(k), boots=get('Boots'),suit=get('Suit')
 const result={}
 assert.equal(animations.length,2)
 const body=get('Body')
 let jaw=0
 for(const clip of animations){
  const mixer=new AnimationMixer(scene)
  const action=mixer.clipAction(clip).setLoop(LoopOnce,1).play()
  action.clampWhenFinished=true
  let drift=0,floor=0,seat=Infinity,prev=[]
  for(let i=0;i<=840;i++){
   let t=i/120
   mixer.setTime(t)
   scene.updateMatrixWorld(true)
   jaw=Math.max(jaw,body.morphTargetInfluences[body.morphTargetDictionary.jawOpen])
   if(source!==dir)assert.equal(body.morphTargetInfluences[body.morphTargetDictionary.Profile],1)
   const pos=new Vector3()
   for(let j=0;j<2;j++){
    const ankle=get(['LeftFoot','RightFoot'][j]).getWorldPosition(pos)
    const phase=(t-1.8)/.61
    const planted=phase<0||phase>=4||Math.floor(phase)%2!==j
    if(planted){
     if(!prev[j])prev[j]=ankle.clone()
     drift=Math.max(drift,prev[j].distanceTo(ankle))
    }else prev[j]=null
   }
   if(i%5===0){
    let bottom=Infinity
    for(let k=0;k<boots.geometry.attributes.position.count;k++)
     bottom=Math.min(bottom,boots.getVertexPosition(k,pos).y)
    floor=Math.max(floor,Math.abs(bottom))
   }
   if(i===0){
    const [,height,z]=JSON.parse(fs.readFileSync(dir+'take.json')).seat
    for(let k=0;k<suit.geometry.attributes.position.count;k++){
     suit.getVertexPosition(k,pos)
     if(Math.abs(pos.z-z)<.23&&Math.abs(pos.x)<.265)seat=Math.min(seat,pos.y-height)
    }
   }
  }
  const mm=x=>+(x*1000).toFixed(3)
  result[clip.name]={driftMm:mm(drift),floorMm:mm(floor),seatGapMm:mm(seat)}
  mixer.stopAllAction()
 }
 console.log(person,result)
 assert.ok(jaw>.3 && jaw<.35)
 assert.ok(result.Approach.driftMm<1 && result.Approach.floorMm<1)
 assert.ok(result.ReachControl.driftMm>10)
 fs.writeFileSync(source+'audit.json',JSON.stringify(result,null,2))
}
