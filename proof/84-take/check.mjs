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
 const study={85:'shape85',87:'light87',88:'eyes88',90:'relief90',92:'speech92',93:'groom93',94:'diff94'}[process.env.STUDY]
 const source=study?'.cache/'+study+'/'+person+'/'+(process.env.VARIANT?process.env.VARIANT+'/':''):dir
 const bytes=fs.readFileSync(source+(source===dir?'take.glb':'roundtrip.glb'))
 const {issues}=await validator.validateBytes(bytes)
 assert.equal(issues.numErrors+issues.numWarnings,0,JSON.stringify(issues.messages.filter(i=>i.severity<2).slice(0,4)))
 const {scene,animations}=await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),'')
 const get=k=>scene.getObjectByName(k), boots=get('Boots'),suit=get('Suit')
 const result={}
 const hair=['groom93','diff94'].includes(study),speech=study==='speech92'||hair
 const extra=process.env.THIRD==='1'
 const expected=['Approach','ReachControl',...(speech?['Reply']:[]),...(extra?['Pickup']:[])]
 assert.deepEqual(animations.map(c=>c.name).sort(),expected.sort())
 const body=get('Body')
 let jaw=0
 for(const clip of animations){
  if(speech){
   const parts=clip.tracks.filter(t=>t.name.endsWith('.morphTargetInfluences'))
   assert.deepEqual(parts.map(t=>t.name.split('.')[0]).sort(),['Body','Enamel','Globe0','Globe1',...(hair?['Locks']:[]),'TongueBody'])
   if(hair){
    const locks=get('Locks'),roots=get('Roots')
    assert.ok(roots.isSkinnedMesh&&locks.isSkinnedMesh,'Detached groom')
    assert.ok(locks.material.alphaTest>0&&roots.material.transparent,'Root or lock opacity lost')
    const curve=parts.find(t=>t.name.startsWith('Locks.'))
    assert.equal(curve.getValueSize(),4)
    assert.ok(curve.values.some(x=>x>.3),'Missing hair response')
   }
   if(clip.name!=='ReachControl'){
    const blade=get('TongueBody'), tip=blade.morphTargetDictionary.tongueTip
    const path=parts.find(t=>t.name.startsWith('TongueBody.'))
    assert.ok(Math.max(...path.values.filter((_,i)=>i%path.getValueSize()===tip))>.6,'No tongue lift')
   }
  }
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
   if(study==='diff94')assert.equal(body.morphTargetInfluences[body.morphTargetDictionary.Sculpt],1)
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
  const mm=x=>0+Number((x*1000).toFixed(3))
  result[clip.name]={driftMm:mm(drift),floorMm:mm(floor),seatGapMm:mm(seat)}
  mixer.stopAllAction()
 }
 console.log(person,result)
 assert.ok(jaw>.3 && jaw<.35)
 assert.ok(result.Approach.driftMm<1 && result.Approach.floorMm<1)
 if(speech)assert.deepEqual(result.Reply,result.Approach,'Dialogue changed gait or contact')
 if(extra)assert.deepEqual(result.Pickup,result.Approach,'Third line changed gait or contact')
 assert.ok(result.ReachControl.driftMm>10)
 fs.writeFileSync(source+'audit.json',JSON.stringify(result,null,2))
}
