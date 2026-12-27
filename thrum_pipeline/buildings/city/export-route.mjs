// Sampler for the offline geometry audit. Return the actual viewer path to Blender.
import { readFile } from 'node:fs/promises'
import { walkLine,walkPose } from './route.mjs'

const [manifest,n='1000']=process.argv.slice(2)
const {design,stairs,levels,via_shop_m,side_lobby_m}=JSON.parse(await readFile(manifest,'utf8'))
const curve=walkLine({w:design.width,stairs,levels,via_shop_m,side_lobby_m})
const zup=v=>[v.x,-v.z,v.y]
const path=Array.from({length:Number(n)+1},(_,i)=>{
  const {position,target}=walkPose(curve,i/Number(n))
  return [zup(position),zup(target)]
})
process.stdout.write(JSON.stringify(path))
