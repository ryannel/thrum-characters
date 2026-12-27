// Run the actual walking controls, including opening time and collision stops, offline.
import { readFile,writeFile } from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { inflateSync } from 'node:zlib'
import {createWorld,location,doorsFor,roomTarget,distance} from './movement.mjs'
import {routeTo,follow} from './route.mjs'

const [input]=process.argv.slice(2)
const data=JSON.parse(await readFile(path.join(input,'index.json'),'utf8'))
const world=createWorld(data,inflateSync(await readFile(path.join(input,'fields.deflate'))))
const {doors,blocked,update}=doorsFor(world)
const result={count:0,rooms:0,returns:0,samples:0,meters:0,peakStep:0,stops:0,crossings:0,errors:[],routes:[]}
const opened=new Set()
function visit(from,to,id){
  let p=from
  try{
    const t=performance.now()
    const route=routeTo(world,p,to)
    const ms=performance.now()-t
    let stalls=0,dist=0
    for(let i=0;i<6000&&route.length>1;i++){
      update(p,1/30)
      for(const d of doors)if(d.t===1)opened.add(d.house.key+'/'+d.name)
      const q=follow(world,route,1.81/30,blocked)
      const step=distance(q,p)
      const height=Math.abs(world.height(q)-world.height(p))
      result.peakStep=Math.max(height,result.peakStep)
      if(!world.free(q)||height>.16||step>.061)throw Error('Escaped walking surface')
      if(q.layer!==p.layer)result.crossings++
      result.samples++
      if(step<.0000001)stalls++
      else stalls=0
      if(stalls>30)throw Error('Stuck at '+JSON.stringify([p,route[1]]))
      p=q
      result.meters+=step
      dist+=step
    }
    if(distance(p,to)>.001||p.layer!==to.layer)throw Error('Did not arrive')
    result.count++
    result.routes.push({id,distance:+dist.toFixed(3),ms:+ms.toFixed(3)})
    return p
  }catch(e){
    result.errors.push([id,e.message])
    console.error(id,e.message)
    return to
  }
}
function stop(from,dx,dy,id){
  const pos=world.move(from,dx,dy,undefined,false)
  if(!world.free(from)||distance(pos,from)>Math.hypot(dx,dy)-.03)result.errors.push(['stop',id])
  else result.stops++
}
let p={x:-1,y:-4,layer:0}
const start=p
for(const h of data.lots){
  const spot=world.nearest(location(h,h.shop,-1.47))
  p=visit(p,spot,h.key+' approach')
  stop(world.nearest(location(h,h.w-.12,-1.54)),0,h.sign*2.35,h.key+' facade')
  if(!h.full){
    stop(spot,0,h.sign*2.4,h.key+' closed shell')
    continue
  }
  for(const room of h.rooms){
    p=visit(p,roomTarget(h,room),h.key+' '+room.level+' / '+room.name)
    result.rooms++
  }
  p=visit(p,spot,h.key+' return')
  result.returns++
}
const [x0,y0,x1,y1]=data.bounds
for(const [x,y] of [[x1-2,y0+2],[x0+2,y0+2],[x0+2,y1-2],[x1-2,y1-2],[x1-2,-4],[start.x,start.y]]){
  p=visit(p,{x,y,layer:0},'perimeter '+x+' '+y)
}
result.meters=+result.meters.toFixed(3)
result.activated=opened.size
result.hinges=doors.length
result.passed=result.errors.length===0
for(const [name,file] of [['index','index.json'],['fields','fields.deflate']]){
  result[name]=createHash('sha256').update(await readFile(path.join(input,file))).digest('hex')
}
await writeFile(path.join(input,'walk-check.json'),JSON.stringify(result,null,2))
console.log(JSON.stringify({...result,errors:result.errors.length,routes:undefined}))
if(!result.passed)process.exitCode=1
