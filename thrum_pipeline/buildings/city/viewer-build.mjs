// Self-contained review. Resolve private lot metadata at build time only.
import { build } from 'vite'
import { readFile,writeFile } from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'

const [input, other] = process.argv.slice(2)
if (!input?.endsWith('.glb')) throw Error('Pass a street or district GLB and optionally a matching distant GLB')
const directory = path.dirname(input)
const json = async file => JSON.parse(await readFile(file,'utf8'))
const digest = file => createHash('sha256').update(file).digest('hex')
const pack = async file => {
  const data = await json(file.slice(0,-4)+'.json')
  const bytes = await readFile(file)
  if (digest(bytes)!==data.glb_sha256) throw Error('Manifest does not describe '+file)
  return [data,bytes.toString('base64')]
}
const [source,model] = await pack(input)
const [proxy,far] = other ? await pack(other) : []
async function compatible() {
  if (proxy.length!==source.length) return false
  if (source.cells) {
    return proxy.cells?.length===source.cells.length && source.cells.every((cell,i)=>{
      const peer=proxy.cells[i]
      return ['id','x','y','opposite'].every(k=>cell[k]===peer[k])
    })
  }
  if (proxy.source===(source.source||source.glb_sha256)) return true
  // Mixed streets use their original shell proxy after promotion. Check the
  // unmodified lots byte-for-byte, and the full design for each promoted lot.
  if (proxy.lots?.length!==source.lots?.length || !source.lots?.some(l=>l.mode==='full')) return false
  for (const [i,lot] of source.lots.entries()) {
    const peer=proxy.lots[i]
    if (lot.id!==peer.id || lot.offset!==peer.offset) return false
    if (lot.glb_sha256===peer.glb_sha256) continue
    if (lot.mode!=='full'||peer.mode!=='shell') return false
    const a=await json(path.join(directory,lot.path,'building.json'))
    const b=await json(path.join(path.dirname(other),peer.path,'building.json'))
    if (a.glb_sha256!==lot.glb_sha256 || b.glb_sha256!==peer.glb_sha256 ||
      JSON.stringify(a.design)!==JSON.stringify(b.design)) return false
  }
  return true
}
if (proxy && !await compatible()) throw Error('Distant cell has a different layout or source')
const local = source.lots || []
const heroes=[]
for (const entry of local.filter(r=>r.mode==='full')){
  const hero=await json(path.join(directory,entry.path,'building.json'))
  if(hero.glb_sha256!==entry.glb_sha256||hero.id!==entry.id||hero.mode!=='full')throw Error('Mismatched house data')
  heroes.push({id:hero.id,x:entry.offset,w:hero.design.width,d:hero.design.depth??11.8,y:hero.design.wing??3.9,
    h:hero.height,levels:hero.levels,lamps:hero.lights,leaves:Object.keys(hero.doors).length,rooms:hero.rooms,
    stairs:hero.stairs,via_shop_m:hero.via_shop_m,side_lobby_m:hero.side_lobby_m})
}
const summary = m => m && ({triangles:m.triangles,materials:m.materials,primitives:m.primitives,bytes:m.bytes})
const fixtures=[]
if(source.quay)for(const lot of local){
  const card=await json(path.join(directory,lot.path,'building.json'))
  if(card.glb_sha256!==lot.glb_sha256)throw Error('Stale light anchors')
  for(const light of card.lights){
    const [x,y,z]=light.position
    fixtures.push([x+lot.offset,y,z,light.energy])
  }
}
const data = {kit:source.kit,quay:source.quay,fixtures:source.quay?fixtures:undefined,family:source.family,credit:source.credit,link:source.link,license:source.license_url,near:summary(source),far:summary(proxy),length:source.length,focus:source.focus,
  buildings:source.cells?.length*6 || local.filter(a=>a.mode!=='public').length,
  heroes}
const result=await build({configFile:false,publicDir:false,build:{write:false,
  lib:{ entry: path.join(import.meta.dirname,'viewer.mjs'), name:'Terrace', formats:['iife'] }}})
const js=result[0].output.find(c=>c.type==='chunk').code
const license=await readFile('node_modules/three/LICENSE','utf8')
const html=await readFile(path.join(import.meta.dirname,'viewer.html'),'utf8')
const content=html.replace('<!--MODEL-->',()=>model).replace('<!--FAR-->',()=>far||'')
  .replace('<!--SPEC-->',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
  .replace('<!--LICENSE-->',()=>'<!-- '+license+' -->')
  .replace('<!--VIEWER-->',()=>js.replaceAll('</script','<\\/script'))
await writeFile(path.join(directory,'inspect.html'),content)
