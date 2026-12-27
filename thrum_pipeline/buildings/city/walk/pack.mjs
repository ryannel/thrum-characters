import { build } from 'vite'
import { readFile,writeFile } from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { gzipSync } from 'node:zlib'

const [out,...models]=process.argv.slice(2)
const here=import.meta.dirname
const read=(dir,file)=>readFile(path.join(dir,file),'utf8')
const data=JSON.parse(await read(out,'index.json'))
const audit=JSON.parse(await read(out,'access.json'))
const check=JSON.parse(await read(out,'walk-check.json'))
const digest=bytes=>createHash('sha256').update(bytes).digest('hex')
if(!audit.passed||!check.passed||models.length!==data.rows.length)throw Error('Walking checks failed')
const fields=await readFile(path.join(out,'fields.deflate'))
if(check.index!==digest(await readFile(path.join(out,'index.json')))||check.fields!==digest(fields))
  throw Error('Run the walking checks after generating the navigation fields')
const result=await build({configFile:false,publicDir:false,build:{write:false,
  lib:{ entry: path.join(here,'view.mjs'),name:'MarketWalk',formats:['iife'] }}})
const js=result[0].output.find(c=>c.type==='chunk').code
const license=await read('node_modules/three','LICENSE')
const base=await read(here,'index.html')
let blocks=''
for(const [i,file] of models.entries()){
  const raw=await readFile(file)
  if(digest(raw)!==data.rows[i].sha||audit.sources[i]!==data.rows[i].sha)throw Error('Model changed after walk check')
  blocks+='<script type="application/octet-stream" id="row'+i+'">'+gzipSync(raw,{level:3}).toString('base64')+'</script>'
}
const content=base.replace('<!--DATA-->',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
  .replace('<!--FIELDS-->',()=>fields.toString('base64'))
  .replace('<!--MODELS-->',()=>blocks)
  .replace('<!--LICENSE-->',()=>'<!-- '+license+' -->')
  .replace('<!--VIEWER-->',()=>js.replaceAll('</script','<\\/script'))
await writeFile(path.join(out,'walk.html'),content)
console.log('Offline HTML',Math.round(content.length/10000)/100,'MB')
