// Two review builds. index.html fetches only requested cells, inspect.html is self-contained.
import { readFile,writeFile,open } from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'
import { gzipSync } from 'node:zlib'
import { build } from 'vite'
import validator from 'gltf-validator'

const directory=process.argv[2]
if(!directory)throw Error('Pass the published world directory')
const read=name=>readFile(path.join(directory,name))
const world=JSON.parse(await read('world.json'))
const prefix=world.kind==='quarter'?'quarter':'stream'
const entries=Object.entries(world.files)
const validated=[]
for(const [uri,info] of entries){
  if(!/^[a-f0-9]{64}\.(gltf|jpg|bin|png)$/.test(uri))throw Error('Unexpected dependency name')
  const bytes=await read(uri)
  if(info.bytes!==bytes.length || createHash('sha256').update(bytes).digest('hex')!==uri.split('.')[0])
    throw Error('A published dependency changed')
  if(uri.endsWith('.gltf')){
    const result=await validator.validateBytes(new Uint8Array(bytes),{
      uri,externalResourceFunction:async file=>{
        if(!Object.hasOwn(world.files,file))throw Error('Undeclared dependency')
        return new Uint8Array(await read(file))
      }})
    const {numErrors,numWarnings}=result.issues
    if(numErrors)throw Error(JSON.stringify(result.issues.messages.slice(0,4)))
    validated.push({uri,numErrors,numWarnings})
  }
}
await writeFile(path.join(directory,'validation.json'),JSON.stringify(validated,null,2))
const assets=await build({configFile:false,publicDir:false,build:{write:false,
  lib:{entry:path.join(import.meta.dirname,prefix+'-view.mjs'),name:'Avenue',formats:['iife']}}})
const js=assets[0].output.find(c=>c.type==='chunk').code
const license=await readFile('node_modules/three/LICENSE','utf8')
const source=await readFile(path.join(import.meta.dirname,prefix+'.html'),'utf8')
const html=source.replace('<!--SPEC-->',()=>JSON.stringify(world).replaceAll('<','\\u003c'))
  .replace('<!--LICENSE-->',()=>'<!-- '+license+' -->')
  .replace('<!--VIEWER-->',()=>js.replaceAll('</script','<\\/script'))
await writeFile(path.join(directory,'index.html'),html.replace('<!--PAYLOAD-->',''))
// Write the offline review one asset at a time to keep large cities out of
// the JS string-size limit. Each dependency is verified again during packaging.
const [before,after]=html.split('<!--PAYLOAD-->')
const file=await open(path.join(directory,'inspect.html'),'w')
try{
  await file.writeFile(before)
  for(const [uri] of entries){
    const bytes=await read(uri)
    if(createHash('sha256').update(bytes).digest('hex')!==uri.split('.')[0])throw Error('Asset changed during review build')
    const raw=/\.(?:png|jpg)$/.test(uri)?bytes:gzipSync(bytes,{level:3})
    await file.writeFile('<script type="application/octet-stream" id="'+uri+'">'+raw.toString('base64')+'</script>')
  }
  await file.writeFile(after)
}finally{await file.close()}
console.log('Validated',validated.length,'models',validated.reduce((n,x)=>n+x.numWarnings,0),'warnings')
