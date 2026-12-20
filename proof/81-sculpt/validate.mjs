// Independent format check on each saved review export in an offline run.
import {readFile} from 'node:fs/promises'
import {text} from 'node:stream/consumers'
import {createHash} from 'node:crypto'
import {join} from 'node:path'
import {validateBytes} from 'gltf-validator'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {LoadingManager} from 'three'
import {projectMask} from './overlay.js'

const [input, home='.cache/sculpt81']=process.argv.slice(2)
if(!input) throw Error('Expected the runner’s JSON lines file and optional cache path')
async function load(file) {
  const b=await readFile(join(home,'review',file))
  if(createHash('sha256').update(b).digest('hex')!==file.split('.')[0])throw Error('Different '+file)
  return b
}
const offline=new LoadingManager().setURLModifier(()=>{throw Error('External data')})
const loader=new GLTFLoader(offline)
const counts={exports:0,errors:0,warnings:0,projections:0}
const content=input==='-'?await text(process.stdin):await readFile(input,'utf8')
for(const line of content.trim().split('\n')){
  const run=JSON.parse(line)
  if(run.issues.length||!Object.keys(run.builds).length)throw Error('No complete builds for '+run.subject)
  for(const [stage,key] of Object.entries(run.builds)){
    const row=JSON.parse(await load(key+'.json'))
    const bytes=await load(row.glb)
    const report=await validateBytes(bytes,{externalResourceFunction:async()=>{throw Error('External data')}})
    const {numErrors,numWarnings,messages}=report.issues
    if(numErrors||numWarnings)console.error(run.subject,stage,messages.slice(0,3))
    counts.exports++
    counts.errors+=numErrors
    counts.warnings+=numWarnings
    if(run.masks){
      const {scene}=await loader.parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),'')
      const g=scene.children[0].geometry
      for(const frame of row.frames){
        const mask=projectMask(frame,g.attributes.position.array,g.index.array)
        const checksum=createHash('sha256').update(mask).digest('hex')
        if(checksum!==run.masks[frame.name])throw Error('Projection differs '+key+' '+frame.name)
        counts.projections++
      }
    }
  }
}
console.log(JSON.stringify(counts))
if(counts.errors)process.exitCode=1
