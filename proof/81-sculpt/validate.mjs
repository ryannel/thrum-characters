// Independent format check on each saved review export in an offline run.
import {readFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {join} from 'node:path'
import {validateBytes} from 'gltf-validator'

const [input, home='.cache/sculpt81']=process.argv.slice(2)
if(!input) throw Error('Expected the runner’s JSON lines file and optional cache path')
async function load(file) {
  const b=await readFile(join(home,'review',file))
  if(createHash('sha256').update(b).digest('hex')!==file.split('.')[0])throw Error('Different '+file)
  return b
}
const counts={exports:0,errors:0,warnings:0}
for(const line of (await readFile(input,'utf8')).trim().split('\n')){
  const run=JSON.parse(line)
  if(run.issues.length||!Object.keys(run.builds).length)throw Error('No complete builds for '+run.subject)
  for(const [stage,key] of Object.entries(run.builds)){
    const row=JSON.parse(await load(key+'.json'))
    const report=await validateBytes(await load(row.glb),{externalResourceFunction:async()=>{throw Error('External data')}})
    const {numErrors,numWarnings,messages}=report.issues
    if(numErrors||numWarnings)console.error(run.subject,stage,messages.slice(0,3))
    counts.exports++
    counts.errors+=numErrors
    counts.warnings+=numWarnings
  }
}
console.log(JSON.stringify(counts))
if(counts.errors)process.exitCode=1
