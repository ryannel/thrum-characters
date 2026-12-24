import fs from 'node:fs/promises'
import validator from 'gltf-validator'

const label = process.argv[2]
if (!/^[a-z0-9-]+$/.test(label) || !label) throw Error('Expected study label')
const study=process.env.THRUM_SCULPT_SET || 'E'
if (study!=='E' && !/^[a-z][a-z0-9_]{0,40}$/.test(study)) throw Error('Invalid study')
const base = new URL('../../.cache/sculpt98/'+study+'/',import.meta.url)
const spec = study==='E' ? {id:'E',stem:'Orla-E'} : JSON.parse(await fs.readFile(new URL('subject.json',base)))
if (spec.id!==study || !/^[A-Za-z][A-Za-z0-9_-]{0,60}$/.test(spec.stem)) throw Error('Invalid subject')
const folder = new URL(label+'/',base)
const input = new Uint8Array(await fs.readFile(new URL(spec.stem+'.glb',folder)))
const result = await validator.validateBytes(input,{ maxIssues: 0 })
await fs.writeFile(new URL('khronos.json', folder),JSON.stringify(result,null,2))
const {numErrors,numWarnings,numInfos,messages}=result.issues
console.log({numErrors,numWarnings,numInfos, codes:[...new Set(messages.map(m=>m.code))]})
if(numErrors || numWarnings)process.exitCode=1
