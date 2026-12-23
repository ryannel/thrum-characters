import fs from 'node:fs/promises'
import validator from 'gltf-validator'

const label = process.argv[2]
if (!/^[a-z0-9-]+$/.test(label) || !label) throw Error('Expected study label')
const folder = new URL('../../.cache/sculpt98/E/'+label+'/',import.meta.url)
const input = new Uint8Array(await fs.readFile(new URL('Orla-E.glb', folder)))
const result = await validator.validateBytes(input,{ maxIssues: 0 })
await fs.writeFile(new URL('khronos.json', folder),JSON.stringify(result,null,2))
const {numErrors,numWarnings,numInfos,messages}=result.issues
console.log({numErrors,numWarnings,numInfos, codes:[...new Set(messages.map(m=>m.code))]})
if(numErrors || numWarnings)process.exitCode=1
