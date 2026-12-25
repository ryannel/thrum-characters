// The repository's installed validator reads the packaged binary in memory.
const fs = require('node:fs')
const validator = require('gltf-validator')
const input = fs.readFileSync(process.argv[2])
validator.validateBytes(new Uint8Array(input), {maxIssues: 1000}).then(result => {
  process.stdout.write(JSON.stringify(result))
}).catch(error => {
  console.error(error)
  process.exitCode = 1
})
