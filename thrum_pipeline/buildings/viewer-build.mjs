import { build } from 'vite'
import { readFile,writeFile } from 'node:fs/promises'
import path from 'node:path'
import { createHash } from 'node:crypto'

const directory = process.argv[2]
if (!directory) throw Error('Pass the compiled building directory')
const read = file => readFile(path.join(directory,file))
const asset = await read('building.glb')
const meta = JSON.parse(await read('building.json'))
if (createHash('sha256').update(asset).digest('hex') !== meta.glb_sha256) throw Error('Stale asset')
const {width,depth,style} = meta.design
const title = style === 'timber' ? 'Timber workshop' : 'Brick studio'
const result = await build({configFile:false,publicDir:false,build:{write:false,
  lib:{ entry: path.join(import.meta.dirname,'viewer.mjs'), name:'Hall', formats:['iife'] }}})
const js = result[0].output.find(c=>c.type==='chunk').code
const license = await readFile('node_modules/three/LICENSE','utf8')
await writeFile(path.join(directory,'inspect.html'),`<!doctype html>
<meta charset=utf-8><title>Thrum · ${title}</title><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:#282d2b;background:#ecebe6;font:14px system-ui}
canvas{display:block;width:100vw;height:100dvh}header,fieldset{position:fixed;left:50%;transform:translateX(-50%);width:min(92%,700px)}
header{top:3%;pointer-events:none;text-align:center}small{letter-spacing:2px;text-transform:uppercase;font-size:10px;font-weight:650}h1{font:normal clamp(22px,3vw,34px) Georgia;margin:5px}
fieldset{bottom:4%;display:flex;align-items:center;justify-content:center;gap:4%;margin:0;background:#fffefaed;border:1px solid #0001;border-radius:20px;padding:12px;box-shadow:0 6px 25px #34281717}
label{display:flex;gap:8px;align-items:center;font-size:13px;font-weight:550}select{font:inherit;color:white;border:0;border-radius:10px;padding:10px 12px;background:#224944}
input{width:clamp(54px,13vw,135px);accent-color:#24645b}#status{font-size:12px;color:#625f59}
@media(max-width:550px){label{flex-direction:column;gap:1px}fieldset{bottom:2%}}
</style>
<canvas id="canvas"></canvas><header><small>Thrum / ${width} × ${depth} m / LOD ${meta.lod}</small>
<h1>${title}</h1><div id="status">Loading model…</div></header>
<fieldset id="panel" disabled><select id="view" aria-label="View"></select>
<label>Doors<input id="door" type="range" min="0" max="90" value="0"></label>
<label>Sun<input id="sun" type="range" min="-180" max="180" value="56"></label></fieldset>
<script id="spec" type="application/json">${JSON.stringify(meta).replaceAll('<','\\u003c')}</script>
<script id="asset" type="application/octet-stream">${asset.toString('base64')}</script>
<!-- ${license} -->
<script>${js.replaceAll('</script','<\\/script')}</script>`)
