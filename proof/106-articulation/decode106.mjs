/** Validate and replay the actual file through Three's animation and skinning paths. */
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {validateBytes} from 'gltf-validator';
import {readFileSync, writeFileSync, openSync, writeSync, closeSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {resolve, join} from 'node:path';

const digest = data => createHash('sha256').update(data).digest('hex');
const bytes = a => new Uint8Array(a.buffer,a.byteOffset,a.byteLength);
const write = (p,b) => writeFileSync(p,b,{flag:'wx'});
const tick = performance.now();
const tag = process.argv[2];
if (!tag || !/^[a-z][a-z0-9_]{0,49}$/.test(tag)) throw Error('Invalid run');
const root = resolve(fileURLToPath(new URL('../../.cache/review106/',import.meta.url)),tag);
const raw = readFileSync(join(root,'portrait.glb'));
const manifest = readFileSync(join(root,'export.json'));
const doc = JSON.parse(manifest);
if (doc.clip !== digest(raw)) throw Error('Unpinned portrait');
const report = await validateBytes(raw,{maxIssues:20});
const issues = report.issues;
if (issues.numErrors || issues.numWarnings) throw Error(JSON.stringify(issues));
const {scene,animations} = await new GLTFLoader().parseAsync(new Uint8Array(raw).buffer,'');
if (animations.length !== 1 || animations[0].name !== 'Delivery') throw Error('Missing clip');
const mixer = new THREE.AnimationMixer(scene);
const action = mixer.clipAction(animations[0]);
action.setLoop(THREE.LoopOnce,1);
action.clampWhenFinished = true;
action.play();
const objects = new Map();
scene.traverse(o=>{
  if (!o.isMesh) return;
  if (!o.isSkinnedMesh || o.skeleton.bones.length!==4 || objects.has(o.name)) throw Error('Check skin');
  objects.set(o.name,o);
});
const parts = Object.entries(doc.parts);
if (parts.length !== objects.size) throw Error('Unexpected mesh');
const visited = new Uint32Array(doc.count);
const triangles = [];
const pack = [];
for (const [name,meta] of parts) {
  const mesh = objects.get(name);
  if (!mesh || mesh.material.name!==name) throw Error('Part changed');
  const g = mesh.geometry;
  const id = g.getAttribute('_site').array;
  if (id.length!==meta.vertices || g.index.count!==3*meta.triangles ||
      (mesh.morphTargetInfluences?.length ?? 0)!==meta.targets) throw Error('Vertex or target count');
  for (const k of id) {
    if (!Number.isInteger(k)||k<0||k>=doc.count) throw Error('Bad vertex ID');
    visited[k]++;
  }
  for(const k of g.index.array) triangles.push(id[k]);
  pack.push([mesh,id]);
}
if(visited.includes(0)) throw Error('Missing vertex');
const tri = bytes(new Int32Array(triangles));
write(join(root,'three.tri'),tri);
const fd = openSync(join(root,'three.raw'),'wx');
const h = createHash('sha256');
const v = new THREE.Vector3();
const y = new Float32Array(doc.count*3);
let seam = 0;
try {
  for (let frame=0;frame<doc.length;frame++) {
    // At nominal times in seconds, just like a player. Keep float time quantization.
    mixer.setTime(frame/(doc.steps*doc.fps));
    scene.updateMatrixWorld(true);
    y.fill(NaN);
    for(const [mesh,id] of pack) {
      mesh.skeleton.update();
      for(let j=0;j<id.length;j++){
        mesh.getVertexPosition(j,v).applyMatrix4(mesh.matrixWorld).multiplyScalar(1000);
        const k=id[j]*3;
        if(!Number.isNaN(y[k])) seam=Math.max(seam,Math.hypot(y[k]-v.x,y[k+1]-v.y,y[k+2]-v.z));
        v.toArray(y,k);
      }
    }
    if (!y.every(Number.isFinite)) throw Error('Nonfinite position');
    const blob = bytes(y);
    h.update(blob);
    if(writeSync(fd,blob)!==blob.length)throw Error('Short write');
  }
} finally {closeSync(fd);}
const result={reader:'three',version:THREE.REVISION,issues,clip:doc.clip,manifest:digest(manifest),
  samples:h.digest('hex'),triangles:digest(tri),seam,seconds:(performance.now()-tick)/1000};
write(join(root,'three.json'),JSON.stringify(result,null,2)+'\n');
console.log(tag,doc.length,issues.numWarnings,seam,result.seconds);
