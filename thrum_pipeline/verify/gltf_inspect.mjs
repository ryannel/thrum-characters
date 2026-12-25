// Headless glTF 2.0 validator, Three.js dense vertex dumper, and GLB-hashed
// animation custom_aabb envelope computation for thrum_pipeline.verify.glb_audit.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import fs from 'node:fs/promises'
import path from 'node:path'
import validator from 'gltf-validator'
import { AnimationMixer, Box3, LoopOnce, Matrix4, Vector3 } from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'

// Polyfill minimal browser globals for Node-side GLTFLoader parsing of embedded images.
globalThis.self = globalThis
if (typeof globalThis.createImageBitmap !== 'function') {
  globalThis.createImageBitmap = async () => ({ width: 1, height: 1 })
}

function bindBounds(node) {
  const { position, skinWeight, skinIndex } = node.geometry.attributes
  const offsets = node.geometry.morphAttributes.position || []
  assert.ok(!offsets.length || node.geometry.morphTargetsRelative, 'Expected relative morph targets')
  const boxes = node.skeleton.bones.map(() => new Box3())
  const lo = new Vector3()
  const hi = new Vector3()
  const v = new Vector3()
  for (let i = 0; i < position.count; i++) {
    lo.fromBufferAttribute(position, i)
    hi.copy(lo)
    for (const attr of offsets) {
      v.fromBufferAttribute(attr, i)
      for (const axis of ['x', 'y', 'z']) {
        lo[axis] += Math.min(v[axis], 0)
        hi[axis] += Math.max(v[axis], 0)
      }
    }
    let mass = 0
    for (let k = 0; k < skinWeight.itemSize; k++) {
      const w = skinWeight.getComponent(i, k)
      assert.ok(w >= -1e-6, 'Negative skin weight')
      if (!w) continue
      mass += w
      boxes[skinIndex.getComponent(i, k)].expandByPoint(lo).expandByPoint(hi)
    }
    assert.ok(Math.abs(mass - 1) < 1e-3, `Expected normalized skin weights, got ${mass}`)
  }
  return boxes.flatMap((box, i) =>
    box.isEmpty()
      ? []
      : [{
          box,
          bone: node.skeleton.bones[i],
          local: node.skeleton.boneInverses[i].clone().multiply(node.bindMatrix),
        }]
  )
}

function posedBounds(node, bind, out) {
  const transform = new Matrix4()
  const b = new Box3()
  for (const { box, bone, local } of bind) {
    transform.multiplyMatrices(node.bindMatrixInverse, bone.matrixWorld).multiply(local)
    out.union(b.copy(box).applyMatrix4(transform))
  }
}

function computeAnimationEnvelope(scene, animations, hz = 60) {
  if (!animations.length) return null
  const padMeters = 0.02
  const nodes = []
  const clips = {}
  scene.updateMatrixWorld(true)
  scene.traverse(node => {
    if (node.isSkinnedMesh) nodes.push({ node, bind: bindBounds(node), all: new Box3() })
  })
  if (!nodes.length) return null
  const save = b => ({ min: b.min.toArray(), max: b.max.toArray() })
  const at = new Vector3()
  for (const clip of animations) {
    const mixer = new AnimationMixer(scene)
    mixer.clipAction(clip).setLoop(LoopOnce, 1).play().clampWhenFinished = true
    const frames = Math.max(1, Math.ceil(clip.duration * hz))
    const span = nodes.map(() => new Box3())
    for (let i = 0; i <= frames; i++) {
      mixer.setTime(Math.min(clip.duration, i / hz))
      scene.updateMatrixWorld(true)
      nodes.forEach(({ node, bind }, j) => posedBounds(node, bind, span[j]))
    }
    span.forEach(b => b.expandByScalar(padMeters))
    for (const u of [0.1511, 0.4642, 0.7164, 0.9567]) {
      mixer.setTime(u * clip.duration)
      scene.updateMatrixWorld(true)
      nodes.forEach(({ node }, j) => {
        for (let i = 0; i < node.geometry.attributes.position.count; i++) {
          if (!span[j].containsPoint(node.getVertexPosition(i, at))) {
            throw Error(`${clip.name}: posed vertex out of envelope on ${node.name}`)
          }
        }
      })
    }
    mixer.stopAllAction()
    clips[clip.name] = Object.fromEntries(
      nodes.map(({ node, all }, j) => {
        all.union(span[j])
        return [node.name, save(span[j])]
      })
    )
  }
  return {
    rate: hz,
    padMeters,
    space: 'mesh-local',
    clips,
    bounds: Object.fromEntries(nodes.map(({ node, all }) => [node.name, save(all)])),
  }
}

async function main() {
  const args = process.argv.slice(2)
  const glbPath = args[0]
  if (!glbPath) throw Error('Usage: node gltf_inspect.mjs <file.glb> [--dump-verts <out.f32>] [--bounds-out <out.json>]')
  let dumpVerts = null
  let boundsOut = null
  for (let i = 1; i < args.length; i++) {
    if (args[i] === '--dump-verts') dumpVerts = args[++i]
    else if (args[i] === '--bounds-out') boundsOut = args[++i]
  }

  const raw = await fs.readFile(glbPath)
  const sha256 = createHash('sha256').update(raw).digest('hex')
  const valReport = await validator.validateBytes(new Uint8Array(raw), {
    uri: path.basename(glbPath),
    maxIssues: 2000,
  })
  const { numErrors, numWarnings, numInfos, messages } = valReport.issues
  const codes = {}
  for (const item of messages) {
    codes[item.code] ??= { count: 0, message: item.message, pointer: item.pointer }
    codes[item.code].count++
  }

  const loader = new GLTFLoader()
  const gltf = await loader.parseAsync(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength), '')
  gltf.scene.updateMatrixWorld(true)

  const meshes = []
  const allWorldVerts = []
  const tmp = new Vector3()
  let totalVertices = 0
  let totalTriangles = 0
  gltf.scene.traverse(obj => {
    if (!obj.isMesh || !obj.geometry?.attributes?.position) return
    const pos = obj.geometry.attributes.position
    const count = pos.count
    const triCount = obj.geometry.index ? Math.floor(obj.geometry.index.count / 3) : Math.floor(count / 3)
    const morphCount = obj.geometry.morphAttributes.position?.length || 0
    totalVertices += count
    totalTriangles += triCount
    meshes.push({
      name: obj.name,
      isSkinnedMesh: !!obj.isSkinnedMesh,
      vertices: count,
      triangles: triCount,
      morphTargets: morphCount,
      bones: obj.skeleton?.bones?.length || 0,
    })
    if (dumpVerts) {
      const buf = new Float32Array(count * 3)
      for (let i = 0; i < count; i++) {
        tmp.fromBufferAttribute(pos, i).applyMatrix4(obj.matrixWorld)
        buf[i * 3] = tmp.x
        buf[i * 3 + 1] = tmp.y
        buf[i * 3 + 2] = tmp.z
      }
      allWorldVerts.push(buf)
    }
  })

  if (dumpVerts) {
    const merged = new Float32Array(totalVertices * 3)
    let offset = 0
    for (const chunk of allWorldVerts) {
      merged.set(chunk, offset)
      offset += chunk.length
    }
    await fs.mkdir(path.dirname(dumpVerts), { recursive: true })
    await fs.writeFile(dumpVerts, Buffer.from(merged.buffer))
  }

  const envelope = computeAnimationEnvelope(gltf.scene, gltf.animations || [])
  if (boundsOut && envelope) {
    const outPayload = { ...envelope, assetSHA256: sha256 }
    await fs.mkdir(path.dirname(boundsOut), { recursive: true })
    await fs.writeFile(boundsOut, JSON.stringify(outPayload, null, 2) + '\n')
  }

  const summary = {
    file: glbPath,
    assetSHA256: sha256,
    validator: {
      passed: numErrors === 0 && numWarnings === 0,
      numErrors,
      numWarnings,
      numInfos,
      codes,
    },
    threejs: {
      meshCount: meshes.length,
      totalVertices,
      totalTriangles,
      animationCount: (gltf.animations || []).length,
      meshes,
      hasEnvelope: !!envelope,
    },
  }
  process.stdout.write(JSON.stringify(summary) + '\n')
}

main().catch(err => {
  process.stderr.write(String(err?.stack || err) + '\n')
  process.exit(1)
})
