// Sample a decoded take, retaining the entire domain of the exported blend
// weights. No renderer or portrait decoder is needed for the companion data.
import { AnimationMixer, Box3, LoopOnce, Matrix4, Vector3 } from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'

export function bindBounds(node) {
  const { position, skinWeight, skinIndex } = node.geometry.attributes
  const offsets = node.geometry.morphAttributes.position || []
  assert.ok(!offsets.length || node.geometry.morphTargetsRelative)
  const boxes = node.skeleton.bones.map(() => new Box3())
  const lo = new Vector3(), hi = new Vector3(), v = new Vector3()
  for (let i = 0; i < position.count; i++) {
    // All supported take channels are positive with unit upper bound. Interval
    // arithmetic also covers any convex mix or unilateral runtime override.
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
      assert.ok(w >= 0)
      if (!w) continue
      mass += w
      boxes[skinIndex.getComponent(i, k)].expandByPoint(lo).expandByPoint(hi)
    }
    assert.ok(Math.abs(mass - 1) < 1e-4, 'Expected normalized skin')
  }
  return boxes.flatMap((box, i) => box.isEmpty() ? [] : [{
    box, bone: node.skeleton.bones[i],
    local: node.skeleton.boneInverses[i].clone().multiply(node.bindMatrix)
  }])
}

export function posedBounds(node, bind, out) {
  const transform = new Matrix4(), b = new Box3()
  for (const {box, bone, local} of bind) {
    // LBS is a convex combination of these transformed points.
    transform.multiplyMatrices(node.bindMatrixInverse, bone.matrixWorld).multiply(local)
    out.union(b.copy(box).applyMatrix4(transform))
  }
}

export function envelope(scene, animations, hz = 60) {
  assert.ok(animations.length && hz > 0 && hz <= 240)
  const pads = 0.02
  const nodes = [], clips = {}
  scene.updateMatrixWorld(true)
  scene.traverse(node => {
    if (node.isSkinnedMesh) nodes.push({ node, bind: bindBounds(node), all: new Box3() })
  })
  assert.ok(nodes.length)
  assert.equal(new Set(nodes.map(d => d.node.name)).size, nodes.length)
  const save = b => ({ min: b.min.toArray(), max: b.max.toArray() })
  const at = new Vector3()
  for (const clip of animations) {
    const mixer = new AnimationMixer(scene)
    mixer.clipAction(clip).setLoop(LoopOnce, 1).play().clampWhenFinished = true
    const frames = Math.ceil(clip.duration * hz)
    const span = nodes.map(() => new Box3())
    for (const track of clip.tracks) {
      if (!track.name.endsWith('.morphTargetInfluences')) continue
      assert.ok(track.values.every(w => w >= -1e-5 && w <= 1.00001), track.name)
    }
    for (let i = 0; i <= frames; i++) {
      mixer.setTime(Math.min(clip.duration, i / hz))
      scene.updateMatrixWorld(true)
      nodes.forEach(({node, bind}, j) => posedBounds(node, bind, span[j]))
    }
    // Read every posed vertex at independent times between sampled keys.
    // Motion faster than the allowance between samples is still possible.
    span.forEach(b => b.expandByScalar(pads))
    for (const u of [0.1511, 0.4642, 0.7164, 0.9567]) {
      mixer.setTime(u * clip.duration)
      scene.updateMatrixWorld(true)
      nodes.forEach(({node}, j) => {
        for (let i = 0; i < node.geometry.attributes.position.count; i++) {
          if (!span[j].containsPoint(node.getVertexPosition(i, at))) {
            throw Error(clip.name + ': missing posed vertex of ' + node.name)
          }
        }
      })
    }
    mixer.stopAllAction()
    clips[clip.name] = Object.fromEntries(nodes.map(({node, all}, j) => {
      all.union(span[j])
      return [node.name, save(span[j])]
    }))
  }
  return {
    rate: hz, padMeters: pads, space: 'mesh-local', clips,
    bounds: Object.fromEntries(nodes.map(({node, all}) => [node.name, save(all)]))
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  globalThis.self = globalThis
  globalThis.createImageBitmap = async () => ({width: 1, height: 1})
  const [src, dest] = process.argv.slice(2)
  const data = fs.readFileSync(src)
  const gltf = await new GLTFLoader().parseAsync(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength), '')
  const result = envelope(gltf.scene, gltf.animations)
  result.assetSHA256 = createHash('sha256').update(data).digest('hex')
  fs.writeFileSync(dest, JSON.stringify(result, null, 2) + '\n')
}
