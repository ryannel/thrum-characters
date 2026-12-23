import test from 'node:test'
import assert from 'node:assert/strict'
import { Bone, BufferGeometry, Float32BufferAttribute, Uint16BufferAttribute, Skeleton,
  SkinnedMesh, Scene, AnimationClip, VectorKeyframeTrack, NumberKeyframeTrack } from 'three'
import { bindBounds, envelope } from '../pipeline/take_bounds.mjs'

function asset() {
  const mesh = new BufferGeometry()
  mesh.setAttribute('position', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, -1], 3))
  mesh.setAttribute('skinIndex', new Uint16BufferAttribute([0,1,0,0, 1,0,0,0, 0,1,0,0],4))
  mesh.setAttribute('skinWeight', new Float32BufferAttribute([.4,.6,0,0, 1,0,0,0, 1,0,0,0],4))
  mesh.morphTargetsRelative = true
  mesh.morphAttributes.position = [new Float32BufferAttribute([-2,1,0, 0,0,1, 0,-1,0],3)]
  const scene = new Scene(), obj = new SkinnedMesh(mesh)
  obj.name = 'Face'
  const a = new Bone(), b = new Bone()
  a.name = 'A'
  b.name = 'B'
  scene.add(obj)
  obj.add(a,b)
  obj.bind(new Skeleton([a,b]))
  const clip = new AnimationClip('Walk', 1, [
    new VectorKeyframeTrack('B.position', [0,1],[0,0,0, 0,2,0]),
    new NumberKeyframeTrack('Face.morphTargetInfluences',[0,1],[0,1])
  ])
  return { scene, obj, clip }
}

test('skinned envelopes include signed position offsets and both influencing bones', () => {
  const {scene,obj,clip} = asset()
  const b = bindBounds(obj)
  assert.equal(b.length,2)
  assert.deepEqual(b[0].box.min.toArray(),[-1,-1,-1])
  const result = envelope(scene,[clip])
  assert.deepEqual(result.bounds.Face.min,[-1.02,-1.02,-1.02])
  assert.deepEqual(result.bounds.Face.max,[1.02,3.02,1.02])
  assert.deepEqual(result.bounds,result.clips.Walk)
})

test('invalid weights fail before producing a culling hint', () => {
  const {scene,obj,clip} = asset()
  clip.tracks[1].values[1] = -1
  assert.throws(()=>envelope(scene,[clip]), /Face/)
  obj.geometry.attributes.skinWeight.setX(2,0.5)
  assert.throws(()=>bindBounds(obj), /normalized/)
})
