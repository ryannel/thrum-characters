import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {decodeRoots,rootPositions} from '../web/strands.js'
import {oralProfile,applyOral,headSpaceInverse} from '../web/oral.js'
import {shadowFrustumForMode} from '../web/studio.js'

test('decodeRoots v2 supports Uint32 triangle indices above 65535 for full-body meshes',()=>{
  const triCount=70010
  const vertCount=triCount+2
  const positions=new Float32Array(vertCount*3)
  const indices=new Uint32Array(triCount*3)
  // Place triangle 70000 at known metric coordinates.
  const targetTri=70000
  const v0=targetTri,v1=targetTri+1,v2=targetTri+2
  positions[v0*3]=1.0; positions[v0*3+1]=2.0; positions[v0*3+2]=3.0
  positions[v1*3]=2.0; positions[v1*3+1]=2.0; positions[v1*3+2]=3.0
  positions[v2*3]=1.0; positions[v2*3+1]=4.0; positions[v2*3+2]=3.0
  indices[targetTri*3]=v0
  indices[targetTri*3+1]=v1
  indices[targetTri*3+2]=v2

  const geom=new T.BufferGeometry()
  geom.setAttribute('position',new T.BufferAttribute(positions,3))
  geom.setIndex(new T.BufferAttribute(indices,1))
  const bone=new T.Bone()
  const face={
    geometry:geom,
    skeleton:{bones:[bone],boneInverses:[new T.Matrix4()]},
    bindMatrix:new T.Matrix4(),
  }

  // 1 guide + 1 strand, both anchored on triangle 70000 (exceeding Uint16 max 65535).
  const buf=new ArrayBuffer(2*12)
  const view=new DataView(buf)
  // Guide at v0 (bary = 65535, 0, 0)
  view.setUint32(0,targetTri,true)
  view.setUint16(4,65535,true)
  view.setUint16(6,0,true)
  view.setUint16(8,0,true)
  // Strand at centroid-ish (0.25, 0.25, 0.50) -> (16384, 16384, 32767)
  view.setUint32(12,targetTri,true)
  view.setUint16(16,16384,true)
  view.setUint16(18,16384,true)
  view.setUint16(20,32767,true)

  const anchors=decodeRoots(face,bone,{anchors:{guides:1,strands:1,format:2}},buf)
  assert.equal(anchors.format,2)
  assert.ok(Math.abs(anchors.base[0]-1.0)<1e-5)
  assert.ok(Math.abs(anchors.base[1]-2.0)<1e-5)
  assert.ok(Math.abs(anchors.base[2]-3.0)<1e-5)
  // Strand rest position: 0.25*v0 + 0.25*v1 + 0.50*v2 = (1.25, 3.0, 3.0)
  assert.ok(Math.abs(anchors.base[3]-1.25)<1e-4)
  assert.ok(Math.abs(anchors.base[4]-3.0)<1e-4)
  assert.ok(Math.abs(anchors.base[5]-3.0)<1e-4)

  // Deform v2 by +0.10 m in Z and confirm rootPositions carries the strand by +0.05 m.
  const delta=new Float32Array(vertCount*3)
  delta[v2*3+2]=0.10
  const target=new T.BufferAttribute(new Float32Array(3),3)
  rootPositions(anchors,'strands',delta,target)
  assert.ok(Math.abs(target.array[2]-3.05)<1e-4)

  // Reject wrong byte count and out-of-bounds triangle index.
  assert.throws(()=>decodeRoots(face,bone,{anchors:{guides:1,strands:1,format:2}},new ArrayBuffer(16)),/Incorrect root count/)
  view.setUint32(0,triCount+5,true)
  assert.throws(()=>decodeRoots(face,bone,{anchors:{guides:1,strands:1,format:2}},buf),/Invalid strand attachment/)
})

test('headSpaceInverse cancels head rotation while preserving jaw bone skinning',()=>{
  const head=new T.Bone()
  const jaw=new T.Bone()
  head.add(jaw)
  head.position.set(0,1.55,0)
  jaw.position.set(0,-0.04,-0.02)
  head.updateMatrixWorld(true)

  const skeleton=new T.Skeleton([head,jaw])
  const mesh=new T.SkinnedMesh(new T.BufferGeometry())
  mesh.bind(skeleton,new T.Matrix4())

  // Rotate head by 40 deg yaw and 15 deg pitch, and open jaw by 20 deg around +X.
  head.rotation.set(0.26,0.70,-0.12)
  jaw.rotation.set(0.35,0,0)
  head.updateMatrixWorld(true)

  const invHead=headSpaceInverse(mesh,head)
  const skinHead=new T.Matrix4()
    .multiplyMatrices(mesh.bindMatrixInverse,head.matrixWorld)
    .multiply(skeleton.boneInverses[0])
    .multiply(mesh.bindMatrix)
  const skinJaw=new T.Matrix4()
    .multiplyMatrices(mesh.bindMatrixInverse,jaw.matrixWorld)
    .multiply(skeleton.boneInverses[1])
    .multiply(mesh.bindMatrix)

  // Head-pinned vertex returns to exact bind position regardless of head rotation.
  const pHead=new T.Vector3(0.02,1.52,0.09)
  const skinnedHead=pHead.clone().applyMatrix4(skinHead).applyMatrix4(invHead)
  assert.ok(skinnedHead.distanceTo(pHead)<1e-6)

  // Jaw-pinned vertex keeps pure jaw opening rotation in Head rest frame.
  const pLower=new T.Vector3(0.0,1.47,0.08)
  const skinnedJawInHead=pLower.clone().applyMatrix4(skinJaw).applyMatrix4(invHead)
  assert.ok(skinnedJawInHead.y<pLower.y-0.025,'Jaw rotation must lower chin/lower lip in head space')
})

test('oralProfile and applyOral support post-jaw-skinning without altering legacy morph path',()=>{
  // Simple symmetric 3-point upper + 3-point lower lip contour in mouth-frame mm.
  const rest=[
    -20, 1, 0,  0, 1, 0,  20, 1, 0,
    -20,-1, 0,  0,-1, 0,  20,-1, 0,
  ]
  const data={
    rest,
    split:3,
    originMeters:[0,1.49,0.08],
    unit:1000,
    deltas:{},
    incisors:new Array(33).fill(0),
    lowerJawWeights:[0,0,0, 0.25,1.0,0.25],
    postSkinning:true,
  }
  const prof=oralProfile(data)
  const closedAperture=prof.update({})

  // Rotate jaw 18 degrees downward around TMJ pivot at (0, 1.51, 0.02) in head metres.
  const pivot=new T.Vector3(0,1.51,0.02)
  const jawMat=new T.Matrix4()
    .makeTranslation(pivot.x,pivot.y,pivot.z)
    .multiply(new T.Matrix4().makeRotationX(0.31))
    .multiply(new T.Matrix4().makeTranslation(-pivot.x,-pivot.y,-pivot.z))
  const openAperture=prof.update({},jawMat)
  assert.ok(openAperture>closedAperture+0.25,`Expected jaw-driven aperture to open (${closedAperture} -> ${openAperture})`)
  assert.ok(prof.samples.value[65]<-10,'Central lower lip should drop by >10 mm under 18 deg jaw open')

  // Verify shader injection target: postSkinning injects after skinning_vertex; legacy after morphtarget_vertex.
  const baseShader=()=>({
    uniforms:{},
    vertexShader:'#include <morphtarget_vertex>\n#include <skinning_vertex>\n#include <skinnormal_vertex>\n',
    fragmentShader:'vec3 outgoingLight = totalDiffuse;\n#include <opaque_fragment>',
  })
  const sPost=baseShader()
  applyOral(sPost,prof,'Skin')
  assert.ok(sPost.vertexShader.includes('uniform mat4 mouthHeadInverse;'))
  assert.ok(sPost.vertexShader.indexOf('vMouth=')>sPost.vertexShader.indexOf('#include <skinning_vertex>'))

  const legacyProf=oralProfile({...data,postSkinning:false})
  const sLegacy=baseShader()
  applyOral(sLegacy,legacyProf,'Skin')
  assert.ok(!sLegacy.vertexShader.includes('mouthHeadInverse'))
  assert.ok(sLegacy.vertexShader.indexOf('vMouth=')<sLegacy.vertexShader.indexOf('#include <skinning_vertex>'))
})

test('shadowFrustumForMode keeps portrait calibration and expands cleanly for fullbody',()=>{
  const p=shadowFrustumForMode('portrait',1.72)
  assert.deepEqual(p,{left:-.29,right:.29,top:.27,bottom:-.31,near:3.85,far:7.8,targetOffsetY:0})

  const f=shadowFrustumForMode('fullbody',1.85)
  assert.ok(f.right>=1.25&&f.left===-f.right)
  assert.ok(f.top>=1.25&&f.bottom===-f.top)
  assert.ok(f.near<=2.0&&f.far>=10.0)
  assert.ok(Math.abs(f.targetOffsetY-0.925)<1e-6)
})
