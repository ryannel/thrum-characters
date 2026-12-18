import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {finish} from '../web/materials.js'

for(const samples of [0,1,4]){
  test(`Fibres use alpha-to-coverage only with MSAA (${samples} samples)`,()=>{
    const mat=new T.MeshStandardMaterial({map:new T.Texture()})
    mat.name='Fibres'
    const groom=new T.Mesh(new T.BufferGeometry(),mat)
    finish(groom,null,null,[],null,null,null,null,null,samples)
    assert.equal(mat.alphaToCoverage,samples>1)
    assert.equal(mat.alphaTest,.29)
    const shader={...T.ShaderLib.standard,uniforms:{}}
    mat.onBeforeCompile(shader)
    assert.match(shader.fragmentShader,/max\( fwidth\( diffuseColor.a \), 0.00001 \)/)
    assert.match(shader.fragmentShader,/if \( diffuseColor.a < alphaTest \) discard/)
  })
}
