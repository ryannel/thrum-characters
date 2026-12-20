import test from 'node:test'
import assert from 'node:assert/strict'
import {restore, serialize, viewport} from '../proof/81-sculpt/state.js'
const catalog=['new','old'].map(key=>({key,subject:'sample',calibration:'fixed'}))
test('review location pins both builds, camera, mark, light and separate conjecture',()=>{
  const s=restore('?a=old&b=new&v=2&light=0&pitch=-6.2&x=.3&z=4&mode=normal&source=depth&mx=0&my=.2&note=hole&cause=A%26B',catalog)
  assert.deepEqual(restore(serialize(s),catalog.slice().reverse()),s)
  assert.equal(s.cause,'A&B')
  assert.equal(s.mx,0)
})
test('unavailable or inconsistent evidence is never replaced with the latest',()=>{
  for(const s of ['?a=missing&b=new','?a=old','?subject=other','?v=-1','?z=Infinity','?mx=0']){
    assert.throws(()=>restore(s,catalog))
  }
  assert.throws(()=>restore('?a=new&b=old',[catalog[0],{...catalog[1],calibration:'other'}]))
})
test('image and orthographic camera share pixel centres at arbitrary crop',()=>{
  const frame={shape:[70,95],camera:{scale:100,offset:[46.7,30.2]}}
  for(const [w,h] of [[333,500],[350,255]]){
    const r=viewport({x:.22,y:-.04,z:2.7},frame,w,h)
    const [l,right,top,bottom]=r.frustum
    assert.ok(Math.abs((.12-l)/(right-l)*w-(r.left+(46.7+12+.5)*r.width/95))<1e-10)
    assert.ok(Math.abs((top-.1)/(top-bottom)*h-(r.top+(30.2-10+.5)*r.height/70))<1e-10)
  }
})
