import {test} from 'node:test'
import assert from 'node:assert/strict'
import {parse,url,viewport,focus} from '../proof/82-references/state.js'

test('native observations restore the exact pair, mismatched angles and a pixel report',()=>{
  const keys={a:'a'.repeat(64),b:'b'.repeat(64)}
  const s={...parse(''),...keys,u:'Left',v:'R 45',l:'depth',r:'normal',on:'a',mx:11,my:333,note:'Two toes & gap?',cause:'Camera',X:.25,z:5}
  assert.deepEqual(parse(url(s)),s)
  for(const bad of ['?a=missing','?a='+keys.a,'?z=0','?y=NaN','?mx=1','?region=invalid'])assert.throws(()=>parse(bad))
})
test('native scale accounts for pixel ratio and the two eyes align at matched scale',()=>{
  const f={box:[10,15,35,80],face:{eyes:[14,30],pupil:10}}
  const pose=parse('?region=Face&native=1')
  assert.equal(viewport(pose,0,f,'body',900,720,2).scale,.5)
  assert.deepEqual(focus(f,'Face','body'),[14,30.5,39.5])
  delete pose.native
  const g={...f,face:{eyes:[66,90],pupil:30}}
  const a=viewport(pose,0,f,'body',900,720,2),b=viewport(pose,1,g,'face',900,720,2)
  assert.ok(Math.abs(a.scale/b.scale-3)<1e-8)
  assert.ok(Math.abs((a.top+30*a.scale)-(b.top+90*b.scale))<1e-8)
})
test('angle lock and different regions survive a review link',()=>{
  const s=parse('?free=1&u=Front&v=Back+of+hand&r=canonical&region=Hand')
  assert.deepEqual(parse(url(s)),s)
  assert.equal(s.v,'Back of hand')
  assert.equal(s.free,'1')
})
