import {test} from 'node:test'
import assert from 'node:assert/strict'
import {parse,url,viewport,focus,coverageBoxes,countCoverage,conflictQuery} from '../proof/82-references/state.js'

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

test('coverage windows use figure height and exclude the white background',()=>{
  const s=parse('?region=Hips&areas=1')
  assert.equal(parse(url(s)).areas,'1')
  const boxes=coverageBoxes([20,12,300,1000])
  assert.deepEqual(boxes.Neckline,[[151,242,39,70]])
  assert.deepEqual(boxes.Hips,[[60,442,56,105],[225,442,56,105]])
  assert.deepEqual(countCoverage(new Uint8ClampedArray([255,255,255,255,36,65,84,255,195,92,75,255,0,0,0,0])),
    {total:2,visible:1})
})
test('set, selector and evidence visibility stay pinned to a saved link',()=>{
  const key='1'.repeat(64)
  const s=parse('?set='+key+'&tab=transfer&r=transfer&evidence=1&areas=1')
  assert.deepEqual(parse(url(s)),s)
  assert.equal(s.tab,'transfer')
  assert.equal(s.set,key)
  assert.throws(()=>parse('?set=bad-path'))
})

test('a surface conflict reopens both corresponding native pixel centres',()=>{
  const pair=[{angle:'Front',pixel:[1341,1413]},{angle:'L 45',pixel:[760,1103]}]
  const survey={boxes:{Front:[20,40,1700,3125],'L 45':[430,70,1000,3250]},
    inputs:{colour:'a'.repeat(64),relaxed:'b'.repeat(64)},probes:{relaxed:{examples:{test:{pair,triangle:321}}}}}
  const s=parse(url(conflictQuery('orla',survey,'test')))
  assert.equal(s.mx,1341)
  assert.equal(s.v,'L 45')
  assert.equal(s.on,'a')
  for(const [i,p] of pair.entries()){
    const v=viewport(s,i,{box:survey.boxes[p.angle]},'body',620,450,2)
    assert.equal(v.scale,.5)
    assert.ok(Math.abs((p.pixel[0]+.5)*v.scale+v.left-310)<1e-8)
    assert.ok(Math.abs((p.pixel[1]+.5)*v.scale+v.top-225)<1e-8)
  }
})

test('batch links retain all seven wrappers in order without losing the last hash',()=>{
  const keys=Array.from('abcdef1',c=>c.repeat(64)).join('.')
  const s=parse(url({batch:keys,tab:'slopes'}))
  assert.equal(s.batch,keys)
  assert.equal(s.tab,'slopes')
  assert.throws(()=>parse('?batch='+keys+'.'+'a'.repeat(64)))
  assert.throws(()=>parse('?batch=current&set='+'a'.repeat(64)))
  assert.throws(()=>parse('?batch=../data'))
})
