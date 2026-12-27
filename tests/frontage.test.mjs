import test from 'node:test'
import assert from 'node:assert/strict'
import { wallProjection, checkBays } from '../thrum_pipeline/buildings/city/harbour/projection.mjs'

const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-6,[x,y].join(' vs '))

test('placing a divider anywhere on the wall recovers its position at grade',()=>{
  const corners=[[165,735],[1282,792],[205,303],[1236,97]]
  const view=wallProjection(corners, 49, 15)
  for(const [x,y,i] of [[0,0,0],[49,0,1],[0,15,2],[49,15,3]]){
    const p=view.point(x,y)
    p.forEach((v,j)=>near(v,corners[i][j]))
  }
  for(const x of [0,5,11,19.5,26,42.71,49]){
    near(view.along(view.point(x,0)[0]),x)
    for(const z of [0,1,7.43,15,23])near(view.along(...view.point(x,z)),x)
  }
  // Perspective makes equally wide lots occupy different pixel spans.
  assert.ok(Math.abs(view.point(24.5,0)[0]-723.5)>20)
})
test('flat elevations use the same horizontal and vertical units',()=>{
  const p=wallProjection([[0,1380],[1932,1380]],32.2,0)
  near(p.point(6.9,8)[0],414)
  near(p.point(6.9,8)[1],900)
  near(p.along(414),6.9)
})
test('marks reject inverted walls, out of range lengths and non-repeating stacks',()=>{
  assert.throws(()=>wallProjection([[0,3],[60,45]],21,0))
  assert.throws(()=>wallProjection([[0,300],[600,300],[20,325],[570,40]],21,9))
  assert.throws(()=>wallProjection([[0,300],[600,300]],0))
  assert.throws(()=>checkBays(['2','2'],true))
  assert.throws(()=>checkBays(['2 3','3 3'],true))
  assert.throws(()=>checkBays(['2 2','3 3 3'],true))
  assert.throws(()=>checkBays(['1 2'],false))
  assert.throws(()=>checkBays(['2.5 2'],false))
  assert.deepEqual(checkBays(['3 3 1','2, 2'],false),[[3,3,1],[2,2]])
  assert.deepEqual(checkBays(['3 3','2 2'],true),[[3,3],[2,2]])
})
