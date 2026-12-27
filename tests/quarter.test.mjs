import test from 'node:test'
import assert from 'node:assert/strict'
import { place, local, selectRows, pathBetween, along, pavementPose } from '../thrum_pipeline/buildings/city/quarter-route.mjs'

test('all four street transforms are rigid, with the pavement outside the lot',()=>{
  const ends=[[42,11],[11,-42],[-42,-11],[-11,42]]
  for(let r=0;r<4;r++){
    const row={x:84,z:146,r}
    const world=place(row,42,11)
    assert.deepEqual(world,[84+ends[r][0],146+ends[r][1]])
    assert.deepEqual(local(row,world),[42,11])
  }
})

test('row selection obeys the detail budget, including a distant pick',()=>{
  const cells=Array.from({length:6},(_,i)=>({x:i*84,z:0,r:0,id:'block'+i}))
  assert.deepEqual(selectRows(cells,[0,3],0,'block4'),[])
  assert.deepEqual(selectRows(cells,[0,3],2,'block4'),['block4','block0'])
  assert.deepEqual(selectRows(cells,[63,0],1,null,new Set(['block1'])),['block1'])
})

test('street camera follows a checked L-shaped path and looks through bends',()=>{
  const nodes=Object.fromEntries([[0,0],[12,0],[12,5],[0,15]].map((xz_m,k)=>['a'+k,{xz_m}]))
  const edges=[[0,1,12],[1,2,5],[0,3,15]].map(([u,v,length_m])=>({endpoints:['a'+u,'a'+v],length_m}))
  const path=pathBetween({nodes,edges},'a0','a2')
  assert.deepEqual(path.ids,['a0','a1','a2'])
  assert.equal(path.length,17)
  assert.deepEqual(along(path,-1),[0,0])
  assert.deepEqual(along(path,12),[12,0])
  assert.deepEqual(along(path,14),[12,2])
  assert.deepEqual(along(path,18),[12,5])
  const p=pavementPose(path,12)
  assert.ok(p.look[0]>12&&p.look[1]>0)
  assert.deepEqual(p.eye,[12,0])
  assert.equal(pathBetween({nodes,edges},'a2','a2').length,0)
  assert.throws(()=>pathBetween({nodes,edges:[]},'a0','a1'),/Disconnected/)
  assert.throws(()=>pathBetween({nodes,edges},'a0','a9'),/entrance/)
})
