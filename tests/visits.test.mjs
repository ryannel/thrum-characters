import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import { omitShell } from '../thrum_pipeline/buildings/city/mask-slot.mjs'
import { walkLine,shopPose } from '../thrum_pipeline/buildings/city/route.mjs'

function outer(){
  const group=new T.Group()
  for(const name of ['Block.Brick','M02.Glazing']){
    const mesh=new T.Mesh(new T.BoxGeometry(),new T.MeshStandardMaterial())
    mesh.geometry.clearGroups()
    mesh.userData.name=name
    group.add(mesh)
  }
  return group
}

test('selecting either end or the middle of a terrace leaves ordered, shared buffers',()=>{
  const street=outer()
  const [stone,pane]=street.children
  const indices=stone.geometry.index
  const material=stone.material
  for(const offset of [12,0,24,12]){
    const cut=omitShell(street,{shell_triangles:16,ranges:{'Block.Brick':[offset,12],'M02.Glazing':[0,36]}})
    assert.equal(cut.triangles,16)
    assert.equal(pane.visible,false)
    const shown=stone.geometry.groups.flatMap(({start,count,materialIndex})=>{
      assert.equal(stone.material[materialIndex],material)
      return Array.from({length:count},(_,i)=>start+i)
    })
    assert.deepEqual(shown,Array.from({length:36},(_,i)=>i).filter(i=>i<offset||i>=offset+12))
    assert.equal(stone.geometry.index,indices)
    cut.restore()
    assert.equal(pane.visible,true)
    assert.equal(stone.material,material)
    assert.equal(stone.geometry.groups.length,0)
    assert.equal(stone.geometry.index,indices)
  }
})

test('stale or invalid cuts are rejected before mutating any draw group',()=>{
  for(const invalid of [[-3,36],[1,36],[0,38],[0,39],[3,33],[0,'36'],[0,36,0]]){
    const street=outer()
    assert.throws(()=>omitShell(street,{shell_triangles:16,ranges:{'Block.Brick':[12,12],'M02.Glazing':invalid}}))
    assert.ok(street.children.every(m=>m.visible&&!m.geometry.groups.length&&!Array.isArray(m.material)))
  }
  assert.throws(()=>omitShell(outer(),{shell_triangles:1,ranges:{'missing':[0,3]}}))
})

test('guides start at the actual door, bypass deep windows and finish in the top room',()=>{
  const base={w:7.18,x:32,levels:[.12,4.12,7],stairs:[
    {from_m:.12,to_m:4.12,run:2.7,rise:4/22},{from_m:4.12,to_m:7,run:2.7,rise:2.88/16}]}
  for(const params of [{},{via_shop_m:.955},{via_shop_m:3.59},{via_shop_m:3.59,side_lobby_m:3.35}]){
    const house={...base,...params}
    const path=walkLine(house)
    assert.equal(path.getPointAt(0).x,house.x+(params.via_shop_m??house.w-1.033))
    assert.ok(Math.abs(path.getPointAt(1).y-(house.levels.at(-1)+1.566))<1e-6)
    if(params.side_lobby_m){
      assert.ok(shopPose(house)[0][1]>2)
      const passage=path.getSpacedPoints(500).filter(p=>p.z>-2.25&&p.y<2)
      assert.ok(passage.every(p=>Math.abs(p.x-house.x-params.via_shop_m)<.15))
    }
  }
})
