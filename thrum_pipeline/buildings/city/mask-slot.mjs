// Skip one lot in an existing material batch. Preserve its vertex/index buffers
// and avoid a second copy of the street or a download when the resident leaves.
export function omitShell(outer,visit){
  const found=new Map()
  let triangles=0
  outer.traverse(o=>{
    if(!o.isMesh)return
    const name=o.userData.name||o.name
    if(!Object.hasOwn(visit.ranges,name))return
    const range=visit.ranges[name]
    if(!Array.isArray(range)||range.length!==2)throw Error('Missing draw interval')
    const [start,count]=range
    const g=o.geometry, total=g.index?.count
    if(found.has(name)||Array.isArray(o.material)||g.groups.length||!total||
      !Number.isSafeInteger(start)||!Number.isSafeInteger(count)||
      start<0||count<=0||start%3||count%3||start+count>total)
      throw Error('Invalid lot range for '+name)
    found.set(name,{o,g,material:o.material,visible:o.visible,start,end:start+count,total})
    triangles+=count/3
  })
  // Validate the entire cut before altering anything visible.
  if(!triangles||triangles!==visit.shell_triangles||found.size!==Object.keys(visit.ranges).length)
    throw Error('Lot ranges do not match shell')
  for(const {o,g,material,start,end,total} of found.values()){
    if(start===0&&end===total){
      o.visible=false
    }else{
      o.material=[material]
      if(start>0)g.addGroup(0,start,0)
      if(end<total)g.addGroup(end,total-end,0)
    }
  }
  return {
    triangles, parts:found.size,
    restore(){
      for(const {o,g,material,visible} of found.values()){
        g.clearGroups()
        o.material=material
        o.visible=visible
      }
      found.clear()
    }
  }
}
