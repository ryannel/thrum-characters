// Coordinates in glTF world XZ. A row is placed without rescaling its frontage.
const bases=[[1,0],[0,-1],[-1,0],[0,1]]
export function place(row,x,z){
  const [u,v]=bases[row.r]
  return [row.x+u*x-v*z,row.z+v*x+u*z]
}
export function local(row,[x,z]){
  const [u,v]=bases[row.r]
  return [(x-row.x)*u+(z-row.z)*v,(z-row.z)*u-(x-row.x)*v]
}
export function distanceToRow(row,eye){
  const [x,z]=local(row,eye)
  return Math.hypot(x-Math.max(0,Math.min(x,42)),z-Math.max(-14,Math.min(z,0)))
}
export function selectRows(rows,eye,n,fixed,current=new Set()){
  // Limit churn near a bisector while walking. A chosen address gets priority.
  const weight=r=>fixed===r.id?-1e3:distanceToRow(r,eye)-(current.has(r.id)?1.5:0)
  return [...rows].sort((a,b)=>weight(a)-weight(b)||a.id.localeCompare(b.id)).slice(0,n).map(r=>r.id)
}

export function pathBetween(roads,start,finish){
  const graph=new Map()
  for(const name of Object.keys(roads.nodes))graph.set(name,[])
  if(!graph.has(start)||!graph.has(finish))throw Error('Choose a marked entrance')
  for(const {endpoints:[a,b],length_m:w} of roads.edges){
    if(!(w>=0&&Number.isFinite(w)))throw Error('Invalid edge length')
    graph.get(a).push([b,w])
    graph.get(b).push([a,w])
  }
  const parents=new Map(),best=new Map([[start,0]]),frontier=new Set([start])
  while(frontier.size){
    let u,dist=Infinity
    for(const k of frontier)if(best.get(k)<dist){u=k;dist=best.get(k)}
    frontier.delete(u)
    if(u===finish){
      const ids=[]
      for(let k=u;k;k=parents.get(k))ids.unshift(k)
      return {ids,length:dist,points:ids.map(k=>roads.nodes[k].xz_m)}
    }
    for(const [v,w] of graph.get(u)){
      if(dist+w>=(best.get(v)??Infinity))continue
      best.set(v,dist+w)
      parents.set(v,u)
      frontier.add(v)
    }
  }
  throw Error('Disconnected walking graph')
}
export function along(path,distance){
  if(distance<=0)return path.points[0]
  if(distance>=path.length)return path.points.at(-1)
  for(let i=1;i<path.points.length;i++){
    const [x,z]=path.points[i-1],[u,v]=path.points[i],l=Math.hypot(u-x,v-z)
    if(l>0&&distance<=l)return [x+(u-x)*distance/l,z+(v-z)*distance/l]
    distance-=l
  }
  return path.points.at(-1)
}
export function pavementPose(path,distance){
  const eye=along(path,distance)
  const [x,z]=along(path,distance-.84),[u,v]=along(path,distance+1.58)
  const scale=3.33/Math.max(.00001,Math.hypot(u-x,v-z))
  return {eye,look:[eye[0]+(u-x)*scale,eye[1]+(v-z)*scale]}
}
