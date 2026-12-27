// Route to a real room target using the same collision fields as free movement.
// A shortest path through a sparse floor grid is straightened only where the
// full-resolution walking controller can travel the resulting segment.
import {distance,location,local,lerp} from './movement.mjs'

class Heap {
  a=[]
  add(index,key) {
    const a=this.a
    let i=a.length
    while(i>0){
      const parent=(i-1)>>1
      if(a[parent].key<=key)break
      a[i]=a[parent]
      i=parent
    }
    a[i]={index,key}
  }
  take() {
    const a=this.a,first=a[0],last=a.pop()
    if(a.length){
      let i=0
      while(i*2+1<a.length){
        let j=i*2+1
        if(j+1<a.length&&a[j+1].key<a[j].key)j++
        if(last.key<=a[j].key)break
        a[i]=a[j]
        i=j
      }
      a[i]=last
    }
    return first.index
  }
}

function same(q,r) {
  return q&&q.layer===r.layer&&distance(q,r)<.00001
}

// Supercover the segment so a clipped corner cannot be skipped by one frame
// rate and hit at another. Include both neighbours at an exact grid corner.
function visible(grid,a,b,scale) {
  const x0=(a.x-grid.x)*scale,y0=(a.y-grid.y)*scale
  const dx=(b.x-a.x)*scale,dy=(b.y-a.y)*scale
  const sx=Math.sign(dx),sy=Math.sign(dy)
  let x=Math.round(x0),y=Math.round(y0)
  const tx=Math.round(x0+dx),ty=Math.round(y0+dy)
  const w=grid.nx,raw=grid.raw
  while(x!==tx||y!==ty){
    const fx=x===tx?Infinity:(x+.5*sx-x0)/dx
    const fy=y===ty?Infinity:(y+.5*sy-y0)/dy
    if(Math.abs(fx-fy)<1e-8){
      if(raw[y*w+x+sx]!==2||raw[(y+sy)*w+x]!==2)return false
      x+=sx
      y+=sy
    }else if(fx<fy)x+=sx
    else y+=sy
    if(raw[y*w+x]!==2)return false
  }
  return true
}

function floorPath(world,start,end,stride) {
  const scale=world.data.scale
  const layer=start.layer
  const grid=world.grids[layer]
  const can=(a,b)=>visible(grid,a,b,scale)&&same(world.move(a,b.x-a.x,b.y-a.y,undefined,false),b)
  if(layer!==end.layer||!world.free(start)||!world.free(end))return null
  if(can(start,end))return [end]
  const nx=Math.ceil(grid.nx/stride),ny=Math.ceil(grid.ny/stride)
  const size=nx*ny
  const pos=i=>({x:grid.x+i%nx*stride/scale,y:grid.y+Math.floor(i/nx)*stride/scale,layer})
  function pick(p){
    let best,d=Infinity
    const ix=Math.round((p.x-grid.x)*scale/stride),iy=Math.round((p.y-grid.y)*scale/stride)
    for(let j=iy-2;j<=iy+2;j++)for(let i=ix-2;i<=ix+2;i++){
      if(j<0||j>=ny||i<0||i>=nx)continue
      const k=j*nx+i,q=pos(k)
      const l=distance(q,p)
      if(l<d&&world.free(q)&&can(p,q)){best=k;d=l}
    }
    return best
  }
  const a=pick(start),b=pick(end)
  if(a==null||b==null)return null
  const cost=new Float32Array(size).fill(Infinity)
  const parent=new Int32Array(size).fill(-1)
  const heap=new Heap(),lock=new Uint8Array(size)
  cost[a]=0
  heap.add(a,0)
  const raw=grid.raw,w=grid.nx,h=grid.ny
  const dirs=[-1,1,-nx,nx,nx+1,nx-1,1-nx,-nx-1]
  function clear(x,y,dx,dy){
    for(let i=1;i<=stride;i++){
      const index=(y+i*dy)*w+x+i*dx
      if(raw[index]!==2)return false
      if(dx&&dy&&(raw[index-dx]!==2||raw[index-dy*w]!==2))return false
    }
    return true
  }
  const delta=stride/scale
  const strict=grid.zones.map(([house])=>house)
  const inShaft=(x,y)=>strict.some(h=>Math.abs(x-h.x-h.sign*h.center)<1.12&&
    (y-h.y)*h.sign>h.start-.22&&(y-h.y)*h.sign<h.back)
  while(heap.a.length){
    const c=heap.take()
    if(lock[c])continue
    lock[c]=1
    if(c===b)break
    const u=c%nx,v=Math.floor(c/nx),x=u*stride,y=v*stride
    const px=grid.x+x/scale,py=grid.y+y/scale
    const stair=inShaft(px,py)
    for(let j=0;j<dirs.length;j++){
      const n=c+dirs[j]
      if(n<0||n>=size||lock[n])continue
      const dx=n%nx-u,dy=Math.floor(n/nx)-v
      if(Math.abs(dx)>1||x+dx*stride>=w||y+dy*stride>=h)continue
      if(!clear(x,y,dx,dy))continue
      if(stair&&!can(pos(c),pos(n)))continue
      const tx=x+dx*stride,ty=y+dy*stride
      const ix=ty*w+tx
      const edge=raw[ix+6]!==2||raw[ix-6]!==2||raw[ix+w*6]!==2||raw[ix-w*6]!==2
      const g=cost[c]+delta*(j<4?1:Math.SQRT2)*(edge?1.45:1)
      if(g>=cost[n])continue
      cost[n]=g
      parent[n]=c
      const heuristic=Math.hypot(n%nx-b%nx,Math.floor(n/nx)-Math.floor(b/nx))
      heap.add(n,g+heuristic*delta)
    }
  }
  if(!lock[b]) return null
  const points=[end]
  for(let i=b;i!==-1;i=parent[i])points.push(pos(i))
  points.push(start)
  const route=[]
  for(let i=points.length-1;i>0;){
    let k=i-1
    while(k>0&&can(points[i],points[k-1]))k--
    if(!can(points[i],points[k]))return null
    if(distance(points[i],points[k])>.0001)route.push(points[k])
    i=k
  }
  return route
}

export function routeTo(world,start,goal) {
  if(!world.free(start)||!world.free(goal))throw Error('Choose a clear destination')
  const result=[start]
  function add(p){
    const a=result.at(-1)
    if(same(a,p))return
    const way=floorPath(world,a,p,5)??floorPath(world,a,p,3)??floorPath(world,a,p,2)
    if(!way)throw Error('No safe route to this point')
    result.push(...way)
  }
  function change(house,i,up){
    const y=house.start+house.stairs[i].run+.602
    const dx=up?.274:-.274
    add(location(house,house.center+dx,y,up?i:i+1))
    const b=location(house,house.center-dx,y,up?i+1:i)
    const a=result.at(-1)
    if(!same(world.move(a,b.x-a.x,b.y-a.y,undefined,false),b))
      throw Error('Cannot cross this landing')
    result.push(b)
  }
  const src=world.grids[start.layer],dest=world.grids[goal.layer]
  const sameLot=src.owner===dest.owner
  for(let i=src.floor;i>(sameLot?dest.floor:0);i--)change(world.homes.get(src.owner),i-1,false)
  for(let i=sameLot?src.floor:0;i<dest.floor;i++)change(world.homes.get(dest.owner),i,true)
  add(goal)
  return result
}

export function follow(world,path,meters,blocked) {
  let p=path[0]
  while(path.length>1&&meters>0){
    const b=path[1],d=distance(p,b),part=Math.min(d,meters)/Math.max(d,1e-8)
    const q=world.move(p,(b.x-p.x)*part,(b.y-p.y)*part,blocked,false)
    const walked=distance(p,q)
    path[0]=p=q
    if(same(q,b)){
      path.shift()
      p=path[0]
    }else if(walked<.000001) break
    meters-=walked
  }
  return p
}

export function ahead(path,meters){
  let a=path[0]
  for(const p of path.slice(1)){
    const d=distance(a,p)
    if(d>meters)return {x:lerp(a.x,p.x,meters/d),y:lerp(a.y,p.y,meters/d),layer:meters<d*.5?a.layer:p.layer}
    meters-=d
    a=p
  }
  return a
}

export function describe(world,p){
  const h=world.nearby(p)
  if(!world.address(p)) {
    const [u,v]=local(h,p)
    const where=v>h.depth?'Rear lane':u<0||u>h.w?'Side lane':v< -3.32?'Road':'Pavement'
    return {h,where,floor:0}
  }
  const floor=world.grids[p.layer].floor
  const stair=world.stairAt(p)
  if(stair)return {h,where:'Stairs',floor}
  let room,d=Infinity
  const [u,v]=local(h,p)
  for(const r of h.rooms){
    if(Number(r.level.slice(1))!==floor)continue
    const l=Math.hypot(u-r.target[0],v-r.target[1])
    if(l<d){d=l;room=r}
  }
  return {h,where:room?.name||h.trade,floor}
}
