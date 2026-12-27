// Horizontal metres follow the Blender floor plan. View yaw is clockwise from +Y.
export function location(house,u,v,level=0) {
  return {x:house.x+house.sign*u, y:house.y+house.sign*v, layer:house.layers[level]}
}
export function local(house,p) {
  return [(p.x-house.x)*house.sign,(p.y-house.y)*house.sign]
}
export const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y)
export const limit=(v,a,b)=>Math.max(a,Math.min(v,b))
export const smooth=t=>t*t*(3-2*t)
export const lerp=(a,b,t)=>a+(b-a)*t
export function angleDiff(a,b) {return Math.atan2(Math.sin(b-a),Math.cos(b-a))}
export function roomTarget(house,room) {
  const [u,v]=room.target
  return location(house,u,v,Number(room.level.slice(1)))
}

export function createWorld(data,bytes){
  const scale=data.scale
  const homes=new Map(data.lots.map(h=>[h.key,h]))
  let offset=0
  const grids=data.grids.map(field=>{
    const {nx,ny,x,y}=field
    const raw=bytes.subarray(offset,offset+nx*ny)
    offset+=nx*ny
    const zones=field.zones.map(([key,floor])=>[homes.get(key),floor])
    function value(a,b){
      const ix=Math.round((a-x)*scale),iy=Math.round((b-y)*scale)
      return ix<0||ix>=nx||iy<0||iy>=ny?0:raw[iy*nx+ix]
    }
    return {...field,raw,zones,value}
  })
  if(offset!==bytes.length)throw Error('Broken collision grid')
  function free(p){return grids[p.layer]?.value(p.x,p.y)===2}
  function address(p){
    if(p.layer) return homes.get(grids[p.layer].owner)
    return data.lots.find(h=>{
      const [u,v]=local(h,p)
      return u>=0 && u<h.w && v>=0 && v<h.depth+(u<h.elbow?h.wing:0)
    })
  }
  function nearby(p){
    const owner=address(p)
    if(owner) return owner
    let best,d=Infinity
    for(const h of data.lots){
      const [u,v]=local(h,p)
      const score=Math.hypot(Math.max(-u,u-h.w,0),Math.max(-v,v-h.depth-h.wing,0))
      if(score<d){best=h;d=score}
    }
    return best
  }
  function stairAt(p) {
    for(const [h,floor] of grids[p.layer].zones){
      const [x,y]=local(h,p)
      const dx=x-h.center
      if(y<h.start-.1||y>h.back||Math.abs(dx)>1.16) continue
      const step=floor-Number(dx<0)
      const flight=h.stairs[step]
      if(flight)return {h,floor,step,dx,y,flight}
    }
  }
  function height(p) {
    const stair=stairAt(p)
    if(stair){
      const {flight:f,h,y,dx}=stair
      // Centre a short ramp over the actual treads to keep the horizon stable.
      const rise=limit((y-h.start+.1)/(f.run+.1),0,1)*.5
      return lerp(f.from_m,f.to_m,dx<0?1-rise:rise)
    }
    const house=address(p)
    if(house)return house.levels[grids[p.layer].floor]
    const shoulder=Math.max(p.y,-22-p.y)
    return shoulder>=-3.30||p.x<0||p.x>data.length?0:-.125
  }
  function trial(p,x,y) {
    let layer=p.layer
    // The only vertical link is the seam in the middle of a half landing.
    const s=stairAt(p)
    if(s&&s.y>=s.h.start+s.flight.run+.29){
      const [u,v]=local(s.h,{x,y})
      if(v>=s.h.start+s.flight.run+.29 && (u<s.h.center)!==(s.dx<0)){
        layer=s.h.layers[s.step+Number(u<s.h.center)]
      }
    }
    if(grids[layer].value(x,y)!==2)return null
    const q={x,y,layer}
    // Prevent a shortcut across the empty half of a shaft or into the next landing.
    if(Math.abs(height(q)-height(p))>.155) return null
    return q
  }
  function move(p,dx,dy,blocked=()=>false,slide=true){
    const slices=Math.max(1,Math.ceil(Math.hypot(dx,dy)*scale*1.6))
    const vx=dx/slices,vy=dy/slices
    let pos=p
    for(let i=0;i<slices;i++){
      let q=trial(pos,pos.x+vx,pos.y+vy)
      if(!q||blocked(q)){
        if(!slide)break
        q=trial(pos,pos.x+vx,pos.y)
        if(!vx||!q||blocked(q)){
          q=trial(pos,pos.x,pos.y+vy)
          if(!vy||!q||blocked(q))break
        }
      }
      pos=q
    }
    return pos
  }
  function nearest(p,max=2) {
    if(free(p)) return p
    for(let r=.04;r<=max;r+=.04){
      for(let j=0;j<64;j++){
        const a=2*Math.PI*j/64
        const q={x:p.x+r*Math.sin(a),y:p.y+r*Math.cos(a),layer:p.layer}
        if(free(q))return q
      }
    }
    throw Error('No safe starting point here')
  }
  return {data,homes,grids,free,address,nearby,stairAt,height,trial,move,nearest}
}

export function doorsFor(world) {
  const doors=[]
  for(const house of world.homes.values()){
    for(const [name,d] of Object.entries(house.doors)){
      const radius=Math.hypot(d.hi[0]-d.lo[0],d.hi[1]-d.lo[1])
      doors.push({house,name,...d,layer:house.layers[d.floor],radius,t:0,stay:false})
    }
  }
  function update(p,dt) {
    let changed=false
    for(const d of doors){
      const dist=p.layer===d.layer?Math.hypot(p.x-d.mid[0],p.y-d.mid[1]):Infinity
      const pivot=Math.hypot(p.x-d.origin[0],p.y-d.origin[1])
      d.stay=dist<1.89 || (d.stay && dist<2.32) || (p.layer===d.layer&&pivot<d.radius+.35)
      const t=limit(d.t+(d.stay?1:-1)*dt/.42,0,1)
      if(t!==d.t){d.t=t;changed=true}
    }
    return changed
  }
  function blocked(p) {
    for(const d of doors){
      if(d.t===1||d.layer!==p.layer) continue
      const x=p.x-d.origin[0],y=p.y-d.origin[1]
      if(Math.abs(x)>1.85||Math.abs(y)>1.85)continue
      // Wait outside the swept sector until the hinge reaches its open stop.
      if(x*x+y*y<(d.radius+world.data.radius+.04)**2)return true
    }
    return false
  }
  return {doors,update,blocked}
}
