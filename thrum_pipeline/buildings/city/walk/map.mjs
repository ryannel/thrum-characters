import {local,location} from './movement.mjs'

export function mapView(canvas,world,choose) {
  const ctx=canvas.getContext('2d'),n=canvas.width*.5
  const sheets=new Map()
  function paper(i){
    if(sheets.has(i))return sheets.get(i)
    const grid=world.grids[i]
    const c=document.createElement('canvas')
    c.width=grid.nx
    c.height=grid.ny
    const g=c.getContext('2d')
    const image=g.createImageData(c.width,c.height)
    const words=new Uint32Array(image.data.buffer)
    const colors=[0xff716552,0xff444439,0xff322e21]
    for(let k=0;k<words.length;k++)words[k]=colors[grid.raw[k]]
    g.putImageData(image,0,0)
    sheets.set(i,c)
    return c
  }
  let pick
  canvas.addEventListener('pointerup',e=>{
    if(!pick)return
    const b=canvas.getBoundingClientRect()
    choose(pick((e.clientX-b.left)/b.width*2-1,(e.clientY-b.top)/b.height*2-1))
  })
  return function paint(p,yaw,path){
    const grid=world.grids[p.layer],scale=world.data.scale
    const radius=p.layer?7.36:11.5
    const k=n/radius
    const x=(p.x-grid.x)*scale,y=(p.y-grid.y)*scale
    pick=(a,b)=>({x:p.x+radius*a,y:p.y-radius*b,layer:p.layer})
    ctx.clearRect(0,0,2*n,2*n)
    ctx.save()
    ctx.translate(n,n)
    ctx.scale(k,-k)
    ctx.imageSmoothingEnabled=true
    ctx.drawImage(paper(p.layer),-x/scale,-y/scale,grid.nx/scale,grid.ny/scale)
    if(!p.layer){
      for(const row of world.data.rows){
        ctx.fillStyle='#19282f'
        ctx.fillRect(-p.x,row.y-p.y-3.32*row.sign,world.data.length,-7.68*row.sign)
        ctx.fillStyle='#55676b'
        ctx.fillRect(-p.x,row.y-p.y-3.28*row.sign,world.data.length,.065*row.sign)
      }
      for(const h of world.homes.values()){
        const a=location(h,h.shop,0)
        ctx.fillStyle=h.full?'#b8e4c7':'#826b55'
        ctx.fillRect(a.x-p.x-.37,a.y-p.y-.12,.74,.24)
      }
    }
    for(const [house,floor] of grid.zones){
      const [u,v]=local(house,p)
      ctx.fillStyle='#b19058'
      for(const [d,show] of [[-1,floor>0],[1,floor<house.stairs.length]]){
        if(!show)continue
        for(let i=0;i<8;i++){
          ctx.fillRect((house.center+d*.65-u)*house.sign-.34,(house.start+.336*i-v)*house.sign,.68,.079)
        }
      }
    }
    if(path){
      ctx.beginPath()
      ctx.moveTo(0,0)
      for(const a of path){
        if(a.layer!==p.layer)break
        ctx.lineTo(a.x-p.x,a.y-p.y)
      }
      ctx.lineWidth=.14
      ctx.strokeStyle='#ffde9a'
      ctx.stroke()
    }
    ctx.rotate(-yaw)
    ctx.fillStyle='#ffd99450'
    ctx.beginPath()
    ctx.moveTo(0,0)
    ctx.arc(0,0,radius*.45,1.005,2.14)
    ctx.fill()
    ctx.beginPath()
    ctx.arc(0,0,radius*.052,0,Math.PI*2)
    ctx.fillStyle='#ffe2a1'
    ctx.fill()
    ctx.lineWidth=.095
    ctx.strokeStyle='#fff9eb'
    ctx.stroke()
    ctx.restore()
  }
}
