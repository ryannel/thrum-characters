// Integer pixel centres and edge tolerance follow pipeline/raster.cpp. No
// WebGL multisampling or device pixel ratio enters the source-sized mask.
export function projectMask({camera,shape},positions,indices) {
  const [height,width]=shape
  const {R,scale,offset,inverse_distance:k,center}=camera
  const xy=new Float32Array(positions.length/3*2)
  for(let i=0,address=0;i<positions.length;i+=3){
    const denominator=k?1-k*(R[2][0]*positions[i]+R[2][1]*positions[i+1]+R[2][2]*positions[i+2]):1
    if(!(denominator>0))throw Error('Vertex behind camera')
    for(let j=0;j<2;j++){
      const a=R[j]
      const v=a[0]*positions[i]+a[1]*positions[i+1]+a[2]*positions[i+2]
      const p=v*(j?-scale:scale)+offset[j]
      xy[address++]=k?center[j]+(p-center[j])/denominator:p
    }
  }
  const pixels=new Uint8Array(width*height)
  const f=Math.fround
  for(let i=0;i<indices.length;i+=3){
    const a=2*indices[i],b=2*indices[i+1],c=2*indices[i+2]
    const x0=xy[a],y0=xy[a+1]
    const x1=f(xy[b]-x0),x2=f(xy[c]-x0),y1=f(xy[b+1]-y0),y2=f(xy[c+1]-y0)
    const det=f(f(x1*y2)-f(x2*y1))
    if(Math.abs(det)<1e-10)continue
    const lo=Math.max(0,Math.ceil(Math.min(x0,xy[b],xy[c])))
    const hi=Math.min(width-1,Math.floor(Math.max(x0,xy[b],xy[c])))
    const top=Math.max(0,Math.ceil(Math.min(y0,xy[b+1],xy[c+1])))
    const end=Math.min(height-1,Math.floor(Math.max(y0,xy[b+1],xy[c+1])))
    for(let y=top;y<=end;y++)for(let x=lo;x<=hi;x++){
      const dx=f(x-x0),dy=f(y-y0)
      const u=f(f(f(dx*y2)-f(dy*x2))/det),v=f(f(f(dy*x1)-f(dx*y1))/det)
      if(u>=f(-.00001)&&v>=f(-.00001)&&f(u+v)<=f(1.00001))pixels[y*width+x]=1
    }
  }
  return pixels
}

export function difference(foreground,projected){
  if(foreground.length!==projected.length)throw Error('Different mask dimensions')
  const colors=[[12,19,23],[255,144,74],[67,198,255],[165,189,190]]
  const rgba=new Uint8ClampedArray(projected.length*4)
  let missed=0,outside=0
  for(let i=0;i<projected.length;i++){
    const value=(foreground[i]?2:0)+projected[i]
    if(value===2)missed++
    if(value===1)outside++
    const c=colors[value]
    rgba[4*i]=c[0]
    rgba[4*i+1]=c[1]
    rgba[4*i+2]=c[2]
    rgba[4*i+3]=255
  }
  return {rgba,missed,outside}
}

const masks=new Map()
async function sourceMask(src,shape){
  const image=new Image()
  image.src=src
  await image.decode()
  const [h,w]=shape
  if(image.naturalWidth!==w||image.naturalHeight!==h)throw Error('Mask dimensions changed')
  const canvas=document.createElement('canvas')
  canvas.width=w
  canvas.height=h
  const ctx=canvas.getContext('2d')
  ctx.drawImage(image,0,0)
  const data=ctx.getImageData(0,0,w,h).data
  const mask=new Uint8Array(w*h)
  for(let i=0;i<mask.length;i++)mask[i]=Number(data[4*i]>127)
  return mask
}

export function outline(canvas,geometry,entry,fail){
  const overlay=document.createElement('canvas')
  overlay.className='difference'
  canvas.after(overlay)
  let pending
  async function paint(src,frame){
    if(!masks.has(src))masks.set(src,sourceMask(src,frame.shape))
    const mask=await masks.get(src)
    if(pending!==frame.name)return
    const projected=projectMask(frame,geometry.attributes.position.array,geometry.index.array)
    const {rgba,missed,outside}=difference(mask,projected)
    const row=entry.stats.views[frame.name]
    if(missed!==row.missed||outside!==row.outside)throw Error('Outline disagrees with '+entry.glb)
    const [h,w]=frame.shape
    overlay.width=w
    overlay.height=h
    overlay.getContext('2d').putImageData(new ImageData(rgba,w,h),0,0)
    overlay.dataset.ready=frame.name
  }
  return (src,frame,style)=>{
    Object.assign(overlay.style,style)
    if(pending===frame.name)return
    pending=frame.name
    delete overlay.dataset.ready
    paint(src,frame).catch(fail)
  }
}
