import {displayPrediction} from './walk.js'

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

// One lossless byte per registered ray. The numeric audit is produced by
// proof/83-body/h3_review_quality.py from a reopened GLB. Never estimate an
// error by comparing two colourised previews or a filtered WebGL screenshot.
export function errorPixels(codes,record,score,field,band,repeated=null){
  const joint=field==='allThree',pair=field==='pair'||joint,fan=field==='fan',windowCheck=field==='normal'&&record.directions
  const maxCode=windowCheck?132:fan?19:35
  let available=0,held=0,confirmed=0,resolved=0
  if(!['depth','normal','both','pair','allThree','fan'].includes(field)||![0,1,2].includes(band)||
     (pair||fan||windowCheck)&&repeated?.length!==codes.length)
    throw Error('Invalid comparison band')
  const colors=[[12,19,23],[255,144,74],[67,198,255],[49,59,64],
    [109,138,143],[255,92,95],[164,120,255],[255,197,72],[251,249,245]]
  const rgba=new Uint8ClampedArray(codes.length*4)
  let missed=0,outside=0,count=0,agree=0,inRange=0,inAngle=0,inRepeat=0,conflicts=0,paired=0,anyCorner=0
  for(let i=0;i<codes.length;i++){
    const value=codes[i],bits=value-4
    let c=value
    if((pair||fan||windowCheck)&&(bits<0&&repeated[i]!==value||bits>=0&&(repeated[i]<4||repeated[i]>maxCode)))
      throw Error('Different support on the comparison map')
    if(bits>=0){
      if(bits>31)throw Error('Corrupt diagnostic pixel')
      count++
      const range=(bits&3)<=band,angle=((bits>>2)&3)<=band
      if(range)inRange++
      if(angle)inAngle++
      if(fan){
        const cell=repeated[i]-4,worst=cell&3,best=(cell>>2)&3,first=(bits>>2)&3
        if(best>first||worst<first)throw Error('First triangle outside the measured interval')
        if(worst<=band)agree++
        if(best<=band)anyCorner++
        c=worst<=band?4:best<=band?7:5
      }else if(pair){
        const bits4=repeated[i]-4
        const repeat=(bits4&3)<=band,conflict=((bits4>>2)&3)>band
        if(repeat)inRepeat++
        if(conflict)conflicts++
        if(range&&repeat){
          if(conflict)throw Error('Conflicting depths cannot both pass')
          paired++
          if(!joint||angle)agree++
        }
        // A conflict takes precedence irrespective of direction. On compatible
        // rays, separate range, direction and simultaneous failures.
        c=conflict?5:range&&repeat?(joint&&!angle?6:4):joint&&!angle?8:7
      }else if(windowCheck){
        // Keep the original pass metric. Violet distinguishes a whole-frame
        // miss that passes the aligned wider and tight crop checks together.
        if(angle)agree++
        c=angle?4:7
        const local=repeated[i]-5
        if(local>=0){
          available++
          if(local&64)held++
          if((local&3)<=band&&((local>>2)&3)<=band){
            confirmed++
            if(!angle){resolved++;c=6}
          }
        }
      }else if(field==='both'){
        if(range&&angle)agree++
        c=range?(angle?4:7):(angle?5:6)
      }else{
        const depth=field==='depth',good=depth?range:angle
        if(good)agree++
        c=good?4:depth?(bits&16?6:5):7
      }
    }else if(value===2)missed++
    else if(value===1)outside++
    const p=colors[c]
    rgba[4*i]=p[0]
    rgba[4*i+1]=p[1]
    rgba[4*i+2]=p[2]
    rgba[4*i+3]=255
  }
  const mismatch=(name,metric,n)=>count!==metric.covered||record.valid!==metric.valid||
    record[name][band]!==n||record[name][2]!==metric.agreeing
  if(field!=='normal'&&mismatch('depth',score.depth,inRange)||
     field!=='depth'&&mismatch('normal',score.angle,inAngle)||agree!==record[field]?.[band]||
     pair&&(inRepeat!==record.repeat?.[band]||conflicts!==record.conflicts?.[band]||paired!==record.pair?.[band])||
     windowCheck&&(available!==windowCheck.available||held!==windowCheck.held||
       confirmed!==windowCheck.confirmed?.[band]||resolved!==windowCheck.resolved?.[band])||
     fan&&anyCorner!==record.anyCorner?.[band]||missed!==score.missed||outside!==score.outside)
    throw Error('Error map and measured counts disagree')
  return rgba
}

const masks=new Map()
async function samples(src,shape,binary){
  const image=new Image()
  image.src=src
  await image.decode()
  const [h,w]=shape
  if(image.naturalWidth!==w||image.naturalHeight!==h)throw Error('Diagnostic dimensions changed')
  const canvas=document.createElement('canvas')
  canvas.width=w
  canvas.height=h
  const ctx=canvas.getContext('2d')
  ctx.drawImage(image,0,0)
  const data=ctx.getImageData(0,0,w,h).data
  const mask=new Uint8Array(w*h)
  for(let i=0;i<mask.length;i++)mask[i]=binary?Number(data[4*i]>127):data[4*i]
  return mask
}

// The per-window records predate the joint map. Evaluate the same integer
// centres in both registered byte maps, including misses in the denominator.
export function jointWindow(codes,repeat,[h,w],area){
  const [x0,y0,x1,y1]=area.box
  if(!(x0>=0&&y0>=0&&x1<=w&&y1<=h&&x0<x1&&y0<y1&&area.box.every(Number.isInteger))||
      codes.length!==w*h||repeat.length!==w*h)throw Error('Invalid joint window')
  const allThree=[0,0,0],pair=[0,0,0],both=[0,0,0]
  let valid=0,missed=0
  for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){
    const i=y*w+x,a=codes[i]-4,b=repeat[i]-4
    if(a<0){
      if(a===-2){valid++;missed++}
      continue
    }
    valid++
    const depth=a&3,normal=(a>>2)&3,mean=b&3
    for(let k=depth;k<3;k++){
      if(normal<=k)both[k]++
      if(mean<=k){
        pair[k]++
        if(normal<=k)allThree[k]++
      }
    }
  }
  if(valid!==area.valid||missed!==area.missed||
      pair.some((n,k)=>n!==area.pair[k]||both[k]!==area.both[k]))
    throw Error('Joint window and measured counts disagree')
  return {...area,allThree}
}

export async function diagnostic(src,frame,record,score,field,band,second=null){
  const [codes,repeated]=await Promise.all([
    samples(src,frame.shape,false),
    ['pair','allThree','fan'].includes(field)||field==='normal'&&record.directions?samples(second,frame.shape,false):null
  ])
  const rgba=errorPixels(codes,record,score,field,band,repeated)
  const extra=field==='fan'?record.fanImage:field==='normal'?record.directions?.image:record.pairImage
  return {rgba,codes,repeated,id:record.image+'/'+(repeated?extra+'/':'')+field+'/'+band}
}

// Use one boundary convention for marks, sections and the diagnostic image.
// Restoring offsets relative to .5 can leave a grid boundary one ulp below
// the correct index, as at Orla's marked chin.
export function sampleIndex(f,n){
  return Math.floor(f*n+8*Number.EPSILON*n)
}

export function probe(codes,[h,w],u,v,repeated=null,band=0,field='pair'){
  if(codes.length!==w*h)throw Error('Diagnostic dimensions changed')
  if(!(u>=0&&u<1&&v>=0&&v<1))return 'Outside the image'
  const x=sampleIndex(u,w),y=sampleIndex(v,h)
  if(x>=w||y>=h)return 'Outside the image'
  const value=codes[y*w+x]
  if(value<4)return ['Background','Outside the silhouette','Missing surface','No valid target'][value]
  const bits=value-4
  const bins=['≤1 mm','1–5 mm','5–20 mm','>20 mm']
  const distance=bins[bits&3]
  if(repeated){
    if(repeated.length!==codes.length)throw Error('Different repeat depth dimensions')
    const second=repeated[y*w+x]-4
    const angles=['≤5°','5–10°','10–25°','>25°']
    if(field==='normal'){
      const packed=second-1
      const first='Full '+angles[(bits>>2)&3]
      return packed<0?first+' · No crop check':first+
        ' · Tight '+angles[packed&3]+' · Wider '+angles[(packed>>2)&3]+
        ' · Raw '+angles[(packed>>4)&3]+(packed&64?' · Held':'')
    }
    if(field==='fan'){
      return 'Best '+angles[(second>>2)&3]+' · First '+angles[(bits>>2)&3]+' · Worst '+angles[second&3]
    }
    if(field==='allThree'){
      const depth=Math.max(bits&3,second&3)>band,normal=((bits>>2)&3)>band
      const why=((second>>2)&3)>band?'Depths incompatible':depth?
        (normal?'Depth and normal miss':'Depth miss'):normal?'Normal miss':'All pass'
      return why+' · First '+distance+' · Mean '+bins[second&3]+' · Normal '+angles[(bits>>2)&3]
    }
    return 'Original '+distance+' · Mean '+bins[second&3]+
      (((second>>2)&3)>band?' · Readings >'+[2,10,40][band]+' mm apart':'')
  }
  const angle=['≤5°','5–10°','10–25°','>25°'][(bits>>2)&3]
  // The first bin includes zero, which has no direction.
  return 'Depth '+distance+((bits&3)===0?'':bits&16?' farther':' closer')+' · Normal '+angle
}

export function outline(canvas,geometry,entry,fail){
  const overlay=document.createElement('canvas')
  overlay.className='difference'
  canvas.after(overlay)
  let pending
  async function paint(src,frame,id){
    if(!masks.has(src))masks.set(src,samples(src,frame.shape,true))
    const mask=await masks.get(src)
    if(pending!==id)return
    const projected=projectMask(frame,geometry.attributes.position.array,geometry.index.array)
    const {rgba,missed,outside}=difference(mask,projected)
    const row=entry.stats.views[frame.name]
    if(missed!==row.missed||outside!==row.outside)throw Error('Outline disagrees with '+entry.glb)
    show(rgba,frame)
  }
  function show(rgba,frame){
    const [h,w]=frame.shape
    overlay.width=w
    overlay.height=h
    overlay.getContext('2d').putImageData(new ImageData(rgba,w,h),0,0)
    overlay.dataset.ready=frame.name
  }
  const draw=(src,frame,style,errors)=>{
    Object.assign(overlay.style,style)
    const id=errors?.id??frame.name
    if(pending===id)return
    pending=id
    delete overlay.dataset.ready
    if(errors)show(errors.rgba,frame)
    else paint(src,frame,id).catch(fail)
  }
  draw.dispose=()=>{
    pending=undefined
    overlay.remove()
  }
  return draw
}

// The depth charts are independent of zoom, WebGL shading and antialiasing.
// Tile rows use micrometres for height, nanometres for its log derivative
// per grid interval, centidegrees for the angle, and a final flag mask.
export function sectionLocation(section,grid,point){
  const [h,w]=grid.shape,[x,y,r,b]=grid.box
  const u=(point[0]*section.size[0]-x)/(r-x)
  const v=(point[1]*section.size[1]-y)/(b-y)
  const col=sampleIndex(u,w),row=sampleIndex(v,h)
  return col>=0&&col<w&&row>=0&&row<h?[col,row]:null
}

// A map preview may be masked or rounded for display. A probe always
// addresses the original model grid and reads the saved float32 samples.
// The value comes directly from a lossless tile, never by decoding the
// display colour. An absent tile denotes a completely excluded rectangle.
export async function inputPoint(maps,grid,point,get){
  const {block}=maps.inputs
  const states=grid.states||maps.inputs.states
  const size=maps.items.frame.box.slice(2)
  const pixel=sectionLocation({size},{shape:grid.size.slice().reverse(),box:grid.box},point)
  if(!pixel)return null
  const [u,v]=pixel,i=Math.floor(u/block),j=Math.floor(v/block)
  const token=grid.tiles[i+'-'+j]
  if(!token)return {pixel,reason:states[0]}
  const {x,y,w,h,values}=await get(token)
  const {channels,width}=grid
  const total=w*h*(1+channels*width)
  if(x!==i*block||y!==j*block||w!==Math.min(block,grid.size[0]-x)||h!==Math.min(block,grid.size[1]-y)||
     typeof values!=='string'||values.length!==4*Math.ceil(total/3)||![4,8].includes(width)||
     ![1,3].includes(channels))throw Error('Different sculpt data at the mark')
  const bytes=Uint8Array.from(atob(values),s=>s.charCodeAt(0))
  const index=(v-y)*w+u-x,view=new DataView(bytes.buffer)
  const flag=bytes[index],reason=states[flag]
  if(bytes.length!==total||!reason)throw Error('Unrecognised input sample')
  if(!flag)return {pixel,reason}
  const numbers=Array.from({length:channels},(_,k)=>{
    const at=w*h+(index*channels+k)*width
    return width===4?view.getFloat32(at,true):view.getFloat64(at,true)
  })
  if(!numbers.every(Number.isFinite))throw Error('Non-finite sculpt value')
  return {pixel,reason,numbers,units:grid.units}
}

export async function nativePoint(maps,key,point,get){
  const grid=maps.items[key],block=maps.block
  const size=maps.items.frame.box.slice(2)
  const pixel=sectionLocation({size},{shape:grid.size.slice().reverse(),box:grid.box},point)
  if(!pixel)return null
  const [u,v]=pixel,i=Math.floor(u/block),j=Math.floor(v/block)
  const token=grid.tiles[i+'-'+j]
  if(!/^[a-f0-9]{64}$/.test(token))throw Error('Missing native tile')
  const {x,y,w,h,values}=await get(token)
  if(x!==i*block||y!==j*block||w!==Math.min(block,grid.size[0]-x)||
     h!==Math.min(block,grid.size[1]-y)||typeof values!=='string'||
     values.length!==4*Math.ceil(w*h*17/3))throw Error('Wrong native tile')
  const bytes=Uint8Array.from(atob(values),s=>s.charCodeAt(0))
  const index=(v-y)*w+u-x,view=new DataView(bytes.buffer)
  const row=Array.from({length:4},(_,k)=>view.getFloat32(index*16+4*k,true))
  const reason=maps.reasons[bytes[16*w*h+index]]
  if(bytes.length!==w*h*17||!row.every(Number.isFinite)||!reason)throw Error('Invalid original values')
  return {pixel,normal:row.slice(0,3),depth:row[3],reason}
}

// Resolve the exact donor of an inferred point before looking up its
// four possible original pixels. A crop is never used to fill the body grid.
export async function bodyOrigin(maps,body,rim,get){
  const t=maps.inputs?.trace
  if(!t||!body||!rim)return null
  const [x,y]=body.pixel,[h,w]=t.shape,b=maps.inputs.block
  const i=Math.floor(x/b),j=Math.floor(y/b)
  const id=t.tiles[i+'-'+j]
  let source=body.pixel,restored=false
  if(id){
    const tile=await get(id)
    if(tile.x!==i*b||tile.y!==j*b||tile.w!==Math.min(b,w-tile.x)||tile.h!==Math.min(b,h-tile.y)||
        !Array.isArray(tile.values)||tile.values.length!==tile.index?.length)throw Error('Different donor grid')
    const entry=tile.index.indexOf((y-tile.y)*tile.w+x-tile.x)
    if(entry!==-1){
      const row=tile.values[entry],[u,v,eye,onMesh]=row
      if(row.length!==4||!row.every(Number.isSafeInteger)||u<0||u>=w||v<0||v>=h||
         eye!==Number(!!body.numbers)||onMesh!==Number(!!rim.numbers)||
         !!eye!==(x===u&&y===v))throw Error('Different donor at this pixel')
      restored=!!eye
      source=[u,v]
    }
  }
  if(!body.numbers&&source===body.pixel){
    if(rim.numbers)throw Error('Missing source of the inferred support')
    return null
  }
  const [u,v]=source,xx=Math.floor(u/2),yy=Math.floor(v/2)
  const dx=2*(u%2)-1,dy=2*(v%2)-1
  const parts=await Promise.all([[0,0,9],[1,0,3],[0,1,3],[1,1,1]].map(async([a,b,q])=>{
    const col=Math.max(0,Math.min(w/2-1,xx+dx*a)),line=Math.max(0,Math.min(h/2-1,yy+dy*b))
    const sample=await nativePoint(maps,'frame',[(col+.5)*2/w,(line+.5)*2/h],get)
    if(!sample||sample.pixel[0]!==col||sample.pixel[1]!==line)throw Error('Missing body contributor')
    const z=(t.zero-sample.depth)*t.scale
    return {...sample,z,weight:sample.reason===maps.reasons[0]?q:0}
  }))
  const mass=parts.reduce((s,p)=>s+p.weight,0)
  if(mass<8||restored&&mass!==16)throw Error('Invalid original contribution weights')
  const predicted=parts.reduce((s,p)=>s+p.weight*p.z,0)/mass
  const target=await inputPoint(maps,maps.inputs.depth.body,[(u+.5)/w,(v+.5)/h],get)
  if(!target?.numbers||Math.abs(predicted-target.numbers[0])>1e-7)throw Error('Different registered depth')
  return {source,restored,borrowed:!body.numbers,cut:!rim.numbers,parts,mass,z:target.numbers[0]}
}

export function sectionGrid(section,point,region){
  const names=Object.keys(section.grids).filter(k=>k!=='frame'&&sectionLocation(section,section.grids[k],point))
  return names.includes(region)?region:names[0]
}

export function traceNormals(rows,centre,inverse,get){
  // Start all normal integrations at the same measured GLB height.
  // Stop at the first missing, grazing or open edge in each direction.
  const values=rows.map(()=>null)
  const mid=rows[centre]
  if(mid?.z==null||get(mid)==null||mid.edge)return values
  const k=inverse/1000
  values[centre]=0
  for(const d of [-1,1]){
    let height=0
    for(let i=centre+d;i>=0&&i<rows.length;i+=d){
      const row=rows[i]
      if(row?.z==null||row.edge||get(row)==null)break
      height+=d*.5*(get(row)+get(rows[i-d]))
      values[i]=k?-(1-k*mid.z)*Math.expm1(-k*height)/k:height
    }
  }
  return values
}

function sectionReading(row,local,offsets){
  if(!Array.isArray(row)||row.length!==(local?8:offsets?11:7)||!row.every(Number.isSafeInteger)||
     row.at(-1)<0||row.at(-1)>15)throw Error('Invalid cross-section sample')
  const [z,x,y,angle,a,b,c]=row,flags=row.at(-1)
  const item={z:flags&8?null:z/1000,edge:!!(flags&1),angle:flags&8?null:angle/100,
    u:flags&2?null:x/1e6,v:flags&2?null:y/1e6}
  if(local)return {...item,wu:flags&4?null:a/1e6,wv:flags&4?null:b/1e6,wide:flags&8?null:c/100}
  item.first=a/1000
  item.mean=b/1000
  if(offsets){
    if(row[8]<8||row[8]>16)throw Error('Different depth sample support')
    Object.assign(item,{even:c/1000,odd:row[7]/1000,support:row[8]/16,matched:row[9]/1000})
  }
  return item
}

export async function sectionSamples(section,part,point,vertical,get,radius=24,split=false){
  const grid=section.grids[part],block=section.block
  const centre=sectionLocation(section,grid,point)
  if(!centre)return null
  const [h,w]=grid.shape,local=part!=='frame'
  if(split&&(local||!grid.offsets))throw Error('Paired depths need measured offsets')
  const [ox,oy,r,b]=grid.box
  const uv=(x,y)=>[(ox+(x+.5)*(r-ox)/w)/section.size[0],(oy+(y+.5)*(b-oy)/h)/section.size[1]]
  const tiles=new Map(),positions=[]
  for(let n=-radius;n<=radius;n++){
    const x=centre[0]+(vertical?0:n),y=centre[1]+(vertical?n:0)
    const col=Math.floor(x/block),line=Math.floor(y/block)
    const token=grid.tiles[col+'-'+line]
    positions.push({x,y,token,point:uv(x,y)})
    if(x<0||y<0||x>=w||y>=h||!token||tiles.has(token))continue
    tiles.set(token,(async()=>{
      const tile=await get(token)
      if(tile.x!==col*block||tile.y!==line*block||tile.w!==Math.min(w-tile.x,block)||
         tile.h!==Math.min(h-tile.y,block)||tile.values?.length!==tile.index?.length||
         !tile.index.every((v,i)=>Number.isInteger(v)&&v>=0&&v<tile.w*tile.h&&(!i||v>tile.index[i-1])))
        throw Error('Cross-section tile does not match the photo grid')
      return {x:tile.x,y:tile.y,w:tile.w,rows:new Map(tile.index.map((v,i)=>[v,tile.values[i]]))}
    })())
  }
  const rows=await Promise.all(positions.map(async({x,y,token})=>{
    if(x<0||y<0||x>=w||y>=h||!token)return null
    const t=await tiles.get(token)
    const row=t.rows.get((y-t.y)*t.w+x-t.x)
    return row?sectionReading(row,local,grid.offsets):null
  }))
  const mid=rows[radius],axis=vertical?'v':'u'
  const curves={surface:rows.map(row=>row?.z==null||mid?.z==null?null:row.z-mid.z)}
  if(!local){
    for(const k of split?['even','odd']:['first','mean'])curves[k]=rows.map(t=>t&&mid?.z!=null?t[k]-mid.z:null)
  }
  curves.normal=traceNormals(rows,radius,section.inverse,t=>t[axis])
  if(local)curves.wide=traceNormals(rows,radius,section.inverse,t=>t['w'+axis])
  return {rows,mid,curves,positions,centre,radius,local,pitch:grid.pitchMm,vertical}
}

// Compare the local fold independently of a tilt or height offset.
// Every curve needs both endpoints and an uninterrupted run of samples.
export function sectionRelief(trace,radius=4,previous=null){
  if(!Number.isInteger(radius)||radius<1||radius>trace.radius)throw Error('Invalid span')
  const extract=arr=>arr.slice(trace.radius-radius,trace.radius+radius+1)
  const rows=extract(trace.rows),curves={}
  const open=rows.some(t=>t?.z==null||t.edge)
  for(const [key,source] of Object.entries(trace.curves)){
    const values=extract(source),a=values[0],b=values.at(-1)
    if(open||!values.every(Number.isFinite))continue
    curves[key]=values.map((z,i)=>z-(a+(b-a)*i/(2*radius)))
  }
  if(previous&&curves.surface){
    if(previous.radius!==trace.radius||previous.pitch!==trace.pitch||
       previous.vertical!==trace.vertical||previous.local!==trace.local||
       !previous.centre.every((v,i)=>v===trace.centre[i]))throw Error('Different section locations')
    const old=sectionRelief(previous,radius).curves.surface
    if(old)curves.prior=old
  }
  return {...trace,radius,rows,positions:extract(trace.positions),curves,relief:true}
}

// The original and the processed map share a photo camera. Render the
// unfiltered field above the preview masks, in the same display convention.

export function originalMap(maps,s){
  if(!maps?.inputs?.comparison||s.before||s.page!=='sculpt'||!['depth','normal'].includes(s.source)||
     s.edge||s.masked||s.backdrop)return null
  if(s.feed==='detail'){
    const raw=maps.inputs.normal.normal1536
    return {image:raw.image,size:raw.size,label:'1,536 prediction'}
  }
  const q=maps.items[s.crop?s.region:'frame']
  return {image:q[s.source],size:q.size,label:s.crop?'Original crop':'Original body'}
}

export function paintNormal(canvas,image){
  if(canvas.dataset.src===image.src)return
  const w=image.naturalWidth,h=image.naturalHeight
  canvas.width=w
  canvas.height=h
  const ctx=canvas.getContext('2d')
  ctx.drawImage(image,0,0)
  const pixels=ctx.getImageData(0,0,w,h)
  displayPrediction(pixels.data)
  ctx.putImageData(pixels,0,0)
  canvas.dataset.src=image.src
}

export function comparison(fig,onPosition){
  function add(tag,css,parent=fig){
    const node=document.createElement(tag)
    node.className=css
    parent.append(node)
    return node
  }
  const layer=add('div','mapOriginal')
  const image=add('img','',layer)
  const canvas=add('canvas','',layer)
  const bar=add('div','mapDivider')
  const left=add('span','originalName')
  const right=add('span','processedName')
  const controls=[layer,bar,left,right]
  const thumb=add('span','mapGrip',bar)
  thumb.textContent='↔'
  bar.tabIndex=0
  bar.setAttribute('role','slider')
  bar.setAttribute('aria-valuemin','0')
  bar.setAttribute('aria-valuemax','100')
  bar.setAttribute('aria-label','Original map visible')
  bar.title='Drag to compare. Arrow keys move the divider. Double-click to centre.'
  let position=50
  function move(value){
    position=Math.min(100,Math.max(0,Math.round(value)))
    layer.style.width=position+'%'
    bar.style.left=position+'%'
    bar.setAttribute('aria-valuenow',position)
    bar.setAttribute('aria-valuetext',position+'% original')
    left.hidden=position<24
    right.hidden=position>76
  }
  function change(value){
    move(value)
    onPosition(position)
  }
  function drag(e){
    const b=fig.getBoundingClientRect()
    change(100*(e.clientX-b.left)/b.width)
  }
  bar.onpointerdown=e=>{
    if(e.button!==0)return
    e.stopPropagation()
    bar.setPointerCapture(e.pointerId)
    drag(e)
  }
  bar.onpointermove=e=>{if(bar.hasPointerCapture(e.pointerId))drag(e)}
  bar.ondblclick=e=>{e.stopPropagation();change(50)}
  bar.onkeydown=e=>{
    const jump=e.shiftKey?10:1
    const keys={ArrowLeft:position-jump,ArrowRight:position+jump,Home:0,End:100}
    if(!Object.hasOwn(keys,e.key))return
    e.stopPropagation()
    e.preventDefault()
    change(keys[e.key])
  }
  function hide(){
    for(const node of controls)node.hidden=true
  }
  hide()
  function show(entry,split,title,normal){
    if(!entry||split==null){hide();return}
    if(image.naturalWidth!==entry.size[0]||image.naturalHeight!==entry.size[1])
      throw Error('Different original prediction size')
    if(normal)paintNormal(canvas,image)
    canvas.hidden=!normal
    image.hidden=normal
    layer.hidden=bar.hidden=false
    left.textContent=entry.label
    right.textContent=title
    move(split)
  }
  function place(style,marking){
    if(layer.hidden)return
    Object.assign((canvas.hidden?image:canvas).style,style)
    bar.style.pointerEvents=marking?'none':''
  }
  return {image,show,place}
}

// The cursor is continuous. A model pixel and an input cell under it can
// have different centres even when they share the same camera.
export function sampleCentre(grid,pixel){
  const [x,y,r,b]=grid.box
  return [x+(pixel[0]+.5)*(r-x)/grid.size[0]-.5,y+(pixel[1]+.5)*(b-y)/grid.size[1]-.5]
}

export function pairedReading(maps,key,raw,grid,selected){
  if(!raw||!selected||!grid)return null
  const p=maps.inputs
  const [a,b]=sampleCentre(maps.items[key],raw.pixel),[x,y]=sampleCentre(grid,selected.pixel)
  const result={separation:Math.hypot(a-x,b-y)}
  if(!selected.numbers)return result
  const n=selected.numbers
  if(selected.units==='direction'){
    const v=raw.normal,length=Math.hypot(...v)*Math.hypot(...n)
    if(length>0){
      const cosine=(v[0]*n[0]+v[1]*n[1]+v[2]*n[2])/length
      result.angle=180*Math.acos(Math.max(-1,Math.min(1,cosine)))/Math.PI
    }
    return result
  }
  // Directions for the height solver use a different camera basis.
  // Never report an angle against these as a change in surface direction.
  if(selected.units==='chart'||key!=='frame')return result
  const k=p.camera.inverse_distance
  const z=selected.units==='model'?p.calibration[0]*n[0]+p.calibration[1]:
    selected.units==='log metres'&&k?-Math.expm1(-k*n[0])/k:n[0]
  result.original=(p.trace.zero-raw.depth)*p.trace.scale
  result.selected=z
  if(![z,result.original].every(Number.isFinite))throw Error('Different depth calibration')
  return result
}

// The last increment is sampled on the original body grid. An inferred
// surface has no observation at this address and must never read as zero.
export async function fingerSample(grid,pixel,get){
  const t=grid?.readings
  if(!t||!pixel)return null
  const [x,y]=pixel,[w,h]=grid.size,b=t.block
  const i=Math.floor(x/b),j=Math.floor(y/b)
  const id=t.tiles[i+'-'+j]
  if(!Number.isSafeInteger(x)||!Number.isSafeInteger(y)||x<0||y<0||x>=w||y>=h||!/^[a-f0-9]{64}$/.test(id))
    throw Error('Missing finger sample')
  const tile=await get(id)
  if(tile.x!==i*b||tile.y!==j*b||tile.w!==Math.min(b,w-tile.x)||tile.h!==Math.min(b,h-tile.y)||
     !Array.isArray(tile.values)||tile.values.length!==tile.index?.length)throw Error('Different finger input grid')
  const row=tile.values[tile.index.indexOf((y-tile.y)*tile.w+x-tile.x)]
  if(row?.length!==5||!row.every(Number.isSafeInteger)||row[4]<0||row[4]>10000)
    throw Error('Invalid finger coordinates')
  const [u,v,p,q,prior]=row.map(v=>v/10000)
  return {centre:[u,v],sample:[p,q],prior}
}

export async function changeAt(fit,body,rim,get){
  if(!fit||!body?.numbers||!rim?.numbers)return null
  const [x,y]=body.pixel,[h,w]=fit.shape,b=fit.block
  const i=Math.floor(x/b),j=Math.floor(y/b)
  const id=fit.tiles[i+'-'+j]
  if(x<0||y<0||x>=w||y>=h||x!==rim.pixel[0]||y!==rim.pixel[1]||!/^[a-f0-9]{64}$/.test(id))
    throw Error('Missing displacement sample')
  const t=await get(id)
  if(t.x!==i*b||t.y!==j*b||t.w!==Math.min(b,w-t.x)||t.h!==Math.min(b,h-t.y)||
     !Array.isArray(t.values)||t.values.length!==t.index?.length)throw Error('Different displacement grid')
  const row=t.values[t.index.indexOf((y-t.y)*t.w+x-t.x)]
  if(row?.length!==2||!row.every(Number.isSafeInteger)||Math.abs(row[0])>Math.ceil(fit.movementUm[2])||
    row[1]<0||row[1]>1000||row[1]===0&&Math.abs(row[0])>2)throw Error('Invalid displacement')
  return {mm:row[0]/1000,weight:row[1]/1000}
}

// Only traced observations near the jaw have a head check. Outside that band
// the signed point change is zero by construction, and has no head reading.
export async function bankAt(fit,body,rim,get){
  if(!fit||!body?.numbers||!rim?.numbers)return null
  const [x,y]=body.pixel,{table,methods}=fit.jaw,[h,w]=table.shape,b=fit.block
  const i=Math.floor(x/b),j=Math.floor(y/b)
  if(!Number.isInteger(x)||!Number.isInteger(y)||x<0||y<0||x>=w||y>=h||x!==rim.pixel[0]||y!==rim.pixel[1])
    throw Error('Different jaw pixel')
  const id=table.tiles[i+'-'+j],fixed={mm:0,weight:0}
  if(id===undefined)return fixed
  if(!/^[a-f0-9]{64}$/.test(id))throw Error('Missing jaw measurement')
  const t=await get(id)
  if(t.x!==i*b||t.y!==j*b||t.w!==Math.min(b,w-t.x)||t.h!==Math.min(b,h-t.y)||
     !Array.isArray(t.values)||!Array.isArray(t.index)||t.values.length!==t.index.length)
    throw Error('Different jaw grid')
  const index=t.index.indexOf((y-t.y)*t.w+x-t.x)
  if(index<0)return fixed
  const r=t.values[index]
  if(![9,11].includes(r?.length)||!r.every(Number.isSafeInteger)||![0,1].includes(r[5])||
     (r.length===11&&Math.abs(r[9]-r[0]-r[2])>1)||
     (r[5]?r[3]<=0:r[3]!==0||r[4]!==0)||r.slice(6,9).some(a=>a<0||a>18000)||
     Math.abs(r[1])>Math.ceil(1000*methods.boundedbanks.movement.mm[2])||
     Math.abs(r[2])>Math.ceil(1000*methods.banks.movement.mm[2]))
    throw Error('Invalid jaw measurement')
  return {weight:1,mm:r[2]/1000,prior:r[0]/1000,bounded:(r[0]+r[1])/1000,
    ...(r.length===11?{current:r[9]/1000,mean:r[10]/1000}:{}),
    head:r[5]?r[4]/1000:null,raw:r[5]?r[3]/1e6:null,crops:r[6]/100,tight:r[7]/100,wide:r[8]/100}
}
