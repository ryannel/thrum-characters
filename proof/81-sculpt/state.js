export const modes = {clay:'Clay',facets:'Triangles',mask:'Mask',depth:'Depth',normal:'Normals',support:'Support'}
export const clamp = (v,lo,hi) => Math.min(hi,Math.max(lo,v))
export const initial = {v:0,z:1,x:0,y:0,yaw:0,pitch:0,light:35,mode:'clay',source:'source'}
export function restore(query, catalog) {
  const params=new URLSearchParams(query)
  const state={...initial}
  for(const [key,lo,hi] of [['v',0,999],['z',.25,40],['x',-20,20],['y',-20,20],
    ['yaw',-360,360],['pitch',-180,180],['light',-180,180],['mx',-20,20],['my',-20,20]]){
    if(params.has(key)){
      const n=Number(params.get(key))
      if(!Number.isFinite(n)||n<lo||n>hi) throw Error('Invalid view parameter '+key)
      state[key]=n
    }
  }
  for(const key of ['mode','source','cause','note']) if(params.has(key)) state[key]=params.get(key).slice(0,220)
  if(!Object.hasOwn(modes,state.mode)||!['source','mask','normal','depth'].includes(state.source)||
     !Number.isInteger(state.v)||(state.mx==null)!=(state.my==null)) throw Error('Invalid saved view')
  const rows=catalog.filter(r=>!params.has('subject')||r.subject===params.get('subject'))
  const find=k=>rows.find(r=>r.key===params.get(k))
  if(params.has('a')||params.has('b')){
    if(!find('a')||!find('b'))throw Error('Missing requested build. Restore the exact local record. No substitution made.')
    if(find('a').calibration!==find('b').calibration) throw Error('Incompatible calibrations')
    state.a=find('a').key
    state.b=find('b').key
  }else{
    const first=rows[0]
    if(!first) throw Error('No registered sculpt here. Run the offline recipe or restore the private cache.')
    state.a=rows.find(r=>r.calibration===first.calibration&&r.stage==='strict')?.key||first.key
    state.b=first.key
  }
  return state
}
export function serialize(state){
  return '?'+new URLSearchParams(Object.entries(state).filter(([k,v])=>v!==initial[k]))
}
export function viewport(s,frame,w,h){
  const [height,width]=frame.shape
  const factor=Math.min(w/width,h/height)*s.z
  const left=w/2-(.5+s.x)*width*factor, top=h/2-(.5+s.y)*height*factor
  const span=w/factor/frame.camera.scale
  const x=(left+(frame.camera.offset[0]+.5)*factor)/w
  const y=(top+(frame.camera.offset[1]+.5)*factor)/h
  return {left,top,width:width*factor,height:height*factor,
    frustum:[-x*span,(1-x)*span,y*span*h/w,(y-1)*span*h/w]}
}
