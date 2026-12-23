export const modes = {clay:'Clay',facets:'Triangles',mask:'Mask',depth:'Depth',normal:'Normals',support:'Support',errors:'Outline errors'}
export const clamp = (v,lo,hi) => Math.min(hi,Math.max(lo,v))
export const initial = {v:0,z:1,x:0,y:0,yaw:0,pitch:0,light:35,mode:'clay',source:'source'}

// A step can use a photograph for shape or landmarks before its rays
// have been locked. Only the remaining photographs can be called withheld.
export function frontStudy(record){
  // The one-camera receipt verifies export fidelity. It cannot certify
  // agreement with the source or authorise the next view.
  return record.task==='3.1'&&record.sequence?.total===1&&record.stage?.startsWith('first-')
}

export function cameraRole(record,i){
  const frame=record.frames[i]
  if(frame.used)return record.sequence&&!frontStudy(record)?'Locked':'Fit'
  if(record.sequence){
    const trial=record.settings?.trial
    if(frame.job&&trial?.inputs?.includes(frame.job))return 'Shape guide'
    if(trial?.recipe?.calibrate?.includes(i))return 'Landmarks'
    if(record.sequence.control&&!record.sequence.control.includes(frame.name))return 'Later step'
  }
  return 'Withheld'
}

export function cameraUse(records,i){
  const [a,b]=records.map(record=>cameraRole(record,i))
  return a===b?a:'A '+a.toLowerCase()+' · B '+b.toLowerCase()
}

// Keep the full trials as the entry point even after running a diagnostic.
// Picking a history keeps both stages in the same camera set.
export function defaultPair(rows) {
  if(!rows.length) throw Error('No registered sculpt here. Run the offline recipe or restore the private cache.')
  const group=rows.filter(r=>r.subject===rows[0].subject)
  let first=group.find(r=>r.stage==='nominal')||group[0]
  if(first.absolute){
    first=group.filter(r=>r.absolute).sort((a,b)=>a.fitCount-b.fitCount||b.step-a.step)[0]
  }
  const pool=group.filter(r=>r.calibration===first.calibration)
  if(first.subject?.endsWith('-sequence')){
    const steps=pool.filter(r=>r.stage.split('-').slice(0,-1).join('-')===first.stage.split('-').slice(0,-1).join('-')).sort((a,b)=>a.fitCount-b.fitCount)
    if(pool.every(r=>r.fitCount===1))return {a:pool.at(-1).key,b:pool[0].key}
    return {a:steps[0].key,b:steps.at(-1).key}
  }
  const stage=name=>pool.find(r=>r.stage===name)
  if(stage('raw')&&stage('guard'))return {a:stage('raw').key,b:(stage('volume')||stage('broad')||stage('guard')).key}
  if(stage('4-both')&&stage('8-fit'))return {a:stage('4-both').key,b:stage('8-fit').key}
  const right=stage('guided')||stage('planes')||stage('fit')||stage('both')||pool[0]
  const left=(right.stage!=='fit'&&stage('fit'))||stage('strict')||pool[0]
  return {a:left.key,b:right.key}
}

export function historyLabel(rows,active) {
  const r=rows[0]
  if(r.subject?.endsWith('-checks'))return r.views+' unused photos'
  if(r.subject?.endsWith('-sequence')){
    if(active?.sequence){
      const {total,profile}=active.sequence
      return total+' steps · '+profile
    }
    const final=rows.filter(s=>!s.stage.startsWith('shell-')).reduce((a,b)=>a.fitCount>=b.fitCount?a:b,r)
    return final.fitCount===1?'Hollow front':final.fitCount+' steps · '+final.stage.split('-')[0]
  }
  if(r.subject?.endsWith('-common'))return 'Matched cameras'
  if(r.subject==='orla-camera-test')return 'Extra cameras'
  if(r.outlineOnly)return 'Design check'
  if(r.absolute)return (1000*r.step).toFixed(1)+' mm · '+r.fitCount+' fit'
  if(r.fitCount<r.views)return r.fitCount+' fit · '+(r.views-r.fitCount)+' withheld'
  return rows.some(t=>t.stage==='nominal')?'Aligned':'Initial'
}

// A rear pass can replace depth on an entire surface while gaining no
// outline pixels. Report field agreement when A is the actual parent.
export function pairedGain(before,after,key){
  if(!after.sequence||!after.parent||after.parent!==key||
      !(after.diagnostic?.chart||after.diagnostic?.sheet))return null
  const name=after.diagnostic.stage.view
  const a=before.stats.views[name],b=after.stats.views[name]
  const pct=v=>(100*v).toFixed(1)+'%'
  const change=(x,y)=>pct(x)+' → '+pct(y)
  return name+' · overlap '+change(a.iou,b.iou)+' · depth '+change(a.depth.within,b.depth.within)+
    ' · normals '+change(a.angle.within,b.angle.within)
}

// A sheet can add observations, but it cannot erase the earlier triangles
// visible outside this silhouette. This is an upper bound, not a forecast.
export function fixedLimit(record){
  if(!record.diagnostic?.sheet)return null
  const {before,view}=record.diagnostic.stage
  if(!before||!(before.inside>0)||!(before.outside>=0))return null
  return {
    label:'Overlap limit '+(100*before.inside/(before.inside+before.outside)).toFixed(1)+'%',
    reason:before.outside.toLocaleString('en')+' pixels of the prior surface fall outside '+view+
      '. Keeping every prior triangle fixes those pixels. This limit assumes all missing pixels can be filled.'
  }
}

export function sequenceSteps(record,key,catalog){
  if(!record.sequence)return []
  const {profile,total,family}=record.sequence
  const prefix=profile+'-'+(family?family.slice(0,16)+'-':'')
  const rows=catalog.filter(r=>r.subject===record.subject&&r.calibration===record.calibration&&
    r.stage.startsWith(prefix)&&/^\d+$/.test(r.stage.slice(prefix.length))&&Number(r.stage.slice(prefix.length))===r.fitCount)
  return record.frames.slice(0,total).map((f,i)=>{
    const find=n=>record.sequence.index===n?key:rows.find(r=>r.fitCount===n)?.key
    return {name:f.name,a:find(Math.max(1,i)),b:find(i+1),v:i}
  })
}

// A change of validation code can re-register identical exports. Avoid
// duplicate options without hiding an older explicitly requested record.
export function choices(rows,key) {
  const result=[],seen=new Set()
  for(const row of rows){
    const id=[row.calibration,row.stage,row.glb].join('/')
    if(!row.glb||!seen.has(id)||row.key===key)result.push(row)
    seen.add(id)
  }
  return result
}

export function readView(params) {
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
  if(state.mode==='errors'&&(state.yaw||state.pitch))throw Error('Outline errors require the registered camera')
  return state
}

export function restore(query, catalog) {
  const params=new URLSearchParams(query)
  const state=readView(params)
  const rows=catalog.filter(r=>!params.has('subject')||r.subject===params.get('subject'))
  const find=k=>rows.find(r=>r.key===params.get(k))
  if(params.has('a')||params.has('b')){
    const missing=['a','b'].filter(k=>!find(k))
    if(missing.length)throw Error('Missing requested build '+missing.map(k=>k.toUpperCase()+' '+(params.get(k)||'(no key)')).join(', ')+'. Restore the exact local record.')
    const a=find('a'),b=find('b')
    if(a.subject!==b.subject||a.calibration!==b.calibration&&(!a.registration||a.registration!==b.registration)) throw Error('Incompatible calibrations')
    state.a=find('a').key
    state.b=find('b').key
  }else{
    Object.assign(state,defaultPair(rows))
  }
  return state
}
export function serialize(state){
  const params=new URLSearchParams(Object.entries(state).filter(([k,v])=>v!==initial[k]))
  params.sort()
  return '?'+params
}
export function viewport(s,frame,w,h){
  const [height,width]=frame.shape
  const factor=Math.min(w/width,h/height)*s.z
  const left=w/2-(.5+s.x)*width*factor, top=h/2-(.5+s.y)*height*factor
  const {scale,offset,center,inverse_distance:k}=frame.camera
  if(k!=null&&(!Number.isFinite(k)||k<0||!center||center.length!==2||!center.every(Number.isFinite)))
    throw Error('Invalid focal distance or image centre')
  const axis=k?center:offset
  const span=w/factor/scale
  const x=(left+(axis[0]+.5)*factor)/w
  const y=(top+(axis[1]+.5)*factor)/h
  const lens=k?[(axis[0]-offset[0])/scale,(offset[1]-axis[1])/scale,1/k]:null
  return {left,top,width:width*factor,height:height*factor,
    frustum:[-x*span,(1-x)*span,y*span*h/w,(y-1)*span*h/w],lens}
}

// A change of fit membership or resolution is comparable only if the
// actual registered observations and score definitions are identical.
export function matched(a,b){
  if(a.subject!==b.subject||a.registration!==b.registration||a.span!==b.span||
     a.units!==b.units||a.frames.length!==b.frames.length||a.outlineOnly!==b.outlineOnly)return false
  if(a.calibration!==b.calibration&&!(a.absolute&&b.absolute))return false
  return a.frames.every((f,i)=>{
    const g=b.frames[i]
    const left=a.stats.views[f.name],right=b.stats.views[g.name]
    return ['name','shape','camera','images','depth','normal','mask','foreground'].every(k=>
      JSON.stringify(f[k])===JSON.stringify(g[k]))&&left.depth?.tolerance===right.depth?.tolerance&&
      left.angle?.tolerance===right.angle?.tolerance
  })
}
