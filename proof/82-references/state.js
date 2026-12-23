// Named bookmarks expand once. Copy link always serialises every full digest.
const development = [
  "2b7f55e07ae73c67b333b9ad75b8817ff8621a42d977e0fbd3007c4b63a076f4",
  "2162fdbcd05b8bf45897cd2746cb62c4c591ad3c2b1c022aa7d1b5a85a99e233",
  "a7814a214b2f889cf538a171663d152e06080af01fe497ea819a86e2f01b6163",
  "3cab4abc01eb286f948e31430f71f83a675cbae291f50ab03a7d4e37b3e7a882",
  "4cbaa77d123f6ff7494308f91a23b14461fe29daf0d96fefa6d0fd25884cef35"
]
const first=[
  "50f1642b8dbb4f9d2e226628c0d755b61f6f73a9bd38a9f6c25d914859ee37cf",
  "fced494debd8da8bc016bc0ab45121cb1c68d4789157a29c346d6f9c7741e502"
]
const decisions=[
  "397e5f818bc40b09ec805f6761c313f6ede512db89f443140f499050160f88d5",
  "c9919b157bd0045c73dd5cfa38a6ba1c6eda90c2e934c4b9b25d9fbf759e8ff6"
]
export const groups={approved:[...development,...decisions].join('.'),development:development.join('.'),first:first.join('.')}
export const chapters={start:'Start here',clothing:'Clothing',identity:'Identity',cameras:'Cameras and pose',fields:'Depth and normals',texture:'Skin and close-ups',budget:'Cost',holdouts:'Holdouts',all:'All findings'}
// The original gallery and the later men's comparison share the server.
// A missing revision must never resolve to the original under a different label.
export function editionIndex(row,edition){
  const active=edition==='briefs',entry={}
  for(const [role,data] of Object.entries(row)){
    if(active===role.startsWith('v2-'))entry[active?role.slice(3):role]=data
  }
  for(const role of ['contour','survey-approved']){
    for(const prefix of ['v1-','v2-']){
      const data=row[prefix==='v1-'?role:prefix+role]
      if(data)entry[prefix+role]=data
    }
  }
  return entry
}
export function pairedDecision(set){
  if(first.includes(set))return decisions[first.indexOf(set)]
  if(decisions.includes(set))return first[decisions.indexOf(set)]
}
export const regions=['Fit','Face','Cheek','Torso','Neckline','Waist','Hips','Hand','Other hand','Feet']
export function footStudy(report,count){
  if(!report.ground||![5,6].includes(count))return null
  const study=report.ground.options?.[count],trials=study?.models
  const base=report.shortlist?.trials?.[count]?.fits?.head?.build
  const steps=study?.sole?.results
  if(!base||trials?.original?.token!==base||study.sole?.source!==trials.toes?.token||
    !steps?.[count]||steps[count].changed.length||steps[count].locks!==count||
    [0,2,count].some(k=>!steps[k]?.alias))throw Error('Mismatched foot study')
  const variants=['original','fine','toes','tips']
  const scores=variants.map(k=>{
    const row=trials[k]
    if(!row?.alias||row.anchor!==base||row.views.length!==4||row.shifted.length!==4||
       row.feet.length!==3||!row.feet.every(x=>Number.isFinite(x)&&x>=0&&x<=100)||
       !row.shifted.every(x=>Number.isFinite(x)&&x>=0&&x<=1))throw Error('Invalid regional score')
    return {name:k,rates:row.feet.map(x=>x/100),adjusted:row.shifted.reduce((a,b)=>a+b)/4}
  })
  return {scores,steps,trials,failed:study.taper?.results,parallel:study.cameras['0.0'].test[0],
    lens:study.cameras[String(report.ground.amount)].test[0]}
}
export const openings={
  v:{label:'V neckline',min:23,max:35,initial:31,region:'Neckline'},
  hip:{label:'Hip sides',min:40,max:49,initial:44,region:'Hips'}
}
export const clamp=(n,a,b)=>Math.max(a,Math.min(b,n))
export const lockCounts={three:3,four:4,five:5,seven:7,ten:10,axis:10,offset:5,pair:4}
export function lockStep(study,choice,position){
  const c=study.cases[choice],n=lockCounts[choice]
  if(!n||c?.trial.name!==choice||c.scores.length!==n||c.proof.cameras!==n||
     c.proof.steps.length!==n||!c.proof.closed.closed||
     c.trial.builds.length!==n||position<1||position>n||!Number.isInteger(position))
    throw Error('Incomplete locked sequence')
  const i=position-1,here=c.scores[i],earlier=c.scores[Math.max(0,i-1)],proof=c.proof.steps[i]
  if(!c.scores.every((v,k)=>v.build===c.trial.builds[k]&&v.build===c.proof.steps[k].build&&
       v.components===1&&c.proof.steps[k].stable===c.proof.steps[k].before)||
     proof.area<=0||proof.area>c.proof.steps.at(-1).area||here.incoming[0]>(here.ceiling??1)+1e-6)
    throw Error('Unverified stage')
  return {here,earlier,proof,share:proof.area/c.proof.steps.at(-1).area,final:c.scores.at(-1)}
}
export const defaults={region:'Fit',u:'Front',v:'Front',l:'colour',r:'colour',x:0,y:0,z:1,X:0,Y:0,Z:1}
export function parse(query){
  const q=new URLSearchParams(query), s={...defaults}
  for(const [k,v] of q){
    if(['x','y','X','Y','z','Z','mx','my'].includes(k)){
      const n=Number(v),zoom=k.toLowerCase()==='z'
      if(!v||!Number.isFinite(n)||(zoom?(n<.05||n>250):Math.abs(n)>20000))throw Error('Invalid coordinate '+k)
      s[k]=n
    }else if(k==='keepA'||k==='keepB'){
      if(!/^\d{1,4}$/.test(v)||Number(v)>1023)throw Error('Invalid body camera subset')
      s[k]=Number(v)
    }else if(k==='chooseA'||k==='chooseB'){
      if(!/^\d{1,3}$/.test(v)||Number(v)>255)throw Error('Invalid camera subset')
      s[k]=Number(v)
    }else if(k==='opening'){
      if(!Object.hasOwn(openings,v))throw Error('Unknown opening')
      s.opening=v
    }else if(k==='drop'||k==='dropB'){
      if(!/^\d{2}$/.test(v))throw Error('Invalid opening position')
      s[k]=Number(v)
    }else if(k==='follow'){
      if(v!=='1')throw Error('Invalid joint tracking')
      s.follow=1
    }else if(k==='geometry'){
      if(!/^[a-f0-9]{64}$/.test(v))throw Error('Invalid geometry index')
      s.geometry=v
    }else if(k==='poses'){
      if(!/^[a-f0-9]{64}$/.test(v))throw Error('Invalid pose set')
      s.poses=v
    }else if(k==='faces'){
      if(!/^[a-f0-9]{64}$/.test(v))throw Error('Invalid face measurements')
      s.faces=v
    }else if(k==='orbit'){
      if(!/^[a-f0-9]{64}$/.test(v))throw Error('Invalid orbit report')
      s.orbit=v
    }else if(k==='step'){
      if(!/^(?:[1-9]|10)$/.test(v))throw Error('Invalid orbit step')
      s.step=Number(v)
    }else if(k==='lock'){
      if(!Object.hasOwn(lockCounts,v))throw Error('Unknown locked sequence')
      s.lock=v
    }else if(k==='shot'){
      if(!/^(?:[1-9]|10)$/.test(v))throw Error('Invalid lock step')
      s.shot=Number(v)
    }else if(k==='fitCount'){
      if(!['4','5','6','10'].includes(v))throw Error('Unknown camera count')
      s.fitCount=Number(v)
    }else if(k==='window'){
      if(!['body','face','hands','feet'].includes(v))throw Error('Unknown score region')
      s.window=v
    }else if(k==='looks'){
      if(!/^[a-f0-9]{64}$/.test(v))throw Error('Invalid wardrobe key')
      s.looks=v
    }else if(k==='batch'){
      if(v!=='current'&&!Object.hasOwn(groups,v)&&!/^[a-f0-9]{64}(\.[a-f0-9]{64}){0,6}$/.test(v))throw Error('Invalid set list')
      s.batch=Object.hasOwn(groups,v)?groups[v]:v
    }else if(k==='maps'){
      if(!/^[a-f0-9]{64}(\.[a-f0-9]{64}){0,6}$/.test(v))throw Error('Invalid coverage map list')
      s.maps=v
    }else if(k==='edition'){
      if(v!=='briefs')throw Error('Unknown reference edition')
      s.edition=v
    }else if(k==='chapter'){
      if(!Object.hasOwn(chapters,v))throw Error('Unknown evidence chapter')
      s.chapter=v
    }else if(k==='prompts'){
      if(v!=='1')throw Error('Invalid prompt display')
      s.prompts=v
    }else if(['a','b','person','u','v','region','l','r','on','note','cause','study','native','free','areas','set','tab','evidence','guide'].includes(k))s[k]=v.slice(0,220)
  }
  if(!regions.includes(s.region)||[s.a,s.b,s.set].some(k=>k!==undefined&&!/^[a-f0-9]{64}$/.test(k))||
    (s.a===undefined)!==(s.b===undefined))throw Error('Invalid reference key or region')
  if((s.mx!=null)!=(s.my!=null)||(s.mx!=null&&!['a','b'].includes(s.on)))throw Error('Incomplete mark')
  if(s.poses&&(!s.a||s.set||s.study||s.orbit||s.looks||s.batch||s.person!=='orla'))throw Error('Choose a pair of capture poses')
  if(s.geometry&&(!s.a||s.set||s.study||s.orbit||s.faces||s.poses||s.looks||s.batch||s.person!=='orla'))throw Error('Choose geometry from the same photograph')
  if(s.faces&&(!s.a||s.set||s.study||s.poses||s.orbit||s.looks||s.batch||s.person!=='orla'))throw Error('Choose two matching face records')
  if((s.step||s.fitCount||s.window||s.lock||s.shot)&&!s.orbit)throw Error('Choose an orbit report')
  if(s.shot&&(!s.lock||s.shot>lockCounts[s.lock]))throw Error('Missing capture in sequence')
  if(s.orbit&&[...q.keys()].some(k=>!['orbit','step','fitCount','window','lock','shot'].includes(k)))throw Error('Conflicting orbit views')
  if(s.looks&&(s.batch||s.set||s.a||s.study||s.on||s.tab&&!['faces','fit','changes','neck'].includes(s.tab)))throw Error('Invalid wardrobe view')
  if(s.batch&&(s.set||s.a||s.study||s.on))throw Error('Conflicting review modes')
  if(s.maps&&(!s.batch||!['surface','shift'].includes(s.tab)))throw Error('Coverage maps need a matching gallery')
  if(s.opening){
    const p=openings[s.opening]
    s.drop??=p.initial
    if([s.drop,s.dropB].some(n=>n!=null&&(n<p.min||n>p.max)))throw Error('Opening outside the measurement range')
  }else if(s.drop!=null||s.dropB!=null)throw Error('Choose an opening')
  return s
}
export function geometryKeys(index,source,a,b){
  if(!index)return [...new Set([a,b])]
  const keys=index.methods
  if(index.schema!==1||!source||index.source!==source||!Array.isArray(keys)||keys.length>8||
    !keys.includes(a)||!keys.includes(b)||keys.length!==new Set(keys).size||
    !keys.every(key=>typeof key==='string'&&/^[a-f0-9]{64}$/.test(key)))throw Error('Invalid geometry comparison')
  return keys
}
// A shortcut only opens the index. The address copied for review pins both
// selected records, the menu, channels and exact camera, like other studies.
export function photoQuery(query,menu) {
  const q=new URLSearchParams(query)
  const id=q.get('fields')
  if(!id)return query
  const key=menu?.methods?.[0]
  if(!/^[a-f0-9]{64}$/.test(id)||!key||
    [...q.keys()].some(k=>!['fields','region','l','r','native','x','y','z','X','Y','Z','on','mx','my'].includes(k)))
    throw Error('Use a saved photo comparison or an exact review link')
  geometryKeys(menu,menu.source,key,key)
  q.delete('fields')
  for(const [k,v] of Object.entries({a:key,b:key,geometry:id,person:'orla'}))q.set(k,v)
  if(!q.has('l'))q.set('l','normal')
  if(!q.has('r'))q.set('r','depth')
  return '?'+q
}

export function photoValue(bytes,offset=0){
  if(!(bytes instanceof Uint8Array)||!Number.isInteger(offset)||offset<0||offset+9>bytes.length)
    throw Error('Invalid map sample')
  const view=new DataView(bytes.buffer,bytes.byteOffset+offset,9)
  const rgb=[0,2,4].map(k=>view.getUint16(k,true))
  const z=view.getUint16(6,true)
  if(!z&&rgb.every(x=>x===0))return null
  if(!z||rgb.some(x=>x===0))throw Error('Different normal and depth outlines')
  const v=rgb.map(k=>k-32768),d=Math.hypot(...v)
  if(Math.abs(d-32767)>1)throw Error('Invalid direction')
  return {normal:v.map(x=>x/d),mm:(z-32768)*250/32767,leading:view.getUint8(8)}
}

export function decodeSamples(tile) {
  return unpackTile(tile,9,photoValue)
}

export function decodeSlopes(tile) {
  return unpackTile(tile,8,(bytes,offset)=>{
    const view=new DataView(bytes.buffer,bytes.byteOffset+offset,8)
    const rgb=[0,2,4].map(k=>view.getUint16(k,true))
    const angle=view.getUint16(6,true)
    if(rgb.every(t=>t===0)){
      if(angle===0)return null
      if(angle===65535)return {slope:null,degrees:null}
    }
    const v=rgb.map(t=>t-32768),d=Math.hypot(...v)
    if(angle>18000||rgb.some(t=>t===0)||Math.abs(d-32767)>1)throw Error('Invalid depth slope')
    return {slope:v.map(t=>t/d),degrees:angle/100}
  })
}

async function unpackTile(tile,stride,decode) {
  const {width:w,height:h,bytes}=tile
  if(![w,h].every(n=>Number.isInteger(n)&&n>=1&&n<=256)||typeof bytes!=='string'||bytes.length>810000)
    throw Error('Invalid numerical tile')
  const blob=new Blob([Uint8Array.from(atob(bytes),c=>c.charCodeAt(0))])
  const data=blob.stream().pipeThrough(new DecompressionStream('deflate')).getReader()
  const out=new Uint8Array(w*h*stride)
  let written=0
  try{
    while(true){
      const {value,done}=await data.read()
      if(done)break
      if(written+value.length>out.length)throw Error('Numerical tile exceeds its bounds')
      out.set(value,written)
      written+=value.length
    }
  }finally{await data.cancel()}
  if(written!==out.length)throw Error('Incomplete numerical tile')
  return (x,y)=>{
    if(!Number.isInteger(x)||!Number.isInteger(y)||x<0||x>=w||y<0||y>=h)
      throw Error('Choose a pixel in the loaded tile')
    return decode(out,stride*(y*w+x))
  }
}

export function paintBodySources(out,packed,mask){
  if(packed.length!==out.length||out.length%4||!Number.isInteger(mask)||mask<0||mask>1023)
    throw Error('Invalid source mask')
  const palette=[[18,18,18],[82,86,100],[238,166,59],[44,197,158],[59,116,218],[221,88,153]]
  for(let i=0;i<out.length;i+=4){
    const code=packed[i+2],keep=(packed[i]|(packed[i+1]<<8))&mask
    const index=!code?0:code===2?(keep?5:4):!keep?1:keep&(keep-1)?3:2
    const c=palette[index]
    out[i]=c[0];out[i+1]=c[1];out[i+2]=c[2];out[i+3]=255
  }
}
export function faceComparison(report,rows,keys){
  const {order,samples,signed}=report
  const fields=['nose','cheeks','left','right','forehead']
  const invalid=()=>{throw Error('Face measurement does not match the selected source')}
  if(!Array.isArray(order)||order.length<2||new Set(order).size!==order.length||
     order[0]!==signed||!samples||keys.length!==2||rows.length!==2||
     keys.every(k=>k===signed))invalid()
  for(const key of order){
    const r=samples[key]
    if(!/^[a-f0-9]{64}$/.test(key)||typeof r?.label!=='string'||
       !/^[a-f0-9]{64}\.png$/.test(r.source)||!Array.isArray(r.boxes)||r.boxes.length!==4||
       !r.boxes.every(b=>Array.isArray(b)&&b.length===4&&b.every(Number.isFinite)&&b[2]>0&&b[3]>0)||
       fields.some(f=>!Number.isFinite(r.values?.[f])))invalid()
  }
  for(const [i,key] of keys.entries()){
    const r=rows[i]
    if(!order.includes(key)||samples[key].source!==r.frames?.Front?.images?.colour||
       (key===signed?r.role!=='signed-design':r.scanFront?.signed!==signed||
        r.scanFront.shot+'.png'!==samples[key].source||r.scanFront.comparison?.label!==samples[key].label))invalid()
  }
  return report
}
export function url(s){
  const q=new URLSearchParams()
  for(const [k,v] of Object.entries(s))if(v!=null&&v!==defaults[k]&&v!=='')q.set(k,v)
  q.sort()
  return '?'+q
}
// Preserve the submitted strings, including whitespace and picture tokens.
// Gold indicates sentences absent in the other prompt, independent of order.
export function comparePrompts(a,b){
  const sentences=text=>text.split(/(?<=[.!?])(?=\s)/u)
  const parts=[sentences(a),sentences(b)]
  return parts.map((lines,i)=>{
    const other=new Set(parts[1-i].map(t=>t.trim()))
    return lines.map(text=>({text,changed:!other.has(text.trim())}))
  })
}
// Compare the two selected photos, even when neither is the original baseline.
// The blue percentage is a relative area change. Colour is a share of the window.
export function rearComparison(a,b){
  if(!a?.rearRead||!b?.rearRead)return ''
  const share=n=>(100*n).toFixed(2)+'%'
  const label=f=>share(f.rearRead.clear[10])
  const upper=f=>share(f.rearRead.upper)
  if(a.job===b.job)return 'Candidate colour '+label(b)+' · Upper window '+upper(b)+' · Top fade '+b.rearRead.fade+' px'
  const area=(b.posterior.area/a.posterior.area-1)*100
  const change=(area<0?'−':area>0?'+':'')+Math.abs(area).toFixed(1)+'%'
  return 'B vs A · Blue area '+change+' · Candidate colour '+label(a)+' → '+label(b)+' · Upper window '+upper(a)+' → '+upper(b)
}
// Full-frame predictions cover the face, hands and feet. The close map
// on an individual full-body photo only measures a torso rectangle.
export function regionChannel(frame,region,channel){
  if(frame.window||!frame.joints||['Torso','Neckline','Waist','Hips'].includes(region))return channel
  const full={nearDepth:'depth',nearNormal:'normal',nearBend:'bend',nearSlope:'slope'}[channel]
  return full&&frame.images[full]?full:channel
}
export function jointWindow(frame,region){
  const j=frame.joints
  if(j?.length!==63)return null
  const [start,end]=({Hand:[21,42],'Other hand':[42,63],Feet:[13,21]})[region]||[]
  if(start==null)return null
  const pts=j.slice(start,end).filter(([x,y,c])=>c>=.45&&x>=0&&y>=0&&x<frame.size[0]&&y<frame.size[1])
  if(pts.length<.6*(end-start))return null
  const bounds=[0,1].map(i=>{
    const values=pts.map(p=>p[i]),a=Math.min(...values),b=Math.max(...values)
    return [(a+b)/2,b-a]
  })
  const span=Math.max(...bounds.map(p=>p[1]))
  if(span<.018*frame.size[1]||span>.44*frame.size[1])return null
  return [bounds[0][0],bounds[1][0],Math.max(span*1.52,frame.size[1]*.135)]
}
export function focus(frame,region,kind,follow=false){
  const [x,y,w,h]=frame.box,mid=x+w/2
  if(kind==='body'&&frame.poseTargets?.[region])return frame.poseTargets[region]
  if(follow&&kind==='body'){
    const box=jointWindow(frame,region)
    if(box)return box
  }
  if(frame.study?.view==='sheet'&&region==='Fit')return [mid,y+h/2,Math.max(h,w)*1.02]
  if(frame.focusEyes&&['Face','Cheek'].includes(region)){
    const [a,b,p]=frame.focusEyes
    return region==='Face'?[a,b+.05*p,p*3.95]:[a+.59*p,b+.39*p,p*.84]
  }
  if(frame.face&&['Face','Cheek'].includes(region)){
    const {eyes:[a,b],pupil:p}=frame.face
    return region==='Face'?[a,b+.05*p,p*3.95]:[a+(frame.reflected?-.59:.59)*p,b+.39*p,p*.84]
  }
  if(kind==='body'){
    const [dx,t,span]=({Face:[0,.075,.19],Cheek:[0,.09,.07],Torso:[0,.285,.34],
      Neckline:[0,.265,.225],Waist:[0,.4,.24],Hips:[0,.49,.28],Hand:[-.44,.53,.18],'Other hand':[.44,.53,.18],Feet:[0,.935,.155]})[region]||[0,.5,1.08]
    return [mid+w*dx,y+t*h,h*span]
  }
  return [mid,y+h/2,Math.max(h,w)*1.06]
}
export function viewport(s,i,f,kind,w,h,ratio){
  const [cx,cy,span]=focus(f,s.region,kind,s.follow)
  const [x,y,z]=i?[s.X,s.Y,s.Z]:[s.x,s.y,s.z]
  const scale=(s.native?1/ratio:Math.min(w,h)/span)*z
  const sx=f.reflected?-scale:scale
  return {scale,sx,left:w/2-cx*sx-x*span*scale,top:h/2-(cy+y*span)*scale,span}
}
export function conflictQuery(person,survey,region){
  const {pair,triangle}=survey.probes.relaxed.examples[region]
  const colour=survey.inputs.colour
  const state={a:colour,b:colour,person,native:'1',free:'1',on:'a',
    mx:pair[0].pixel[0],my:pair[0].pixel[1],
    note:'Candidate colour on A projects to blue on B. Both samples are centred.',
    cause:'Check occlusion, garment drift and camera alignment. Rough triangle '+triangle+' in '+survey.inputs.relaxed+'.'}
  for(const [i,p] of pair.entries()){
    const [cx,cy,span]=focus({box:survey.boxes[p.angle]},'Fit','body')
    state[i?'v':'u']=p.angle
    state[i?'X':'x']=(p.pixel[0]+.5-cx)/span
    state[i?'Y':'y']=(p.pixel[1]+.5-cy)/span
  }
  return state
}

// Pixel centres selected by the same half-open intervals as coverage_study.py.
export function coverageBoxes([x,y,w,h]){
  const mid=x+w/2
  const box=(lo,hi,a,b)=>{
    const y0=Math.ceil(y+h*a)
    const y1=Math.ceil(y+h*b)
    const left=lo===0?[[Math.floor(mid-hi*h)+1,Math.ceil(mid+hi*h)]]:
      [[Math.floor(mid-hi*h)+1,Math.floor(mid-lo*h)+1],[Math.ceil(mid+lo*h),Math.ceil(mid+hi*h)]]
    return left.map(([x0,x1])=>[x0,y0,x1-x0,y1-y0])
  }
  return {Neckline:box(0,.02,.23,.30),Hips:box(.055,.111,.43,.535),Waist:box(0,.08,.43,.49)}
}
export function countCoverage(bytes){
  let visible=0,total=0
  for(let i=0;i<bytes.length;i+=4){
    const [r,g,b,a]=[bytes[i],bytes[i+1],bytes[i+2],bytes[i+3]]
    if(a===0||r===255&&g===255&&b===255)continue
    total++
    if(r>b+5&&r>=g-6)visible++
  }
  return {visible,total}
}

// A marked point in a registered comparison is a sample on a derived grid.
// Return to the two original cameras. Never imply subpixel correspondence.
export function patchQuery(person,patch,angle,point=[92,92]){
  const item=patch.scores[angle]
  const state={a:patch.head,b:patch.head,person,native:'1',free:'1',on:'a',
    note:'Approximate cheek correspondence from front to '+angle+'. Both samples are centred.',
    cause:'Check the original creases and light. Affine fit residual '+item.landmarkResidualPx+' px. Registration cannot certify pores.'}
  item.pair.forEach((v,i)=>{
    const {box,transform}=v
    const [dx,dy]=i?item.oblique.offset:[0,0]
    const [x,y]=transform.map(([a,b,c])=>Math.round(a*(point[0]+patch.trim+dx)+b*(point[1]+patch.trim+dy)+c))
    const [cx,cy,span]=focus({box},'Fit','face')
    if(!i){state.mx=x;state.my=y}
    state[i?'v':'u']=v.angle
    state[i?'X':'x']=(x+.5-cx)/span
    state[i?'Y':'y']=(y+.5-cy)/span
  })
  return state
}

export function bodySampleQuery(person,data,region){
  const pair=data.windows[region].pair
  const state={a:data.source,b:data.source,person,native:'1',free:'1',on:'a',
    mx:pair[0].pixel[0],my:pair[0].pixel[1],
    note:region+' · centre of the primary and reprojected body patch.',
    cause:'Check occlusion and illumination. Correspondence uses the rough six-view mesh '+data.mesh+'.'}
  for(const [i,p] of pair.entries()){
    const [cx,cy,span]=focus({box:data.boxes[p.angle]},'Fit','body')
    state[i?'v':'u']=p.angle
    state[i?'X':'x']=(p.pixel[0]+.5-cx)/span
    state[i?'Y':'y']=(p.pixel[1]+.5-cy)/span
  }
  return state
}
// A projected colour patch is resampled into the first camera. Show the
// actual native centre in each photograph, before the resampling.
export function nativeSampleQuery(person,sample,site,report){
  if(report.name!==person||sample.views.length!==2)throw Error('Different sample subject or pair')
  const pair=sample.views.map((angle,i)=>{
    const f=report.frames[angle],pixel=sample.pixels[i]
    if(!f||f.job!==sample.jobs[i]||f.source!==sample.files[i]||
        pixel.length!==2||pixel.some((p,k)=>!Number.isInteger(p)||p<0||p>=f.size[k]))throw Error('Wrong photograph or pixel for '+angle)
    return {angle,pixel}
  })
  const boxes=Object.fromEntries(pair.map(p=>[p.angle,report.frames[p.angle].box]))
  const q=bodySampleQuery(person,{boxes,source:sample.display,mesh:sample.fit,windows:{[site]:{pair}}},site)
  q.note=site+' target · each source pixel is centred. Check the surrounding features.'
  q.cause='Projected with '+sample.fit+'. Camera or shape errors can put the two centres on different anatomy.'
  return q
}
export function edgeQuery(person,key,row,angle,band){
  const example=row.edges[angle].bands[band].example
  const [mx,my]=example.pixel
  const [cx,cy,span]=focus(row.frames[angle],'Fit','body')
  const x=(mx+.5-cx)/span,y=(my+.5-cy)/span
  return {person,study:'edges',a:key,b:key,u:angle,v:angle,r:'bend',native:'1',
    mx,my,x,y,X:x,Y:y,on:'a',note:angle+' · '+band+' · '+example.medianExcess.toFixed(1)+'° median excess over 11 columns.',
    cause:'Check depth and adjacent turns. A crease and a material boundary can coincide.'}
}
// Eight native cameras in orbit order, starting at Front. Red and green
// store selected surface evidence and blue-material veto bits respectively.
export const subsets={'None':0,'Main four':85,'Obliques':170,'Six rear':125,'Six front':215,'Six colour':187,'All':255}
const visibilityPalette=[
  [66,81,92],[251,184,81],[76,206,176],[229,98,141],
  [111,149,218],[105,110,124],[14,21,24]
]
export function classifyRays(good,veto,mask){
  const bits=good&mask
  if(veto&mask)return bits?3:4
  return bits?(bits&(bits-1)?2:1):0
}
export function paintRays(target,packed,mask){
  if(target.length!==packed.length||target.length%4)throw Error('Visibility grid differs')
  for(let i=0;i<packed.length;i+=4){
    const category=packed[i+2]?4+packed[i+2]:classifyRays(packed[i],packed[i+1],mask)
    const p=visibilityPalette[category]
    target[i]=p[0];target[i+1]=p[1];target[i+2]=p[2];target[i+3]=255
  }
}
export function sumRays(histogram,mask){
  const totals=[0,0,0,0,0]
  for(const [good,veto,weight] of histogram)totals[classifyRays(good,veto,mask)]+=weight
  return {supported:totals[1]+totals[2],repeated:totals[2],conflict:totals[3],covered:totals[4],none:totals[0]}
}
// Screen-space probes only. The first point is the movable tip, the other
// two share a row. A shortfall in this projected window is not a UV area.
export function openingGuide([x,y,w,h],kind,drop){
  const scale=([u,v])=>[x+w/2+u*h,y+v*h]
  const outlines=kind==='v'
    ?[[[0,drop/100],[-.05,.19],[.05,.19]]]
    :[-1,1].map(side=>[[side*.11,drop/100],[side*.04,.535],[side*.11,.535]])
  return outlines.map(points=>points.map(scale))
}
const rgbKey=([r,g,b])=>(r<<16)|(g<<8)|b
const classes=new Map(visibilityPalette.map((rgb,i)=>[rgbKey(rgb),i]))
export function scoreOpening(grid,triangles){
  const {width,height,data}=grid,counts=[0,0,0,0,0]
  let atTip=0,usableTip=0
  // Keep the half-open pixel rule when interpolation lands on a pixel centre.
  const eps=1e-8
  for(const [[x,y],[a,b],[c]] of triangles){
    for(let row=Math.max(0,Math.ceil(Math.min(y,b)-.5-eps));row<height&&row+.5<Math.max(y,b)-eps;row++){
      const t=(row+.5-y)/(b-y)
      const left=x+t*(Math.min(a,c)-x),right=x+t*(Math.max(a,c)-x)
      for(let col=Math.max(0,Math.ceil(left-.5-eps));col<width&&col+.5<right-eps;col++){
        const k=4*(row*width+col)
        const category=classes.get(data[k]<<16|data[k+1]<<8|data[k+2])
        if(category==null)throw Error('Unknown coverage colour')
        if(category>=5)continue
        counts[category]++
        if(t<1/3-eps){
          atTip++
          if(category===1||category===2)usableTip++
        }
      }
    }
  }
  const [missing,one,repeated,conflict,blue]=counts
  return {total:missing+one+repeated+conflict+blue,eligible:one+repeated,repeated,conflict,blue,missing,atTip,usableTip}
}
