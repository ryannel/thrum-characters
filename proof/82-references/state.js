export const regions=['Fit','Face','Cheek','Torso','Neckline','Waist','Hips','Hand','Other hand','Feet']
export const clamp=(n,a,b)=>Math.max(a,Math.min(b,n))
export const defaults={region:'Fit',u:'Front',v:'Front',l:'colour',r:'colour',x:0,y:0,z:1,X:0,Y:0,Z:1}
export function parse(query){
  const q=new URLSearchParams(query), s={...defaults}
  for(const [k,v] of q){
    if(['x','y','X','Y','z','Z','mx','my'].includes(k)){
      const n=Number(v),zoom=k.toLowerCase()==='z'
      if(!v||!Number.isFinite(n)||(zoom?(n<.05||n>250):Math.abs(n)>20000))throw Error('Invalid coordinate '+k)
      s[k]=n
    }else if(k==='batch'){
      if(v!=='current'&&!/^[a-f0-9]{64}(\.[a-f0-9]{64}){0,6}$/.test(v))throw Error('Invalid set list')
      s.batch=v
    }else if(['a','b','person','u','v','region','l','r','on','note','cause','study','native','free','areas','set','tab','evidence'].includes(k))s[k]=v.slice(0,220)
  }
  if(!regions.includes(s.region)||[s.a,s.b,s.set].some(k=>k!==undefined&&!/^[a-f0-9]{64}$/.test(k))||
    (s.a===undefined)!==(s.b===undefined))throw Error('Invalid reference key or region')
  if((s.mx!=null)!=(s.my!=null)||(s.mx!=null&&!['a','b'].includes(s.on)))throw Error('Incomplete mark')
  if(s.batch&&(s.set||s.a||s.study||s.on))throw Error('Conflicting review modes')
  return s
}
export function url(s){
  const q=new URLSearchParams()
  for(const [k,v] of Object.entries(s))if(v!=null&&v!==defaults[k]&&v!=='')q.set(k,v)
  q.sort()
  return '?'+q
}
export function focus(frame,region,kind){
  const [x,y,w,h]=frame.box,mid=x+w/2
  if(frame.face&&['Face','Cheek'].includes(region)){
    const {eyes:[a,b],pupil:p}=frame.face
    return region==='Face'?[a,b+.05*p,p*3.95]:[a+.59*p,b+.39*p,p*.84]
  }
  if(kind==='body'){
    const [dx,t,span]=({Face:[0,.075,.19],Cheek:[0,.09,.07],Torso:[0,.285,.34],
      Neckline:[0,.265,.225],Waist:[0,.4,.24],Hips:[0,.49,.28],Hand:[-.44,.53,.18],'Other hand':[.44,.53,.18],Feet:[0,.935,.155]})[region]||[0,.5,1.08]
    return [mid+w*dx,y+t*h,h*span]
  }
  return [mid,y+h/2,Math.max(h,w)*1.06]
}
export function viewport(s,i,f,kind,w,h,ratio){
  const [cx,cy,span]=focus(f,s.region,kind)
  const [x,y,z]=i?[s.X,s.Y,s.Z]:[s.x,s.y,s.z]
  const scale=(s.native?1/ratio:Math.min(w,h)/span)*z
  return {scale,left:w/2-(cx+x*span)*scale,top:h/2-(cy+y*span)*scale,span}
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
