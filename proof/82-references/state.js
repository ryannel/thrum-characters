export const regions=['Fit','Face','Cheek','Torso','Waist','Hand','Other hand','Feet']
export const clamp=(n,a,b)=>Math.max(a,Math.min(b,n))
export const defaults={region:'Fit',u:'Front',v:'Front',l:'colour',r:'colour',x:0,y:0,z:1,X:0,Y:0,Z:1}
export function parse(query){
  const q=new URLSearchParams(query), s={...defaults}
  for(const [k,v] of q){
    if(['x','y','X','Y','z','Z','mx','my'].includes(k)){
      const n=Number(v),zoom=k.toLowerCase()==='z'
      if(!v||!Number.isFinite(n)||(zoom?(n<.05||n>250):Math.abs(n)>20000))throw Error('Invalid coordinate '+k)
      s[k]=n
    }else if(['a','b','person','u','v','region','l','r','on','note','cause','study','native','free'].includes(k))s[k]=v.slice(0,220)
  }
  if(!regions.includes(s.region)||[s.a,s.b].some(k=>k!==undefined&&!/^[a-f0-9]{64}$/.test(k))||
    (s.a===undefined)!==(s.b===undefined))throw Error('Invalid reference key or region')
  if((s.mx!=null)!=(s.my!=null)||(s.mx!=null&&!['a','b'].includes(s.on)))throw Error('Incomplete mark')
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
      Waist:[0,.4,.24],Hand:[-.44,.53,.18],'Other hand':[.44,.53,.18],Feet:[0,.935,.155]})[region]||[0,.5,1.08]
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
