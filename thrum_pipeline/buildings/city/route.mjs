// The stair centreline is shared by the viewer, geometric probe and camera renders.
import { CatmullRomCurve3, Vector3 } from 'three'

export function walkLine({w,levels,stairs,x=0,via_shop_m,side_lobby_m}){
  const route=[]
  const add=(a,b,c)=>route.push(new Vector3(x+a,c+1.566,-b))
  const right=w-.83,left=w-2.09
  const entry=via_shop_m??(w-1.033)
  add(entry,-1.72,0)
  add(entry,-.31,0)
  add(entry,.42,.12)
  if(side_lobby_m!=null){
    // Continue down the centre passage until both deep display bays are clear.
    add(entry,1.81,.12)
    add(entry,side_lobby_m-.5,.12)
    add(entry+.31,side_lobby_m-.087,.12)
    add(w-2.68,side_lobby_m,.12)
    add(right-.474,side_lobby_m,.12)
    add(right,side_lobby_m+.342,.12)
  } else if(via_shop_m!=null){
    // Cross behind the displays. The door under the stairs opens into the lobby.
    add(entry,1.04,.12)
    add(entry+.24,1.39,.12)
    add(entry+.79,1.448,.12)
    add(w-1.66,1.448,.12)
    add(w-1.12,1.63,.12)
    add(w-1.03,2.1,.12)
  }
  if(side_lobby_m==null) add(right,2.768,.12)
  for(const flight of stairs){
    const {from_m:a,to_m:b,run,rise}=flight
    const turn=4.74+run
    add(right,4.49,a)
    add(right,4.80,a+rise)
    add(right,4.74+run*.48,a+rise+(b-a-2*rise)*.24)
    add(right,turn,(a+b)*.5)
    add(right,turn+.566,(a+b)*.5)
    add(left,turn+.566,(a+b)*.5)
    add(left,turn+.245,(a+b)*.5)
    add(left,turn-.06,(a+b)*.5+rise)
    add(left,turn-run*.48,(a+b)*.5+rise+(b-a-2*rise)*.24)
    add(left,4.74,b)
    add(left,4.025,b)
    if(flight!==stairs.at(-1)) add(right,4.025,b)
  }
  add(w-3.42,4.03,levels.at(-1))
  add(w-3.42,3.126,levels.at(-1))
  add(w-3.42,1.78,levels.at(-1))
  const curve = new CatmullRomCurve3(route,false,'centripetal')
  curve.arcLengthDivisions=route.length*48
  return curve
}

export function walkPose(curve,t){
  const position=curve.getPointAt(t)
  const tangent=curve.getTangentAt(t)
  const target=position.clone().addScaledVector(tangent,1.63)
  target.y=position.y+tangent.y*.48-.045
  return {position,target}
}

// Let the browser anticipate a turn and finish looking into the top room.
// Camera positions are exactly the audited samples, only the gaze changes.
export function guidedPose(curve,t){
  const { position,target }=walkPose(curve,t)
  const length=curve.getLength()
  const forward=curve.getPointAt(Math.min(1,t+1.35/length))
  const back=curve.getPointAt(Math.max(0,t-.11/length))
  const tangent=forward.sub(back).normalize()
  const look=position.clone().addScaledVector(tangent,1.63)
  look.y=position.y+tangent.y*.48-.045
  target.lerp(look,.91)
  const weight=Math.max(0,1-(1-t)*length/1.53)
  target.lerp(position.clone().add(new Vector3(-2.44,-.43,-.58)),weight*weight*(3-2*weight))
  return { position,target }
}

// Both viewers use the same local shots. A deep window bay needs a camera
// beyond the display chair. Ordinary shops can see down the central aisle.
export function shopPose({w,via_shop_m,side_lobby_m}){
  if(side_lobby_m!=null) return [[w-3.216,2.591,1.523],[.857,5.651,1.413],64]
  if(via_shop_m!=null) return [[(w-2.46)*.5-.32,1.04,1.58],[(w-2.46)*.5+.04,6.17,1.54],62]
  return [[.98,.787,1.728],[2.67,5.6,1.545],65]
}
