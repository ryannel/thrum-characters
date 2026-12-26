"""Arrival and a stand-alone change of action. All timing lives here, outside the PSD."""
from math import sin,cos,pi,sqrt
import numpy as np
from foundation import smooth,norm
from kinematics import bind,leg,arm,distribute,transforms,restpose,rx,ry,rz,between
from body.motion import curve

PERFORM='Arrival'
REPLACE='Signal'
LENGTHS={PERFORM:420,REPLACE:162}
def path(f,*pairs):
    return curve(np.clip(f,pairs[0][0],pairs[-1][0]),*pairs)

def stride(f):
    """World footfalls with alternating finite stance intervals, including start and stop."""
    j=bind()[:,:3,3]
    Sole=j[62,1]
    toes=[]
    contacts=(((96,130,0.,.345),(160,192,.345,1.165)),((128,162,0.,.76),(190,222,.76,1.165)))
    for i,steps in enumerate(contacts):
        x,z,dy,tilt=.127,0.,0.,0.
        for start,end,a,b in steps:
            u=np.clip((f-start)/(end-start),0.,1.)
            z+=(b-a)*smooth(0,1,u)
            x-=((.036 if i==0 else .03) if a==0 else (-.016 if i==1 else 0.))*smooth(0,1,u)
            dy+=(.082 if b-a>.5 else .064)*sin(pi*u)**2
            tilt+=(11 if b-a>.5 else 7)*sin(2*pi*u)*sin(pi*u)**2
        toes.append((np.array([(-1)**i*x,Sole+dy-(.002096 if i==0 else .001378),z]),rx(tilt)))
    return toes

def frame(name,f):
    """Return world skin matrices. Speech and eye rotations are composed separately."""
    j=bind()[:,:3,3]
    L=restpose()
    a=norm(j[61]-j[60])
    b=norm(j[62]-j[61])
    legs=stride(f if name==PERFORM else 0)
    if name==PERFORM:
        u=smooth(7,87,f)
        thigh=path(f,(0,85),(9,85),(26,78),(45,51),(68,11),(86,5),(100,7))
        calf=path(f,(0,-7),(9,-7),(22,-10),(34,-19),(48,-17),(70,-6),(86,-4),(100,-7))
        pitch=path(f,(0,1),(8,1),(33,16),(55,10),(80,0),(110,2),(204,2),(231,0))
        chest=path(f,(0,8),(8,8),(33,36),(53,24),(78,-1.5),(95,4),(198,4),(222,.4),(303,3),(370,.2),(420,1.0))
        head=path(f,(0,5),(11,6),(31,16),(61,4),(88,-1),(119,3),(170,2),(220,-2),
                  (245,.8),(268,3.8),(291,-1.7),(321,1.8),(343,-2.1),(363,.9),(393,-2),(420,.2))
        look=path(f,(0,-11),(17,-9),(57,-3),(83,3),(155,6),(186,-5),(218,1),(271,-2),(336,3),(387,-4),(420,-1))
        x=path(f,(0,0.),(74,0.),(89,-.026),(112,-.047),(145,.031),(175,-.033),(207,.04),(235,.009),(304,-.011),(375,-.019),(420,-.012))
        z0=-a*sin(np.deg2rad(thigh))-b*sin(np.deg2rad(calf))
        y0=j[62,1]+a*cos(np.deg2rad(thigh))+b*cos(np.deg2rad(calf))-.00085
        z1=path(f,(75,-.004),(92,.0),(114,.131),(130,.326),(162,.753),(192,1.085),(224,1.165),(250,1.159),(316,1.177),(380,1.161))
        phase=pi*(f-96)/32
        walking=smooth(84,120,f)*smooth(218,175,f)
        z=(1-smooth(60,90,f))*z0+smooth(60,90,f)*z1
        height=j[62,1]+a+b-.006-.031*walking+.013*walking*sin(phase)**2
        height-=.004*smooth(199,226,f)+.0015*sin(f*.051)
        h=y0+(height-y0)*smooth(75,97,f)
        roll=1.6*walking*sin(phase)+1.4*smooth(260,370,f)
        hip_yaw=-4.5*walking*cos(phase)
        twist=5*walking*cos(phase)+2.5*smooth(230,325,f)
        sway=path(f,(0,1.5),(65,-1.8),(102,.8),(206,0),(272,-2.6),(351,1.8),(407,-4.8))
        for base,s in ((0,1),(32,-1)):
            swing=path(f,(0,23),(9,23),(37,55),(69,-5),(87,1),(222,2),(274,7),(359,1),(420,3))
            swing+=s*(14*walking*cos(phase-.22)+1.6*cos(f*.063))
            flex=path(f,(0,35),(22,32),(47,22),(82,17),(110,24),(202,23),(237,19),(338,22),(400,15))
            abd=path(f,(0,24),(22,29),(46,25),(81,13.8),(102,14),(215,14),(265,12.8),(350,14))
            arm(L,base,abd+4,swing,flex+s*6*walking*sin(phase),path(f,(0,40),(38,51),(83,7),(129,0),(240,6)),.18-.08*sin(f*.05),
                2.+2.5*sin(f*.038+s)*walking,2+1.6*s*sin(.06*f))
    elif name==REPLACE:
        # A separate, asymmetric gesture with no dependency on the arrival action.
        cue=path(f,(0,0),(21,0),(61,1),(81,.93),(100,1),(148,0),(162,0))
        dip=path(f,(0,0),(13,0),(40,1),(68,.23),(106,.76),(140,0),(162,0))
        z=-.025-.106*dip
        h=j[62,1]+a+b-.012-.077*dip
        x=path(f,(0,0),(40,.043),(80,.021),(122,-.031),(162,0))
        pitch=2+7*dip
        chest=2+10*dip
        head=3+6*dip-7*cue
        look=path(f,(0,4),(32,-15),(59,-24),(100,-18),(153,6))
        hip_yaw=-3.5*cue
        twist=-11*cue
        roll=2.1*cue
        sway=-4*cue
        arm(L,0,19+4*dip,4-12*cue,21+6*dip,10+22*dip,.23+.14*dip,1,1)
        arm(L,32,18+27*cue,4+35*cue,17+69*cue,3+cue*(35+23*sin(f*.16)),
            .21*(1-cue)+.035,2+10*cue,1+6*cue,5*cue*sin(f*.16))
    else: raise KeyError(name)
    L[0]=ry(hip_yaw)@rx(pitch)@rz(roll)
    spine=ry(twist)@rx(chest)@rz(-.46*roll)
    neck=ry(look)@rx(head)@rz(sway)
    R=L[0]
    for k,t in enumerate((.32,.66,1.),1):
        next_R=between(L[0],spine,t)
        L[k]=R.T@next_R
        R=next_R
    L[4]=L[5]=between(np.eye(3),spine.T@neck,.5)
    hip=np.array([x,h,z])-L[0]@((j[60]+j[56])*.5-j[0])
    # Cap pelvis elevation by the true leg reach. Smooth the minimum over a
    # short distance so knee speed remains finite at stance transitions.
    for i,(ankle,sole) in enumerate(legs):
        d=L[0]@(j[60-i*4]-j[0])
        reach=ankle[1]-d[1]+sqrt((a+b-.002)**2-(x+d[0]-ankle[0])**2-(z+d[2]-ankle[2])**2)
        hip[1]=min(hip[1],reach)-max(.007-abs(hip[1]-reach),0)**2/.028
    for i,(ankle,sole) in enumerate(legs):
        leg(L,i*32,hip,ankle,sole)
    return transforms(distribute(L),hip)

def clips():
    return {name:np.stack([frame(name,i) for i in range(end+1)]) for name,end in LENGTHS.items()}
