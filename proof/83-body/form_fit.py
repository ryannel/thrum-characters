"""An orthographic, uniform-material mannequin from broad design proportions.

Units are signed sheet pixels, +Y down, +Z towards the front camera.
No H3 colours, map predictions, occluded test panels or garment seams enter the fit.
"""
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from scipy import sparse
from h3 import digest, write

ROOT = Path(__file__).resolve().parent
HEIGHT = 1190.  # crown to ground, excluding hair
FLOOR = 1268.
FRONT = 388.
SIDE = 406.


def rest(data):
    v=data["xyz"]
    scale = HEIGHT / np.ptp(v[:,1])
    mat = np.array([scale,-scale,scale])
    offset = np.array([0,FLOOR + v[:,1].min()*scale,-.25*scale])
    return v*mat+offset, dict(zip(data["names"],data["joints"]*mat+offset))


def run(a):
    x=np.r_[False,a,False].astype(int)
    return list(zip(np.where(np.diff(x)==1)[0],np.where(np.diff(x)==-1)[0]))


def silhouette(rgb):
    rgb = rgb.astype(float)
    fg = (np.ptp(rgb,axis=2)>28) | (rgb.mean(2)<157)
    labels, _ = ndimage.label(fg)
    return ndimage.binary_fill_holes(labels==1+np.bincount(labels.ravel())[1:].argmax())


def outline(data):
    # The tank edges adjacent to the arms are visible in colour only.
    front,side = data["front"],data["side"]
    fg,sg = silhouette(front),silhouette(side)
    tank = front[:,:,1].astype(float)-front[:,:,0] > 4
    shorts = ndimage.binary_closing(np.max(front,axis=2)<169,structure=np.ones((1,26)))
    width, forward, back = [],[],[]
    for y in range(len(fg)):
        panel = tank[y] if 385<=y<=550 else shorts[y] if 604<=y<=715 else fg[y]
        band = [(a,b) for a,b in run(panel) if a<FRONT+3 and b>FRONT-3]
        width.append((band[0][1]-band[0][0])/2 if band else np.nan)
        coords = np.where(sg[y])[0]
        forward.append(SIDE-coords.min() if len(coords) else np.nan)
        back.append(SIDE-coords.max() if len(coords) else np.nan)
    return np.array([width,forward,back]).T


def curve(y, *pairs):
    a,b = np.array(pairs).T
    return PchipInterpolator(a,b)(np.clip(y,a.min(),a.max()))


def unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)


def arm(v,joints,capture):
    """Pose mirrored arms with soft transitions at the elbow and wrist."""
    shoulder,elbow,wrist,middle,thumb = [joints["Left"+k] for k in (
        "Arm","ForeArm","Hand","HandMiddle1","HandThumb1")]
    a,b,c,d = np.array([[118,334,2],[182,503,-6],[244,652,4],[267,707,5]] if capture else
                        [[119,334,0],[151,523,-11],[169,692,12],[171,747,13]],dtype=float)
    def basis(axis,right):
        y=unit(axis)
        z=unit(np.cross(right,y))
        return np.stack([np.cross(y,z),y,z])
    x=v.copy()
    sign=np.sign(x[:,0])
    x[:,0]*=sign
    def rotation(p,q,r,s,side):
        return Rotation.from_matrix(basis(s-r,[1,0,0]).T@basis(q-p,side))
    upper=rotation(shoulder,elbow,a,b,[1,0,0])
    lower=rotation(elbow,wrist,b,c,[1,0,.7])
    hand=rotation(wrist,middle,c,d,thumb-wrist)
    def smooth(w):
        w=np.clip(w,0,1)
        return w*w*(3-2*w)
    along=(x-elbow)@unit(unit(elbow-shoulder)+unit(wrist-elbow))
    fore=(x-elbow)@unit(wrist-elbow)
    distal=(x-wrist)@unit(middle-wrist)
    joint=smooth((along+56)/112)
    palm=smooth((fore-18)/(np.linalg.norm(wrist-elbow)-2))
    # Interpolate rotations around joints instead of blending rotated
    # positions, which thins the forearm when the palm turns out.
    def turn(start,end,t):
        return Rotation.from_rotvec(t[:,None]*(end*start.inv()).as_rotvec())*start
    first=turn(upper,lower,joint)
    out=b+first.apply(x-elbow)*1.075
    last=turn(lower,hand,palm)
    centre=np.clip(fore/np.linalg.norm(wrist-elbow),0.,1.)
    anchor=elbow+centre[:,None]*(wrist-elbow)
    focus=b+centre[:,None]*(c-b)
    rel=focus+last.apply(x-anchor)*(1.06-.065*palm[:,None])
    out+=smooth((along-8)/65)[:,None]*(rel-out)
    out+=np.clip(distal,0.,160.)[:,None]*unit(d-c)*(np.linalg.norm(d-c)/np.linalg.norm(middle-wrist)-1)
    out[:,0]*=sign
    return out


def fair(v,faces,radius,steps=6):
    links=np.stack([faces,np.roll(faces,1,axis=1)],axis=-1).reshape(-1,2)
    matrix=sparse.csr_matrix((np.ones(len(links)),links.T),shape=(len(v),len(v)))
    matrix=matrix+matrix.T
    matrix=sparse.diags(1/np.maximum(np.asarray(matrix.sum(1)).ravel(),1.))@matrix
    for _ in range(steps):
        v=v+(matrix@v-v)*radius[:,None]
    return v


def pose(data,capture,shape=True):
    v,j=rest(data)
    x,y,z=v.T
    # Distal vertices with missing binding weights must follow their connected limb.
    arms=data["arms"].copy()
    arms[(np.abs(x)>196)&(y<780)]=1
    body=v.copy()
    legs=np.maximum(data["legs"],(y>777).astype(float))
    body[:,0]-=np.sign(x)*curve(y,(593,0),(667,2),(933,34),(1194,58))*legs
    body[:,2]+=curve(y,(640,0),(960,-17),(1180,-24))*legs
    if shape:
        # Broad cage stations only. Never copy a seam, hem, strap or local indentation.
        probe=outline(data)
        def at(index,h,lo,hi):
            obs=probe[h-8:h+9,index]
            value=np.nanmedian(obs)
            if not lo<value<hi:
                raise ValueError(f"Check signed outline station {index} at {h}: {value}")
            return float(value)
        chest=at(0,440,90,135)
        waist=at(0,530,80,120)
        seat=at(0,698,115,162)
        projection=at(1,445,100,155)
        back=at(2,445,-90,-50)
        hips=at(2,690,-118,-75)
        print("Signed half-widths and profile",chest,waist,seat,projection,back,hips)
        # A monotone vertical cage redistributes chest volume while preserving the joints.
        front=np.clip((z-5)/48,0,1)
        body[:,1]+=curve(y,(282,0),(344,13),(401,39),(449,38),(495,17),(573,0))*front
        scale=curve(y,(170,.981),(266,1),(326,1.01),(390,(chest-4)/102),
                    (426,(chest-4)/98),(510,(waist-3)/84),(610,1.13),
                    (684,(seat-5)/135),(756,1.05),(821,1))
        body[:,0]*=scale
        # Track the outer contour on each side of the leg centreline.
        mid=curve(y,(693,70),(939,65),(1205,70))*np.sign(x)
        body[:,0]+=(body[:,0]-mid)*curve(y,(735,0),(818,.12),(950,.13),(1045,.11),(1162,0))
        # Fit forward and rear reach independently. Clothing is a soft outer bound.
        offset=curve(y,(209,0),(297,-7),(365,-6),(431,2),(520,6),(597,7),(720,3),(842,-3),(925,-4),(1185,0))
        forward=curve(y,(300,0),(365,9),(404,2),(455,3),(528,18),
                      (605,24),(695,18),(814,8),(905,0))
        rear=curve(y,(229,0),(337,-8),(443,back+42+4),(531,-21),(599,-11),
                   (690,hips+78),(740,-32),(817,-18),(927,-16),(1170,0))
        body[:,2]+=offset+forward*np.clip((z+10)/83,0,1)+rear*np.clip(-z/45,0,1)
        # A smooth paired cross-section. The centre, curvature and underside
        # are design assumptions. Only the broad reach is constrained in profile.
        u,t=np.abs(body[:,0]),body[:,1]
        r=((u-57)/57)**2+((t-440)/69)**2
        shell=projection-5-27*r-15*r**2
        # Blend smoothly to the rib cage and do not let an occluded contour
        # prescribe the centreline. Monotone Z falloff avoids stacking vertices.
        base=body[:,2]
        enclosure=curve(t,(310,46),(369,82),(425,94),(470,93),(512,102),(570,107))
        barrel=enclosure*np.sqrt(np.maximum(.001,1-(u/123)**2))
        form=.5*(barrel+shell+np.hypot(shell-barrel,9))
        blend=curve(t,(340,0),(389,1),(474,1),(523,0))*np.clip((z-15)/46,0,1)
        body[:,2]+=.9*blend*(form-base)
        # Slight growth across the thighs and shallower taper into the ankle.
        body[:,2]+=curve(y,(710,0),(836,7),(970,8),(1115,5),(1214,0))*np.clip(z/45,-1,1)
    out=body*(1-arms[:,None])+arm(v,j,capture)*arms[:,None]
    # Smooth a featureless one-piece artist's dummy. No intimate detail or skin material.
    mask=curve(y,(265,0),(330,.22),(395,.72),(441,.5),(486,.14),(599,.15),
               (665,.65),(744,.62),(810,.13),(962,.06),(1200,0))*(1-arms)
    mask=np.maximum(mask, .48*4*arms*(1-arms))
    return fair(out,data["faces"],mask,5)


def main():
    data = np.load(ROOT/"source.npz",allow_pickle=False)
    results={kind:pose(data,capture,shape) for kind,capture,shape in [
        ("initial",False,False),("dressed",False,True),("reference",True,True)]}
    for name,v in results.items():
        print(name,v.min(0).round(1),v.max(0).round(1))
    path=ROOT/"cage.npz"
    np.savez_compressed(path,**results,faces=data["faces"],arms=data["arms"])
    write(ROOT/"cage.json",dict(source=digest(ROOT/"source.npz"),script=digest(Path(__file__)),cage=digest(path)))


if __name__=="__main__":
    main()
