"""Sample the motion loop on the exported skin, including a separate collar check."""
import json
from pathlib import Path
import numpy as np
from plates import HERE,raster
from clay.verify import Rig,POSES
from clay.project import Camera
from swept import contacts
from replay import digest


def audit(name):
    folder=HERE/name
    path=folder/'clay.glb'
    rig=Rig(path)
    skin,t=rig.parts['Skin']
    suit,q=rig.parts['Suit']
    cut=skin[t,1].min(1)>-148.
    head=t[cut]
    collar=q[suit[q,1].max(1)>-200.]
    cross=np.vstack([head,collar+len(skin)])
    whole=np.vstack([head,t[~cut],q+len(skin)])
    def measure(v):
        a,b,c=v[head].transpose(1,0,2)
        return np.linalg.norm(np.cross(b-a,c-a),axis=1)
    rest=measure(skin)
    rows=[]
    for label,angles in POSES.items():
        for i in ([0] if label=='Rest' else range(1,9)):
            amount=i/8
            x=rig.pose('Skin',np.array(angles)*amount)
            u=rig.pose('Suit',np.array(angles)*amount)
            ratio=measure(x)/rest
            count=int(contacts([x],head,[[0,0]])[0].sum())
            combined=np.vstack([x,u])
            contact=contacts([combined],cross,[[0,0]],len(head),tree=True)[0][:len(head)]
            row=dict(pose=label,amount=amount,selfIntersections=count,minimumAreaRatio=float(ratio.min()),
                     maximumAreaRatio=float(ratio.max()),collarFaces=int(contact.sum()))
            if contact.any():
                row['highestContactCentroidMm']=float(x[head[contact],1].mean(1).max())
                if i in (0,4,8):
                    # Conservative proxy. Count any visible part of a triangle
                    # touching the coat, not just its actual intersection line.
                    visible={}
                    for yaw in range(0,360,45):
                        camera=Camera(360,360-140*3.,3.,yaw,0)
                        k=raster(camera.project(combined),whole,720)[0]
                        pixels=k[(k>=0)&(k<len(head))]
                        visible[str(yaw)]=int(contact[pixels].sum())
                    row['visibleContactTrianglePixels']=visible
            rows.append(row)
    result=dict(sha=digest(path),samples=len(rows),skinFaces=len(head),suitFaces=len(collar),
        intersections=sum(r['selfIntersections'] for r in rows),
        minimumAreaRatio=min(r['minimumAreaRatio'] for r in rows),
        maximumAreaRatio=max(r['maximumAreaRatio'] for r in rows),
        highestCollarContactCentroidMm=max((r['highestContactCentroidMm'] for r in rows if r['collarFaces']),default=None),
        maxVisibleContactTrianglePixels=max((max(r['visibleContactTrianglePixels'].values())
            for r in rows if 'visibleContactTrianglePixels' in r),default=0))
    print(name,result,flush=True)
    (folder/'motion.json').write_text(json.dumps({**result,'frames':rows},indent=2,allow_nan=False)+'\n')
    if result['intersections'] or result['minimumAreaRatio']<=0:
        raise ValueError('Unsafe sampled head/neck motion')


if __name__=='__main__':
    for name in ('orla','arun'):
        audit(name)
