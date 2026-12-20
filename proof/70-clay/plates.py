"""Small matched geometry renders, read back from the actual GLBs."""
from pathlib import Path
import numpy as np
import sys
import cv2
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from base import unit
from raster import raster,interp,save
from exported import parse


def geometry(path):
    bundle=dict(parse(path,('Skin','Eyes','Suit','Boots','Face','Features'),neutral=True))
    for k,(v,t,n) in bundle.items():
        yield k,v*1000,t,n


def raw(parts,yaw=0,pitch=0,size=420,extent=155,center=(0,-24,-81),light=(-.62,.68,.77)):
    u,v=np.deg2rad([-yaw,pitch])
    a,b,c,d=np.cos(u),np.sin(u),np.cos(v),np.sin(v)
    R=np.array([[a,0,b],[b*d,c,-d*a],[-b*c,d,c*a]])
    depth=np.full((size,size),-10000.)
    out=np.full((size,size,3),[40,50,54.])
    for name,p,t,n in parts:
        pos=(p-center)@R.T
        s=size/(2*extent)
        xy=pos*[s,-s,1]+[size/2,size/2,0]
        q,bar,z=raster(xy,t,size)
        m=(q>=0)&(z>depth)
        if not m.any():continue
        depth[m]=z[m]
        N=unit(interp(n,t,q[m],bar[m]))@R.T
        value=.17+.68*np.maximum(0,(N@unit(np.array(light))))+.15*np.maximum(0,N[:,1])
        edge=np.maximum(0,N@unit(np.array([1.,.75,-.75])))**1.8
        color={'Suit':[91,108,119],'Boots':[57,70,78]}.get(name,[238,221,202])
        out[m]=(value+edge*.51)[:,None]**.59*color
    return np.clip(out,0,255).astype('uint8')


def plate(path,target,wide=False):
    parts=list(geometry(path))
    angles=[(0,0),(46,0),(90,0)] if not wide else [(35,0),(0,0),(-90,0)]
    rows=[np.hstack([raw(parts,y,p) for y,p in angles])]
    if wide:
        rows.append(np.hstack([raw(parts,y,p,extent=860,center=(0,-688,-85)) for y,p in angles]))
    save(target,np.vstack(rows))


if __name__=='__main__':
    plate(Path(sys.argv[1]),Path(sys.argv[2]),len(sys.argv)>3)
