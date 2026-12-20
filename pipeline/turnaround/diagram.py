"""Two orthographic projections of one neutral head and one camera orbit."""
from functools import lru_cache
from pathlib import Path
import math
import cv2
import numpy as np
from .rig import VIEWS

PAPER='#101d2a'
WHITE='#f1f5f8'
MUTED='#b1c6d4'
GRID='#466277'
FORWARD='#ff6262'
CAMERA='#83e5d1'
PUPIL='#ffcb70'
# At the output size each layout unit is 1.5 pixels. All geometry, including
# the head, is at the same scale in both projections.
WIDTH,HEIGHT=1800,960
CENTRES=np.array([[442.,469.],[1216.,469.]])
RADIUS=310.
TOP=np.array([[1.,0.,0.],[0.,0.,1.],[0.,1.,0.]])
SIDE=np.array([[0.,0.,1.],[0.,-1.,0.],[-1.,0.,0.]])


def pivot(vertices):
    """Eye height is Y=0. Estimate the ear plane from the outer ear rims."""
    ears=vertices[(abs(vertices[:,1])<10)&(abs(vertices[:,0])>60)]
    side=ears[abs(ears[:,0])>=np.percentile(abs(ears[:,0]),90)]
    if not side[:,0].min()<0<side[:,0].max():
        raise ValueError('Expected both ear rims at eye level')
    return np.r_[0.,0.,np.median(side[:,2])]


@lru_cache(maxsize=1)
def neutral():
    """Only template geometry. The straight-ahead eye markers are the anterior
    poles of the two helper globes at their common centre height."""
    from base import T,obj,catmull,triangles,normals
    v,_,faces,_,groups=obj(T/'base.obj')
    p=v*100.
    poles=[]
    for side in ('l','r'):
        globe=p[np.unique(faces[groups['helper-'+side+'-eye']])]
        mid=.5*(globe.min(0)+globe.max(0))
        poles.append([*mid[:2],globe[:,2].max()])
    eyes=np.array(poles)
    p[:,1]-=eyes[:,1].mean()
    eyes[:,1]-=eyes[:,1].mean()
    q=faces[groups['body']]
    q=q[p[q,1].max(1)>-170.]
    ids,index=np.unique(q,return_inverse=True)
    s,q=catmull(len(ids),index.reshape(-1,4))
    p=s@p[ids]
    origin=pivot(p)
    t=triangles(q)
    return p-origin,t[p[t,1].max(1)>-133.],normals(p,q),eyes-origin


@lru_cache(maxsize=2)
def projected_head(side):
    """Trace the mesh into vector contours, using the same rigid frame for both."""
    from raster import raster,interp
    from base import unit
    p,t,n,eyes=neutral()
    basis=SIDE if side else TOP
    half=160
    scale=4
    projected=p@basis.T
    xy=projected.copy()
    xy[:,:2]=(xy[:,:2]+half)*scale
    hit,bar,_=raster(xy,t,2*half*scale)
    valid=hit>=0
    if side:
        valid[(half+133)*scale:]=False
    # Subtle bands of form lighting make the ear rims and brow legible at
    # small sizes. None of these colours or curves are fitted to a portrait.
    values=np.zeros(hit.shape,np.float32)
    normal=unit(interp(n,t,hit[valid],bar[valid]))@basis.T
    values[valid]=np.maximum(0.,normal@unit(np.array([.46,-.56,.90])))
    values=cv2.GaussianBlur(values,(0,0),scale*1.1)

    def paths(mask):
        curves=cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in curves:
            if cv2.contourArea(c)>scale**2*5:
                yield cv2.approxPolyDP(c,.36*scale,True)[:,0]/scale-half
    outline=max(paths(valid),key=lambda c:cv2.contourArea(c.astype('f')))
    bands=[list(paths(valid&(values>level))) for level in (.12,.34,.57,.79)]
    return outline,bands,eyes@basis[:2].T


def draw(path):
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle,Polygon,PathPatch
    from matplotlib.path import Path as Curve
    from matplotlib import rc_context

    with rc_context({'svg.hashsalt':'thrum','svg.fonttype':'path'}):
        fig=Figure(figsize=(WIDTH/100,HEIGHT/100),dpi=150,facecolor=PAPER)
        ax=fig.add_axes([0,0,1,1])
        ax.set_xlim(0,WIDTH)
        ax.set_ylim(HEIGHT,0)
        ax.set_aspect('equal')
        ax.axis('off')

        def line(a,b,color=GRID,width=1,**kw):
            ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=width,**kw)

        def label(p,text,size=15,color=WHITE,weight='normal',align='center'):
            ax.text(*p,text,color=color,fontsize=size,ha=align,va='center',
                    fontweight=weight,family='DejaVu Sans',zorder=12)

        def disc(p,r,color,z=4):
            ax.add_patch(Circle(p,r,facecolor=color,edgecolor='none',zorder=z))

        def tip(p,unit,length,color):
            base=p-length*unit
            perp=np.array([-unit[1],unit[0]])*length*.43
            ax.add_patch(Polygon([p,base+perp,base-perp],fc=color,ec='none',zorder=8))

        def arc(c,a,b,r,profile,color,width):
            angles=np.deg2rad(np.linspace(a,b,abs(b-a)+1))
            x,y=np.sin(angles),np.cos(angles)
            xy=np.column_stack([y,-x] if profile else [x,y])
            ax.plot(*(c+r*xy).T,color=color,lw=width,zorder=3)

        def head(c,side):
            edge,bands,eyes=projected_head(side)
            ax.add_patch(Polygon(c+edge,fc='#203849',ec='none',zorder=1))
            for curves,tint in zip(bands,('#294658','#32546a','#3c6279','#456e86')):
                paths=[Curve(np.vstack((c+line,c+line[0])),closed=True) for line in curves]
                ax.add_patch(PathPatch(Curve.make_compound_path(*paths),fc=tint,ec='none',zorder=2))
            ax.add_patch(Polygon(c+edge,fc='none',ec='#779db3',lw=1.2,zorder=3))
            if not side:
                line(c+eyes[0],c+eyes[1],PUPIL,1.,zorder=5)
            for eye in eyes:
                disc(c+eye,7,PAPER,9)
                disc(c+eye,4.6,PUPIL,10)

        def camera(c,index,d):
            end=c+RADIUS*d
            # The red arrow denotes the person's heading. Teal arrows point
            # inwards along the optical axis. Both share the same pivot.
            line(c,end,CAMERA,1.,ls=(0,(4,4)),alpha=.76,zorder=4)
            tip(c+d*(RADIUS-80),-d,16,CAMERA)
            disc(end,27,PAPER,9)
            disc(end,23,CAMERA,10)
            label(end,str(index),15,PAPER,'bold')

        def axis(c,d):
            end=c+d*188
            line(c,end-16*d,FORWARD,3.8,zorder=6)
            tip(end,d,24,FORWARD)
            disc(c,11,PAPER,9)
            disc(c,8,WHITE,10)
            disc(c,4,PAPER,11)

        top,side=CENTRES
        line((876,40),(876,840),GRID,.9)
        line((48,864),(1752,864),GRID,.9)
        label((52,50),'AZIMUTH',20,WHITE,'bold','left')
        label((52,85),'Top view  ·  eye-level orbit',15,MUTED,align='left')
        label((934,50),'ELEVATION',20,WHITE,'bold','left')
        label((934,85),'Side view  ·  front cameras',15,MUTED,align='left')
        head(top,False)
        head(side,True)
        for i,c in enumerate(CENTRES):
            start,end=(-60,60) if i else (0,360)
            arc(c,start,end,RADIUS,i,WHITE,1.3)
            for a in range(start,end+int(i),15):
                rad=math.radians(a)
                d=np.array([math.cos(rad),-math.sin(rad)] if i else [math.sin(rad),math.cos(rad)])
                line(c+d*(RADIUS-13),c+d*RADIUS,WHITE,1.35,zorder=4)
        for i,v in enumerate(VIEWS[:8],1):
            d=TOP[:2]@v.direction
            camera(top,i,d)
            label(top+d*(RADIUS+(63 if abs(d[0])>.95 else 50)),f'{v.azimuth}°',16,WHITE,'bold')
        for i in [9,1,10]:
            v=VIEWS[i-1]
            d=SIDE[:2]@v.direction
            end=side+RADIUS*d
            camera(side,i,d)
            label(end+[43,0],f'{v.elevation:+d}°' if v.elevation else '0°',18,WHITE,'bold','left')
            label(end+[43,32],{9:'Above',1:'Eye level',10:'Below'}[i],14,MUTED,align='left')
        axis(top,TOP[:2]@VIEWS[0].direction)
        axis(side,SIDE[:2]@VIEWS[0].direction)
        # Match the two arcs at the same radius. Each small stroke is 15°.
        for c,is_side,start,end in ((top,False,0,45),(side,True,-30,30)):
            arc(c,start,end,204,is_side,'#7096aa',1.)
            for a in range(start,end+1,15):
                rad=math.radians(a)
                d=np.array([math.cos(rad),-math.sin(rad)] if is_side else [math.sin(rad),math.cos(rad)])
                line(c+201*d,c+209*d,'#7096aa',1.,zorder=4)
        label((990,758),'Equal radius   ·   15° per tick   ·   Zero roll',15,MUTED,align='left')
        # Legend uses distinctly smaller markers than the measured geometry.
        y=913
        disc((71,y),13,CAMERA)
        label((99,y),'Camera position',15,WHITE,'bold','left')
        line((392,y),(448,y),CAMERA,1.4,ls=(0,(4,3)))
        tip(np.array([448,y]),np.array([1.,0.]),16,CAMERA)
        label((462,y),'Camera aim',15,WHITE,'bold','left')
        line((730,y),(773,y),FORWARD,3.)
        tip(np.array([786,y]),np.array([1.,0.]),19,FORWARD)
        label((801,y),'Head forward  ·  0°',15,WHITE,'bold','left')
        disc((1160,y),8,WHITE);disc((1160,y),4,PAPER,6)
        label((1180,y),'Fixed target',15,WHITE,'bold','left')
        disc((1460,y),5,PUPIL)
        label((1480,y),'Pupil centres',15,WHITE,'bold','left')
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(path,metadata={'Date':None} if path.suffix=='.svg' else {})
