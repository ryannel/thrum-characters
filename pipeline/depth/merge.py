"""Calibrated, single-valued front rays and the first extra surface.

A camera adapter supplies the prior, depth fields, scale and correspondences.
No part labels or image regions enter the fit. Samples are expressed as
(x column, y row, range towards camera) in native sensor coordinates.
"""
from dataclasses import dataclass,replace
import numpy as np
from scipy import ndimage as ndi

from .section import Portrait,Section
from .rays import View
from .turn import complete,backfill,breaks
from .breaks import extend_far_edge
from .ordered import ordered
from .field import displace
from .register import direct
from .contacts import adjust,adjust_gaps,contact,constrain,extrapolate
from .overlap import bridge,coupled
from .extension import layer,pack,repair,stitch
from .aperture import envelope
from .closure import close
from .reconcile import reconcile
from .occluding_edges import restore, split_patch, continue_slope
from .frame_cut import continue_first
from .tangent_fit import refine as fit_tangents
from .agree import agree
from .consensus import conflicting_faces, shared_tangents
from .contacts import grids

CODES=np.float32([-127.5,127.5,127.5])


@dataclass
class SensorPair:
    span:float
    original:np.ndarray
    tri:np.ndarray
    n:np.ndarray
    oa:View
    ob:View
    mask:np.ndarray
    domain:np.ndarray
    normala:np.ndarray
    normalb:np.ndarray
    incoming:dict

    def __post_init__(self):
        if not np.isfinite(self.span) or self.span<=0:raise ValueError('Positive physical scale required')
        self.early_cut=False
        self.cut=None
        self.registered=(self.oa.camera,self.ob.camera)
        self.f,self.c=self.registered
        self.q=self.original.copy()
        self.z=self.incoming['z'].copy()
        self.h,self.w=self.domain.shape
        self.sa=self.mask.shape[::-1]
        self.y,self.x=np.int32(self.original[:,1]),np.int32(self.original[:,0])
        self.grid=np.zeros(self.mask.shape,bool)
        if (self.x<0).any() or (self.y<0).any() or (self.x>=self.sa[0]).any() or (self.y>=self.sa[1]).any():
            raise ValueError('Stamp extends beyond the front sensor')
        self.grid[self.y,self.x]=True
        if self.grid.sum()!=len(self.original) or (self.mask&~self.grid).any():
            raise ValueError('Expected exactly one sample on each measured front ray')
        if self.z.shape!=self.domain.shape:raise ValueError('Different oblique depth grid')
        self.bgrid=ndi.binary_fill_holes(self.domain)

    def set_cameras(self,record):
        self.early_cut=bool(record.get("earlyCut", False))
        self.f=Portrait(**record['first'])
        self.c=Portrait(**record['second'])
        self.section=Section(self.f,self.c)
        return self.section


def extend_normals(p,first,second):
    """Extrapolate across unmeasured support only. Never edit a native sample."""
    good=np.any(p.oa.normal!=0,axis=2)
    missing=ndi.binary_fill_holes(good)&p.mask&~good
    from base import unit
    p.oa=replace(p.oa,normal=np.where(missing[:,:,None],unit(p.normala),p.oa.normal))
    def extended(data,domain):
        raw,valid=data['normal'].copy(),data['normalValid']
        i=ndi.distance_transform_edt(~valid,return_distances=False,return_indices=True)
        fill=domain&~valid
        raw[fill]=raw[tuple(i[:,fill])]
        return raw
    raw=extended(first,p.grid)
    p.n=raw[p.y,p.x]
    p.normala=(raw.astype('f')-127.5)/CODES
    p.normalb=(extended(second,p.bgrid).astype('f')-127.5)/CODES


def guide(p):
    """Use ordered epipolar correspondences only to initialise the range."""
    za=np.zeros_like(p.mask,'f')
    za[p.y,p.x]=p.q[:,2]
    zb=complete(p.z,ndi.binary_fill_holes(p.ob.valid),p.bgrid)
    paths=ordered(p.f,p.c,za,zb,p.oa.normal,p.ob.normal,p.mask,p.bgrid,p.span,pitch=3.)
    z=displace(zb,p.bgrid,p.c,p.f,paths[1],p.section.limit(0,p.grid),p.span,
               contact=800.,push=60.,length=.042,spacing=.012,iterations=6,hidden=3.)
    z,_=direct(p.f,p.c,z,p.bgrid,p.grid,p.oa.normal,p.ob.normal,p.span)
    return adjust_gaps(p,z,margin=.20,L=.025,weight=60.,iters=3,spacing=.008)


def refine_range(p,z):
    z=coupled(p,z,u=.13,carry=.25,prior=.086,noise=.048,horizon=.18,minimum=1.,guide=.12)
    z=contact(p,z,clearance=.45,L=.04,weight=80.)
    return adjust_gaps(p,z,margin=.20,L=.025,weight=60.,iters=3,spacing=.008)


def reciprocal(p,z):
    """Move a shared point along its existing front ray, never in front XY."""
    z=fit_tangents(p,reconcile(p,adjust(p,z)))
    z,p.cuts=restore(p.c,z,p.incoming['raw'],p.bgrid,p.ob.normal,p.span)
    z=continue_slope(p.c,z,p.normalb,p.bgrid,p.span,p.f,p.grid)
    z=agree(p,z)
    q=backfill(p.section,p.q,z,p.bgrid,p.grid,p.span)
    p.cut=continue_first(p,q,z) if p.early_cut else None
    q=bridge(p,q,z,contour=True,fit=dict(clearance=-.22,L=.031,weight=280.,iters=4,density=.008),
             L=.004,prior=.12,incidence=.58,clip=4.,influence=.60,
             slope=.78,skirt=.18,accurate=.07,obstacle=.8,confidence=.15)
    return constrain(p.cut.aperture(p) if p.cut else p,q,z),z


def edge(p,q,z):
    result=extrapolate(p,q,z,width=2.,window=.7,radius=2.,clip=3.,cap=10.)
    if p.cut:
        p.cut.settle(result)
    field=continue_slope(p.f,grids(p,result),p.normala,p.grid,p.span,p.c,p.bgrid)
    result[:,2]=field[p.y,p.x]
    return result


def join(p,q,z):
    sp=breaks(q,p.tri,p.f,limit=40.,orphan_support=False)
    sp=conflicting_faces(p,q,sp,z)
    base=extend_far_edge(q,p.tri,p.n,sp,recess=2.2/p.f.scale)
    patch=layer(p,z,q,sp,frontier=.25,margin=.01,subpixel=True,overlap=True)
    params=dict(passes=6,radius=1.35,taper=.38,step=.015,maxstep=24.,
                nstep=24,hard=.38,margin=.02,masking=0)
    base,patch=repair(p,base,patch,z,sp,params=params,maxstep=160.,
                      both=True,multi=True,bias=.0,nstep=67,guard=0)
    return pack(base,patch)


def project(p,q,z):
    first=join(p,q,z)
    q=envelope(p,q,z,first,max_z=p.span*.125,width=.46,threshold=2.5,
               strict=True,outer=True,padding=.055,cell=.06)
    q=shared_tangents(p,q,first)
    q,whole=close(p,q,z,join(p,q,z),join)
    if getattr(p, 'cuts', None) is not None:
        whole=split_patch(p.f,p.c,p.sa,whole,len(p.tri),p.cuts)
    return q,stitch(p,whole,length=.95,limit=1.6,smooth=.65)

