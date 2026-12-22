"""One-camera hollow from a smoothed level set with the head operators.

A temporary volume supports surface extraction. It receives exactly one
observation. Only the visible sheet is exported at stage one.
"""
from dataclasses import replace
import numpy as np
from scipy import ndimage as ndi
from h3_closure import Surface, on_grid, surface, outline, normal_fit
from h3_clearance import clear
from h3_refine import split, weight
from h3_dome import harmonic, posterior
from sculpt.sequence import complete
from h3_transverse import detect


def front_volume(view,pitch):
    c=view.camera
    if not np.array_equal(c.R,np.eye(3)) or getattr(c,'inverse_distance',0.):
        raise ValueError('Require a parallel frontal exposure')
    z,_=complete(view)
    mask=view.foreground
    d=harmonic(mask,z,c.scale)
    blank=np.zeros_like(z)
    far=posterior(d,blank,blank>0,blank)
    y,x=np.nonzero(mask)
    a=c.unproject(np.array([[x.min(),y.max(),far[mask].min()],
                            [x.max(),y.min(),z[mask].max()]]))
    lo,hi=np.floor(a[0]/pitch-5).astype(int),np.ceil(a[1]/pitch+5).astype(int)
    shape=hi-lo+1
    if np.prod(shape)>160_000_000 or np.any(shape<10):
        raise ValueError('Check extraction grid')
    origin=lo*pitch
    i,j=np.indices(shape[:2])
    points=np.column_stack([i.ravel(),j.ravel(),np.zeros(i.size)])*pitch+origin
    uv=c.project(points)[:,:2].T[::-1].reshape(2,*i.shape)
    dist,near=ndi.distance_transform_edt(~mask,return_indices=True)
    signed=(dist-ndi.distance_transform_edt(mask))/c.scale
    def grid(a,edge=0.):
        return ndi.map_coordinates(np.asarray(a,'f'),uv,order=1,cval=edge)
    side=grid(signed,pitch*5)
    upper=grid(z[tuple(near)])
    lower=grid(far[tuple(near)])
    depth=np.arange(lo[2],hi[2]+1,dtype='f')*pitch
    values=np.maximum(depth-upper[...,None],lower[...,None]-depth)
    np.maximum(values,side[...,None],out=values)
    np.clip(values,-3.*pitch,3.*pitch,out=values)
    return values,origin


def extract(view,image,pitch=.0035,*,blur=.73,passes=4,steps=2):
    if view.name!=image.name or view.camera.record()!=image.camera.record():
        raise ValueError('The initial contour and surface need the same camera')
    field,lo=front_volume(replace(view,z=image.z,normal=image.normal),pitch)
    v,t=surface.exterior(field,lo,pitch,blur=blur,close=0,pairs=0)
    del field
    log={}
    v=clear(v,t,surface.relax(v,t,pairs=3),tag='extract',log=log)
    if passes:
        proposed=outline.fit_outline(v,t,[image],.38,pitch,passes=passes)
        v=clear(v,t,proposed,tag='outline',log=log)
    if steps:
        proposed=normal_fit.refine(v.copy(),t,[image],.38,pitch,steps=steps)
        v=clear(v,t,proposed,tag='normal',log=log)
    model=Surface(v.astype(float),t,np.zeros(len(v),'f'))
    return model,log

def first_hits(mesh,view):
    tags=np.zeros(len(mesh.faces),bool)
    for k in (1,2):
        hit,_=on_grid(view.camera,mesh,view.z.shape,k)
        tags[np.unique(hit[hit>=0])]=True
    return tags


def connect_faces(mesh,use):
    """Keep glancing hits connected through existing edges on the solid.

    Only add faces. A missed pixel can never be repaired by erasing the
    small disconnected patch that produced it.
    """
    from scipy.sparse.csgraph import connected_components,dijkstra
    t=mesh.faces
    n=len(mesh.xyz)
    graph=surface.graph(t[use],n)
    _,labels=connected_components(graph,directed=False)
    counts=np.bincount(labels[t[use,0]])
    if np.count_nonzero(counts)<2:
        return use
    root=np.argmax(counts)
    main=labels==root
    all_edges=surface.graph(t,n)
    distance,previous,_=dijkstra(all_edges,indices=np.flatnonzero(main),
                                 return_predecessors=True,min_only=True,unweighted=True)
    route=np.zeros(n,bool)
    for label in np.flatnonzero(counts):
        if label==root:continue
        candidates=np.flatnonzero(labels==label)
        i=candidates[np.argmin(distance[candidates])]
        if not np.isfinite(distance[i]):
            raise ValueError('Disconnected extraction')
        while not main[i]:
            route[i]=True
            i=previous[i]
            if i<0:raise ValueError('Missing path to the main component')
    return use|route[t].any(axis=1)


def patch(mesh,selected,*,previous=()):
    """Include the one-ring needed for shading. Fill tiny interior gaps."""
    t=mesh.faces
    n=len(mesh.xyz)
    anchors=np.zeros(n,bool)
    anchors[t[selected].ravel()]=1
    use=anchors[t].any(axis=1)
    if len(previous):
        use[previous]=True
    from scipy.sparse.csgraph import connected_components
    use=connect_faces(mesh,use)
    for _ in range(36):
        graph=surface.graph(t[use],n)
        boundary=graph!=graph.T
        pinch=np.diff(boundary.indptr)>2
        if pinch.any():
            use|=pinch[t].any(axis=1)
            continue
        other=t[~use]
        if not len(other): break
        graph=surface.graph(other,n)
        count,label=connected_components(graph,directed=False)
        ids=label[other[:,0]]
        area=np.bincount(ids,minlength=count)
        # A visible front is one disk. Later images can surround large
        # regions that a future camera has yet to observe.
        close=(area[ids]<48 if len(previous) else ids!=np.argmax(area))
        if not close.any():break
        use[~use]=close
    else:
        raise ValueError('Non-manifold boundary after closing visible gaps')
    return use


def append_order(previous,selected):
    more=selected.copy()
    if not more[previous].all():
        raise ValueError('An earlier face or vertex disappeared')
    more[previous]=False
    return np.r_[previous,np.flatnonzero(more)].astype('i')


def canonical(mesh,index):
    """Make the temporary solid use the same tie order as the next export.

    The rasterizer keeps the first triangle at an exact depth tie. An
    already committed face has priority on its shared boundary with a
    newly exposed triangle. Among uncommitted faces keep extraction order.
    """
    prefix=index[1]
    ids=append_order(prefix,np.ones(len(mesh.faces),bool))
    return replace(mesh,faces=mesh.faces[ids])


def reveal(mesh,view,old=None,*,seal=False):
    prior_vertices,prior_faces=old if old is not None else (np.empty(0,'i'),np.empty(0,'i'))
    visible=first_hits(mesh,view)
    chosen=np.ones_like(visible) if seal else patch(mesh,visible,previous=prior_faces)
    faces=append_order(prior_faces,chosen)
    return select(mesh,faces,prior_vertices)


def select(mesh,faces,prior_vertices):
    t=mesh.faces[faces]
    active=np.bincount(t.ravel(),minlength=len(mesh.xyz))>0
    vertices=append_order(prior_vertices,active)
    idx=np.full(len(active),-1,'i')
    idx[vertices]=np.arange(len(vertices))
    region=Surface(mesh.xyz[vertices],idx[t],mesh.prior[vertices])
    return region,(vertices,faces)


def commit(mesh,view,old=None,*,seal=False):
    """Return a solid ready for the next update and its ordered hollow."""
    part,index=reveal(mesh,view,old,seal=seal)
    ordered=canonical(mesh,index)
    next_index=index[0],np.arange(len(index[1]),dtype='i')
    check_visible(ordered,view,part,next_index)
    return ordered,part,next_index


def check_visible(mesh,view,part,index):
    """A cropped sheet must preserve the first hit and shading of its parent."""
    v,f=index
    used=first_hits(mesh,view)
    where=np.bincount(mesh.faces[used].ravel(),minlength=len(mesh.xyz))[v]>0
    delta=np.abs(mesh.axes()[v][where]-part.axes()[where])
    if len(delta) and np.max(delta)>1e-5:
        raise ValueError('Shading changed at the cut')
    for k in (1,2):
        a,b=on_grid(view.camera,mesh,view.z.shape,k)
        c,d=on_grid(view.camera,part,view.z.shape,k)
        ok=a>=0
        if not (np.array_equal(ok,c>=0) and np.array_equal(a[ok],f[c[ok]]) and
                np.array_equal(b[ok],d[ok])):
            raise ValueError('A removed triangle is visible')

def ease(z):
    x=np.clip(z,0.,1.)
    return x*x*(3.-2.*x)


def refine_front(model,view,image,span,*,levels=2,fair=3):
    """Project measured relief back into the open face of the solid."""
    c=view.camera
    v,t=model.xyz.astype('f'),model.faces
    log={}
    inset=ndi.distance_transform_edt(image.valid)/c.scale
    valid=image.valid
    for level in range(levels):
        n=surface.normals(v,t)
        # Keep the 1 mm hand extraction intact. The first split refines
        # the near surface, the second is limited to the head and feet.
        active=(n[:,2]>-.05)
        if level:
            active&=weight(v,span)>.01
        else:
            active&=(np.abs(v[:,0])<span*.145)|(np.abs(v[:,1])>span*.14)
        v,t=split(v,t,active)
        v=np.ascontiguousarray(v,'f')
        trial=surface.redistribute(v,t,passes=3,shrink=.04)
        if level:
            trial=v+(trial-v)*weight(v,span).astype('f')[:,None]
        # Restore the fitted shape in sensor coordinates away from the rim.
        pos=c.project(trial)
        xy=pos[:,[1,0]].T
        def at(a):
            return ndi.map_coordinates(a,xy,order=1,mode='constant',cval=0.)
        gate=at(valid.astype('f'))
        z=at(np.where(valid,image.z,0.))/np.maximum(gate,.001)
        delta=z-pos[:,2]
        n=surface.normals(trial,t)
        w=ease((n[:,2]-.06)/.38)*ease((at(inset)-.001)/.004)*ease((.020-np.abs(delta))/.010)
        w*=ease((gate-.75)*4)
        shift=w*delta
        if fair:
            g=surface.average(t,len(v))
            for _ in range(fair):
                shift=.5*(shift+g@shift)
        trial[:,2]+=shift
        proposed=normal_fit.guarded_update(v,t,trial-v)
        v=clear(v,t,proposed,tag='range'+str(level+1),log=log)
    return Surface(v.astype(float),t,np.zeros(len(v),'f')),log


def fit_edge(model,image,*,steps=3):
    from depth.shell import rim
    v,t=model.xyz.astype('f'),model.faces
    log={}
    for i in range(steps):
        w,_=rim.fit(v,t,[image],.38,pitch=.0023,window=.009,ridge=.025,smooth=2)
        proposed=normal_fit.guarded_update(v,t,w*.85)
        v=clear(v,t,proposed,tag='edge'+str(i),log=log)
    return Surface(v.astype(float),t,np.zeros(len(v),'f')),log

def first(view,image,frame,span,hands,*,pitch=.0035):
    """Only one photograph and its own native hand and face windows."""
    from h3_wrist import isolate, supplied
    from h3_face_fit import apply
    if view.name!=frame['name'] or view.camera.record()!=frame['camera']:
        raise ValueError('Wrong first photograph')
    body,base=extract(view,image,pitch)
    body,rings=isolate(body,hands,pitch=.001)
    body,edge=fit_edge(body,image)
    body,detail=refine_front(body,view,image,span)
    body,face=apply(body,dict(frames=[frame]),fair=4)
    if detect(body.xyz,body.faces)[0]:
        raise ValueError('Intersections in first surface')
    topology=surface.topology(body.xyz,body.faces)
    if not topology['closed'] or topology['components']!=1 or topology['euler']!=2:
        raise ValueError('Require a single genus zero support before cutting the hollow')
    prior=hands.inferred(body)|supplied(body.xyz,hands)
    return replace(body,prior=prior.astype('f')),dict(
        grid=base,wrists=rings,rim=edge,relief=detail,native=face,volume=topology)
