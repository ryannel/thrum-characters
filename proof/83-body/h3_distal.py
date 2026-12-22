"""Front-led hand regions for a body photographed with separated fingers.

A change of hand pose is not an observation of the space between fingers.
Compare the original multiview solve separately. Mark unsupported back
thickness as a prior even where other poses happen to overlap the region.
"""
import numpy as np
from scipy import ndimage as ndi

from sculpt.paired import limits
from depth.shell import normal_fit, surface


def ease(x):
    t = np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def axis_samples(count,ranges,factor):
    """Keep existing samples and split only intervals intersecting a window."""
    i = np.arange(count-1)
    split = np.zeros_like(i,dtype=bool)
    for lo,hi in ranges:
        split |= (i+1>=lo)&(i<=hi)
    finer = i[split,None]+np.arange(1,factor)/factor
    return np.sort(np.r_[np.arange(count),finer.ravel()])


def interpolate(values,axis,coord):
    """Linear interpolation on one axis without allocating a dense xyz grid."""
    idx = np.clip(coord.astype(int),0,values.shape[axis]-2)
    shape = [1]*values.ndim
    shape[axis] = -1
    ratio = (coord-idx).reshape(shape).astype('f')
    return np.take(values,idx,axis=axis)*(1-ratio)+np.take(values,idx+1,axis=axis)*ratio


class Hands:
    """Locate hands from front pose detections, in the original sensor plane."""
    def __init__(self,front,joints,*,factor=1):
        self.camera = front.camera
        c = self.camera
        if not np.array_equal(c.R,np.eye(3)) or c.offset[2]!=0.:
            raise ValueError("Hand closure needs the first parallel camera")
        self.regions = []
        self.windows = []
        self.factor = factor
        if joints.shape!=(63,3) or not np.isfinite(joints).all():
            raise ValueError("Need the original body and hand detections")
        for elbow,wrist,start in ((8,41,21),(7,62,42)):
            p = joints[wrist,:2]
            axis = p-joints[elbow,:2]
            length = float(np.linalg.norm(axis))
            if min(joints[[wrist,elbow],2])<.5 or length<.05*len(front.z):
                raise ValueError("Uncertain or foreshortened forearm")
            axis /= length
            basis = np.array([axis,[-axis[1],axis[0]]])
            fingers = (joints[start:wrist,:2]-p)@basis.T/length
            if (fingers[:,0].max()<.25 or fingers[:,0].max()>1.4
                    or np.max(np.abs(fingers[:,1]))>.8):
                raise ValueError("Check finger pose against the wrist")
            self.regions.append((p,basis,length))
            samples = joints[start:wrist+1,:2]
            i,j = np.rint(samples).astype(int).T
            if np.any((i<0)|(j<0)|(j>=len(front.z))|(i>=front.z.shape[1])):
                raise ValueError("Check clipped finger")
            z = front.z[j,i][front.valid[j,i]]
            if len(z)<6:
                raise ValueError("Missing range in hand sensor")
            points = c.unproject(np.c_[samples,np.full(len(samples),np.median(z))])
            padding = length/c.scale*np.array([.19,.17,.22])
            self.windows.append((points.min(0)-padding,points.max(0)+padding))
        self.length = float(np.mean([x[2] for x in self.regions])/c.scale)
        self.front = front

    def field(self,xy):
        """One short blend along the forearm. Keep the torso independent."""
        weights = np.zeros(xy.shape[:-1],'f')
        for p,basis,length in self.regions:
            a,b = np.moveaxis((xy-p)@basis.T/length,-1,0)
            w = ease((a+.39)/.33)*ease((1.36-a)/.23)*ease((.66-np.abs(b))/.2)
            weights = np.maximum(weights,w)
        return weights

    def weight(self,v):
        return self.field(self.camera.project(v)[:,:2])

    def profile(self):
        """Signed lateral distance, near range and estimated width in metres."""
        c = self.camera
        mask = self.front.domain
        valid = mask & self.front.valid
        if not valid.any():
            raise ValueError("Missing range in hand sensor")
        # A radius is useful here only as an explicit shape assumption.
        # Cap taper at the palm so its width does not become its thickness.
        d = ndi.distance_transform_edt(mask)
        thickness = limits(mask,c.scale)
        cap = .196*self.length
        width = cap*np.tanh(thickness/cap)
        nearest = tuple(ndi.distance_transform_edt(~valid,return_distances=False,return_indices=True))
        near = self.front.z[nearest].astype(float)
        boundary = (ndi.distance_transform_edt(~mask)-d+.5*np.where(mask,1.,-1.))/c.scale
        if self.factor>1:
            # Smooth the estimated section coefficients rather than the
            # whole outline. Width should still drop to zero at each gap.
            boundary = ndi.gaussian_filter(boundary,.65)
            unit = np.sqrt(np.maximum(.1,d-.5))
            sigma = .012*self.length*c.scale
            norm = ndi.gaussian_filter(mask.astype('f'),sigma)
            ratio = ndi.gaussian_filter(mask*width/unit,sigma)
            width = (ratio/np.maximum(norm,.001))*unit
            near = ndi.gaussian_filter(near,1.)
        return boundary,near,width

    def insert(self,data,origin,step,blur):
        """Combine signed distances before extracting a single shared exterior."""
        c = self.camera
        boundary,near,width = self.profile()
        smooth = ndi.gaussian_filter(np.float32(data),blur)
        body = ndi.binary_closing(smooth<0,iterations=1)
        smooth[body & (smooth>=0)] = -.5*step
        axes = []
        for i,count in enumerate(data.shape):
            intervals = [((a[i]-origin[i])/step,(b[i]-origin[i])/step) for a,b in self.windows]
            rate = self.factor if i<2 else max(1,self.factor//2)
            sample_grid = axis_samples(count,intervals,rate)
            if len(sample_grid)>count:
                if smooth.size*len(sample_grid)/count>110e6:
                    raise ValueError("Reduce hand grid size")
                smooth = interpolate(smooth,i,sample_grid)
            axes.append(sample_grid*step+origin[i])
        u,v,reach = axes
        reach = reach.astype('f')
        xy = np.stack(np.meshgrid(c.offset[0]+u*c.scale,c.offset[1]-v*c.scale,indexing='ij'),axis=-1)
        w = self.field(xy)
        ids = np.where(w>0.)
        x,y = xy[ids].T
        if len(x)==0:
            raise ValueError("Hand outside volume")
        def sample(a):
            return ndi.map_coordinates(a,[y,x],order=1,mode='nearest').astype('f')[:,None]
        lateral = sample(boundary)
        first = sample(near)
        last = first-np.maximum(step/max(1,self.factor//2),sample(width))
        # Two slab barriers bound distance along z. Do not treat space
        # behind a raised fingertip as an observed second hand.
        patch = np.maximum(lateral,np.maximum(reach-first,last-reach))
        # Keep the ordinary head field away from the hands. Close only
        # that field, so narrow observed gaps survive surface extraction.
        mix = w[ids][:,None]
        smooth[ids] = (1.-mix)*smooth[ids]+mix*patch
        if self.factor==1:
            return surface.exterior(smooth,origin,step,blur=0.,close=0)
        points,t = surface.exterior(smooth,np.zeros(3),1.,blur=0.,close=0,pairs=0)
        p = np.column_stack([np.interp(points[:,k],np.arange(len(a)),a)
                             for k,a in enumerate(axes)]).astype('f')
        p = surface.relax(p,t)
        weight = self.weight(p)[:,None].astype('f')
        # Reduce faceting from the 2-D raster boundary. Restrict additional
        # relaxation to the finer grid, leaving the body surface alone.
        target = surface.relax(surface.redistribute(p,t,passes=6,shrink=.16),t,pairs=10)
        return normal_fit.guarded_update(p,t,(target-p)*weight),t

    def protect(self,source,faces,moved):
        """Fit the torso as usual and do not drag fingers to a later pose."""
        weight = self.weight(source)
        target = (moved-source)*(1.-weight[:,None])
        return normal_fit.guarded_update(source,faces,target.astype('f'))

    def inferred(self,model):
        """Distinguish a hidden thickness assumption from a front measurement."""
        xyz = model.xyz
        n = surface.normals(xyz,model.faces)
        return (self.weight(xyz)>.05)&((n@self.camera.R[2])<.35)
