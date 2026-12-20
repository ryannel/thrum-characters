"""Smooth scalar corrections to range. Sensor coordinates are never variables."""
import numpy as np
from scipy import ndimage as ndi
from scipy.fft import dctn,idctn
import cv2


class Screen:
    """Approximate the screened thin-plate solution on a physical control grid.

    The regularizer penalizes gradient and curvature of the *change*. All
    original fine detail remains in the range prior. Variable data weights
    permit missing samples, robust estimates and active inequality bounds.
    """
    def __init__(self,shape,pitch,spacing):
        self.shape=shape
        self.pitch=pitch
        self.size=tuple((16*np.maximum(2,np.ceil(np.array(shape)/(spacing*pitch*16)))).astype(int))
        self.factor=np.array(self.size[::-1])/np.array(shape[::-1])
        self.weight=np.zeros(self.size,float)
        self.rhs=np.zeros_like(self.weight)

    def splat(self,xy,z,weight):
        """Bilinear mass lumping on the correction grid."""
        pt=(xy.reshape(-1,2)+.5)*self.factor-.5
        i,j=np.floor(pt).astype(int).T
        a,b=(pt.T-np.vstack([i,j]))
        values=z.ravel()
        w=np.broadcast_to(weight,z.shape).ravel()
        h,width=self.size
        for du,dv,k in [(0,0,(1-a)*(1-b)),(1,0,a*(1-b)),(0,1,(1-a)*b),(1,1,a*b)]:
            indices=(i+du).clip(0,width-1)+(j+dv).clip(0,h-1)*width
            self.weight+=np.bincount(indices,k*w,h*width).reshape(self.size)
            self.rhs+=np.bincount(indices,k*w*values,h*width).reshape(self.size)

    def solve(self,length,*,prior=.08,bend=.42,iterations=40):
        # Precondition with the exact constant-coefficient Neumann inverse.
        def spectrum(n,step):
            return 4*np.sin(np.arange(n)*np.pi/(2*n))**2*step
        sy,sx=(self.factor[::-1]*self.pitch*length)**2
        freq=spectrum(self.size[0],sy)[:,None]+spectrum(self.size[1],sx)[None,:]
        w=self.weight+prior
        inv=1./(np.maximum(1.,np.mean(w))+freq+bend*freq**2)
        def laplace(x):
            y=np.zeros_like(x)
            d=np.diff(x,axis=0)*sy
            y[:-1]-=d
            y[1:]+=d
            d=np.diff(x,axis=1)*sx
            y[:,:-1]-=d
            y[:,1:]+=d
            return y
        def apply(x):
            d=laplace(x)
            return w*x+d+bend*laplace(d)
        residual=self.rhs.copy()
        goal=np.sum(residual**2)*1e-10
        x=np.zeros_like(residual)
        previous=0.
        for _ in range(iterations):
            value=idctn(dctn(residual)*inv)
            norm=np.sum(residual*value)
            if norm<=1e-20:break
            direction=value if not previous else value+(norm/previous)*direction
            product=apply(direction)
            step=norm/np.sum(direction*product)
            x+=step*direction
            residual-=step*product
            if np.sum(residual**2)<=goal:break
            previous=norm
        return x

    def sample(self,u,xy):
        p=((xy+.5)*self.factor-.5)[...,::-1]
        return ndi.map_coordinates(u,np.moveaxis(p,-1,0),order=3,prefilter=False,mode='nearest')

    def full(self,u):
        y,x=np.indices(self.shape,dtype='f')
        return ndi.map_coordinates(np.float32(u),[(y+.5)*self.factor[1]-.5,(x+.5)*self.factor[0]-.5],
                                  order=3,prefilter=False,mode='nearest')


def displace(z,mask,camera,partner,guide,limit,span,*,length=.056,spacing=.024,
             contact=6.,push=8.,hidden=2.,iterations=4,edge=True):
    """Match directions on the ordered paths and respect the other aperture."""
    from raster import sample
    xy,goal,weight,valid=guide
    pitch=camera.scale
    base=sample(z,xy)
    target=goal-base
    # Taper influence of far or inconsistent range estimates.
    scale=span*.14
    obs=weight/(1+(target/scale)**2)
    if edge:
        within=sample(cv2.erode(np.uint8(mask),np.ones((5,5),'uint8')),xy)>0
        obs*=within
    y,x=np.nonzero(mask)
    stride=max(1,int(pitch*spacing*span*.25))
    j=(y%stride==0)&(x%stride==0)
    pts=np.c_[x[j],y[j]]
    height,k,pixel=limit.at(x[j],y[j],z[y[j],x[j]])
    idx=np.rint(k-k.min()).astype(int)
    # Precise contact at an uncropped outline. No constraints beyond the sensor.
    good=np.all((pixel>=1)&(pixel<np.array(limit.frame)-2),axis=1)
    cols=np.flatnonzero(good)
    delta=0.
    command=0.
    for i in range(iterations):
        g=Screen(mask.shape,pitch,span*spacing)
        pixel_weight=np.prod(g.factor)*mask.sum()/valid.sum()
        g.splat(xy, target,obs*pixel_weight)
        if i and hidden:
            last=g.sample(command,xy)
            less=valid&(weight==0)&(last>target)&(target>-span*.4)
            g.splat(xy[less],target[less],hidden*pixel_weight)
        residual=height-delta
        minimum=np.full(idx.max()+1,np.inf)
        np.minimum.at(minimum,idx[cols],residual[cols])
        ids=cols[residual[cols]==minimum[idx[cols]]]
        active=cols[residual[cols]<0.]
        g.splat(pts[active],height[active],push*np.prod(g.factor)*stride**2)
        conf=contact/(1+(height[ids]/scale)**2)
        g.splat(pts[ids],height[ids],conf/(pitch*span*spacing))
        command=g.solve(length*span)
        delta=g.sample(command,pts)
    return np.float32(z+g.full(command))

