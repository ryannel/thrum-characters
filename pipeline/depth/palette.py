"""Interpolate corner colours continuously in the relative range palette."""
import numpy as np

RGB=np.array([[0,0,0],[128,0,0],[255,0,0],[255,128,0],[255,255,0],
              [128,255,0],[0,255,0],[0,255,128],[0,255,255],[0,128,255],
              [0,0,255],[128,0,255],[255,0,255],[255,128,204],[255,192,218]],float)
AXIS=np.array([0,.38,.8,1.28,1.83,2.47,3.23,4.14,5.28,6.73,8.71,11.6,16.5,27.4,50.])


def decode(rgb):
    """Preserve every colour exactly on the polyline. For uncertain RGB
    near a bend, account for travel on BOTH adjacent segments. Selecting
    one nearest segment creates a depth cliff across its angular bisector.
    """
    codes,idx=np.unique((np.asarray(rgb,dtype='uint32')@[65536,256,1]).ravel(),return_inverse=True)
    colors=np.column_stack([codes>>16,(codes>>8)&255,codes&255]).astype(float)
    jumps=np.diff(RGB,axis=0)
    steps=np.diff(AXIS)
    t=np.zeros(len(colors))
    dist=np.full(len(colors),np.inf)
    for i,d in enumerate(jumps):
        r=colors-RGB[i]
        u=np.clip((r@d)/(d@d),0,1)
        err=np.linalg.norm(r-u[:,None]*d,axis=1)
        better=err<dist
        t[better]=i+u[better]
        dist=np.minimum(err,dist)
    depth=np.interp(t,np.arange(len(RGB)),AXIS)
    for i in range(1,len(jumps)):
        pair=jumps[i-1:i+1]
        if np.linalg.matrix_rank(pair)<2:
            continue
        take=abs(t-i)<1.
        a,b=((colors[take]-RGB[i])@np.linalg.pinv(pair)).T
        progress=AXIS[i]+steps[i-1]*np.clip(a,-1,0)+steps[i]*np.clip(b,0,1)
        amount=np.clip((1-np.maximum(abs(a),abs(b)))*2,0,1)
        depth[take]+=amount*(progress-depth[take])
    return np.float32(-depth[idx].reshape(rgb.shape[:2]))


def reliable(z,valid):
    """Filter gross palette mistakes for construction, never for scoring.

    White matte mixed with a warm foreground can land on the opposite
    (pink) end of the colour path. Use the same outer Tukey fences for
    the lossless stamp and the slope integrator. A planar calibration
    with no measurable spread cannot establish a plausible range.
    """
    finite=valid & np.isfinite(z)
    if not finite.any():return finite
    q1,q3=np.percentile(z[finite],[25,75])
    gap=q3-q1
    if gap==0:return finite
    return finite & (z>=q1-3*gap) & (z<=q3+3*gap)

