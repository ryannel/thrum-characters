"""Visible depth changes on the original camera rays. For inspection only."""
import numpy as np
from .mosaic import unit


def rise(z,mask,x,y,dx,dy):
    """Use only the original ray and contiguous supported neighbours."""
    here = z[y,x].astype(float)
    if not ((x>0)&(y>0)&(x<mask.shape[1]-1)&(y<mask.shape[0]-1)).all():
        raise ValueError("A blank border is required for slope checks")
    left,right = mask[y-dy,x-dx],mask[y+dy,x+dx]
    a = np.where(left,z[y-dy,x-dx],here)
    b = np.where(right,z[y+dy,x+dx],here)
    return (b-a)*np.where(left&right,.5,1.),left|right


def directions(z,mask,x,y,camera):
    """Centred in the interior, one-sided at the silhouette, no depth extension."""
    u,v = camera.center
    s,k = camera.scale,camera.inverse_distance
    a,good_x = rise(z,mask,x,y,1,0)
    b,good_y = rise(z,mask,x,y,0,1)
    w = 1.-k*(z[y,x]+(x-u)*a+(y-v)*b)
    valid = good_x&good_y
    return unit(np.column_stack((-s*a,s*b,w))).astype("f"),valid
