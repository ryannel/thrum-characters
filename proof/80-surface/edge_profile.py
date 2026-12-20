"""Evaluate thickness at silhouettes without a landmark or semantic class."""
import numpy as np


def edge_occupancy(mask,scale,distances,axis=0):
    """Measure occupied chord length inward from the two observed extremes."""
    if axis not in (0,1) or mask.ndim!=2 or scale<=0. or not np.any(mask):
        raise ValueError('Need a non-empty silhouette, scale and axis')
    lengths=mask.sum(axis=axis)
    y=np.flatnonzero(lengths)
    extent=(y[0],y[-1])
    counts=[]
    positions=np.arange(len(lengths))
    for sign,x in zip((1,-1),extent):
        u=x+sign*np.asarray(distances)*scale
        counts.append(np.interp(u,positions,lengths,left=0.,right=0.)/scale)
    return np.array(extent)/scale,np.stack(counts)


def compare_shapes(masks,scale,distances,axis=0):
    """Shape-only error. Also retain absolute edge offsets at the same time."""
    values=[edge_occupancy(x,scale,distances,axis) for x in masks]
    extent,profile=values[0]
    return [dict(shiftsMm=(x-extent).tolist(),lengthsMm=y.tolist(),
                 residualMm=(y-profile).tolist()) for x,y in values]

