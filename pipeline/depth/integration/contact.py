"""Separate a diagonal foreground bridge without changing projected coverage."""
from collections import Counter

import numpy as np


def diagonal(mask, x, y):
    """Direction to the next background pixel after a single-point opening."""
    if (mask.ndim!=2 or mask.dtype!=bool or not 1<=x<mask.shape[1]-1 or
            not 1<=y<mask.shape[0]-1 or mask[y,x]):
        raise ValueError("Expected an interior background sample")
    if not mask[y+1,x]:
        return 0
    steps = [d for d in (-1,1) if not mask[y+1,x+d]]
    if len(steps)!=1 or not mask[y-1:y+1,x-1:x+2].sum()==5:
        raise ValueError("Ambiguous diagonal contact")
    return steps[0]


def separate(xyz, faces, xy, x, y, step):
    """Split the strip joining the foreground corners inside one camera cell.

    Opposite background corners are open. Intersect the other diagonal
    (the one connecting the two openings) with the actual triangulation.
    Create two coincident positions at each crossing for independent Z.
    The returned owner of each position is a vertex on its own side.
    """
    if step not in (-1,1) or xy.shape!=(len(xyz),2):
        raise ValueError("Check diagonal and projection")
    dx,dy = (xy-[x,y]).T
    eps = 1.e-3
    inside = (dy>=-eps)&(dy<=1+eps)&(dx*step>=-eps)&(dx*step<=1+eps)
    cells = np.flatnonzero(inside[faces].all(axis=1))
    value = dx-step*dy
    phi = value[faces[cells]]
    mixed = cells[(phi.min(axis=1)<0)&(phi.max(axis=1)>0)]
    if not len(mixed):
        raise ValueError("No crossing inside cell")
    edges,used = {},Counter()
    owners,new,after = [],[],[]
    for f in faces[mixed]:
        banks = [[],[]]
        for i,j in zip(f,np.roll(f,-1),strict=True):
            banks[int(value[i]>0)].append(i)
            if value[i]*value[j]>0:
                continue
            a,b = sorted((int(i),int(j)),key=lambda a:value[a])
            if not value[a]<0<value[b]:
                raise ValueError("Crossing at an existing vertex")
            edge = (a,b)
            if edge not in edges:
                k = len(xyz)+len(new)
                p = xyz[a]+(value[a]/(value[a]-value[b]))*(xyz[b]-xyz[a])
                new.extend([p,p])
                owners.extend(edge)
                edges[edge] = (k,k+1)
            used[edge] += 1
            for bank,idx in zip(banks,edges[edge],strict=True):
                bank.append(idx)
        for bank in banks:
            if len(bank) not in (3,4):
                raise ValueError("Expected one split triangle")
            after.extend((bank[0],bank[i],bank[i+1]) for i in range(1,len(bank)-1))
    ends = [edge for edge,n in used.items() if n==1]
    if len(ends)!=2 or max(used.values())!=2:
        raise ValueError("Expected one diagonal strip")
    for a,b in ends:
        if np.sum((faces==a).any(axis=1)&(faces==b).any(axis=1))!=1:
            raise ValueError("Both ends must reach an existing boundary")
    keep = np.ones(len(faces),bool)
    keep[mixed] = False
    triangles = np.vstack([faces[keep],np.asarray(after,dtype=faces.dtype)])
    return np.vstack([xyz,new]),triangles,np.asarray(owners),np.asarray(list(edges.values()))
