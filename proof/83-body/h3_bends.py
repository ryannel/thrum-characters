"""Count sharp folds on a reloaded mesh, including hidden surfaces."""
import numpy as np
from h3_closure import read_mesh,read_build,HOME
from depth.rays import face_geometry


def bends(model,*,degrees=50):
    """Report total length of sharp interior edges. Exclude open borders.

    Compare variants on the same sampling density. A real narrow feature
    may contribute to this measure. Inspect a marked region before deciding.
    """
    t=model.faces
    n=len(model.xyz)
    a=t.ravel().astype(np.int64)
    b=np.roll(t,-1,axis=1).ravel()
    code=np.minimum(a,b)*n+np.maximum(a,b)
    order=np.argsort(code,kind='stable')
    keys=code[order]
    if np.any(keys[2:]==keys[:-2]):
        raise ValueError('Nonmanifold edge')
    sides=np.flatnonzero(keys[1:]==keys[:-1])
    i,j=order[sides],order[sides+1]
    if not np.array_equal(a[i],b[j]):
        raise ValueError('Inconsistent winding')
    normal,_=face_geometry(model.xyz,t)
    cosine=np.einsum('ij,ij->i',normal[i//3],normal[j//3])
    selected=i[cosine<np.cos(np.radians(degrees))]
    p,q=model.xyz[a[selected]],model.xyz[b[selected]]
    length=np.linalg.norm(p-q,axis=1)
    x,y,z=((p+q)*.5).T
    masks=dict(head=y>.57,trunk=(np.abs(x)<.20)&(y<=.57)&(y>-.14),
               feet=y<-.67,legs=(y>=-.67)&(y<=-.14),
               arms=(np.abs(x)>=.20)&(y<=.57)&(y>-.14))
    return dict(angle=degrees,count=len(selected),metres=float(length.sum()),
                byRegion={k:float(length[ok].sum()) for k,ok in masks.items()})


def inspect(token):
    b=bends(read_mesh(HOME,read_build(HOME,token)))
    print(token[:10],b['count'],round(b['metres'],3),
          {k:round(value,3) for k,value in b['byRegion'].items()},flush=True)


if __name__=='__main__':
    import sys
    for token in sys.argv[1:]:inspect(token)
