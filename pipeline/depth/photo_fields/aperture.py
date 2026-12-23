"""Audit small islands of backdrop at the ends of photographed finger gaps."""
import cv2
import numpy as np
from scipy import ndimage


def trace(rgb,prior,boxes):
    """Open a narrow gap only where a continuous RGB path reaches the exterior.

    Restricted to the neutral backdrop of the covered front. Keep the prior
    and the changed-pixel layer. Never add normal or depth samples.
    """
    if prior.ndim!=2 or prior.dtype!=bool or rgb.shape!=(*prior.shape,3) or rgb.dtype!=np.uint8:
        raise ValueError("Check colour image and silhouette")
    out = prior.copy()
    report = []
    _,labels,stats,_ = cv2.connectedComponentsWithStats((~prior).astype("uint8"),connectivity=4)
    for k,(x,y,w,h,n) in enumerate(stats):
        if not k or not 8<=n<=100 or max(w,h)>15:
            continue
        i,j = int(y+h//2),int(x+w//2)
        if not any(a<=j-44 and j+45<=c and b<=i-44 and i+45<=d for a,b,c,d in boxes):
            continue
        old = prior[i-44:i+45,j-44:j+45]
        roi = rgb[i-44:i+45,j-44:j+45].astype(float)
        u,v = np.indices(old.shape)-44
        radius = np.hypot(u,v)
        core = old&(radius<23)
        if not core.any():
            continue
        # The dark side of a finger gives a strong contrast at a web.
        dark = core&(roi[:,:,1]<np.percentile(roi[core,1],25))
        if not dark.any():
            continue
        fg = np.median(roi[dark],0)
        bg = np.median(roi[labels[i-44:i+45,j-44:j+45]==k],0)
        delta = bg-fg
        if bg[1]<180 or max(bg)-min(bg)>28 or delta[1]<50 or delta[2]-delta[0]<28:
            continue
        projection = ((roi-fg)*delta).sum(2)/(delta@delta)
        warmth = (fg[0]-fg[2]-(roi[:,:,0]-roi[:,:,2]))/(delta[2]-delta[0])
        like = (.66*warmth+.34*projection>.57)&(roi[:,:,1]>=bg[1]-22)
        allowed = ~old|((radius<23)&like)
        reach = ndimage.binary_propagation((~old)&(radius>29),mask=allowed)
        changed = reach&old
        if (not changed.any() or changed.sum()>200 or radius[changed].max()>=22 or
                not np.all(reach[labels[i-44:i+45,j-44:j+45]==k])):
            continue
        out[i-44:i+45,j-44:j+45][changed] = False
        report.append(dict(seed=[j,i],initial=int(n),opened=int(changed.sum()),
                           backdrop=bg.tolist(),bank=fg.tolist(),median=np.median(roi[changed],0).tolist()))
    return out,report
