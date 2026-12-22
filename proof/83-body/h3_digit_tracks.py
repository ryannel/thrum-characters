"""Trace visible finger overlaps on a registered front. No wider fields here."""
from dataclasses import dataclass

import numpy as np

from h3_capture_fit import REGIONS, SIZE, crop_pair
from h3_front_occlusion import Track
from h3_front_transfer import fuse, sample


@dataclass
class Window:
    part: str
    box: tuple
    normal: np.ndarray
    raw_z: np.ndarray
    valid: np.ndarray
    shape: tuple
    size: tuple

    def __post_init__(self):
        a,b,c,d = self.box
        if not (0<=a<c<=self.size[0] and 0<=b<d<=self.size[1] and
                self.normal.shape==self.raw_z.shape+(3,) and
                self.valid.shape==self.raw_z.shape and self.valid.dtype==bool and
                len(self.shape)==2 and min(self.shape)>0):
            raise ValueError("Check registered hand window")

    def read(self, source, x, y):
        """Map centres of the fitted chart to the original network window."""
        a,b,c,d = self.box
        h,w = self.shape
        u = ((x+.5)*(self.size[0]/w)-a)*(source.shape[1]/(c-a))-.5
        v = ((y+.5)*(self.size[1]/h)-b)*(source.shape[0]/(d-b))-.5
        return sample(source,np.asarray(u,"f")[None],np.broadcast_to(v,u.shape).astype("f")[None])[0]

    def bounds(self):
        return np.ceil(np.tile(self.shape[::-1],2)*(np.array(self.box)/np.tile(self.size,2))-.5).astype(int)


def windows(solver, view):
    for part in ("hand0","hand1"):
        n,_,box = solver.turn(part)
        suffix = REGIONS[part][0]
        bounds,_,local,mask,*_ = crop_pair(solver.folder,solver.data,solver.window,suffix)
        if tuple(box)!=tuple(bounds):
            raise ValueError("Different colour and sensor windows")
        yield Window(part,tuple(box),n,local[1],mask,view.z.shape,SIZE)


def details(view, fields):
    """Use a fine prediction only inside the common support and angle limit."""
    target = view.normal.copy()
    for field in fields:
        a,b,c,d = field.bounds()
        y,x = np.nonzero(view.valid[b:d,a:c])
        x,y = x+a,y+b
        keep = field.read(field.valid.astype("f"),x,y)>.5
        x,y = x[keep],y[keep]
        other = field.read(field.normal,x,y)
        target[y,x] = fuse(view.normal[y,x][None],other[None],np.ones((1,len(x))))[0]
    return target


def gaps(foreground, bounds):
    """Top of a background run flanked by foreground on both sides."""
    x0,y0,x1,y1 = bounds
    seen = []
    for y in range(y0+2,y1):
        col = np.flatnonzero(~foreground[y,x0:x1])+x0
        for line in np.split(col,np.flatnonzero(np.diff(col)>1)+1):
            if (not len(line) or line[0]==x0 or line[-1]==x1-1
                    or not foreground[y-1,line].all()):
                continue
            x = float(line.mean())
            if not any(y-j<=5 and abs(i-x)<7 for i,j in seen):
                seen.append((x,y))
    return seen


def follow(field, x0, y0, *, steps=50):
    """Follow opposing side slopes upwards at half-row spacing.

    Require a sustained turn and a consistent *order* across the contact.
    The local pointmap is positive away from the camera. Its range scale
    and offset differ from the front and never enter the height solve.
    """
    if steps<20 or steps%2:
        raise ValueError("Expected complete rows for the trace")
    x = x0
    values = []
    for t in range(1,steps+1):
        y = y0-.5*t
        test = np.arange(-6,7)/4+x
        left = field.read(field.normal,test-.85,y)
        right = field.read(field.normal,test+.85,y)
        jump = left[:,0]-right[:,0]
        best = np.argmax(jump-.17*(test-x)**2)
        x = test[best]
        chord = field.read(field.raw_z,np.array([x-3.,x+3.]),y)
        values.append([x,jump[best],chord[0]-chord[1]])
    trace = np.asarray(values)
    strength = float(np.median(trace[:20,1]))
    if not np.isfinite(trace).all() or strength<.9:
        return None
    length = next((i for i in range(12,steps,2) if np.mean(trace[i-4:i,1])<.67),steps)
    x,_,delta = trace[:length].T
    side = int(np.sign(np.median(delta)))
    votes = int(np.sum(side*delta>0))
    if not side or votes<.9*length:
        return None
    # Fit the *position* of the transition. The last sample belongs at
    # the existing opening. All measured heights and directions stay raw.
    t = np.linspace(0,1,len(x)+1)
    design = np.array([t,t**2,t**3]).T
    fit = design @ np.linalg.lstsq(design,np.r_[0.,x-x0],rcond=None)[0]+x0
    track = Track(y0-length//2,y0,fit[::-2],side)
    return track,dict(part=field.part,xy=[x0,int(y0)],jump=round(strength,4),
                      side=side,votes=votes,readings=length)


def locate(view, fields):
    found = []
    for field in fields:
        if field.shape!=view.foreground.shape:
            raise ValueError("Changed front chart")
        for x,y in gaps(view.foreground,field.bounds()):
            result = follow(field,x,y)
            if result is not None:
                found.append(result)
    if not found:
        raise ValueError("No matching overlaps")
    return found
