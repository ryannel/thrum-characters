"""An alternative to stretching one triangle across an underarm colour edge."""
from dataclasses import replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from h3_grazing_fit import available, unit, resize, normalize, registered, repeated_depth
from h3_colour import pigment
from h3_front_folds import anchor_faces
import h3_front_occlusion as fold
from depth.rays import face_geometry
from depth.integration import bank, dihedral, projective


def follow(score, goal):
    """Trace one continuous path to the silhouette, at most one column per row."""
    if (score.ndim!=2 or len(score)<8 or score.shape[1]<5 or
            not np.isfinite(score).all() or np.any((score<0.)|(score>1.)) or
            not 1<=goal<score.shape[1]-1):
        raise ValueError("Check overlap scores and endpoint")
    # Discard both outer columns. Every usable point has two neighbours.
    total = score.copy()
    total[:,[0,-1]] = -20.
    steps = np.zeros_like(score,dtype=int)
    for i in range(1,len(score)):
        choices = np.stack((total[i-1,:-2]-.12,total[i-1,1:-1],total[i-1,2:]-.12))
        steps[i,1:-1] = choices.argmax(axis=0)-1
        total[i,1:-1] += choices.max(axis=0)
    line = np.zeros(len(score),dtype=int)
    line[-1] = goal
    for i in range(len(score)-1,0,-1):
        line[i-1] = line[i]+steps[i,line[i]]
    strength = score[np.arange(len(score)),line]
    run = np.flatnonzero(ndimage.uniform_filter1d(strength,6)>.15)
    if not len(run):
        raise ValueError("No sustained colour and depth change")
    start = int(run[0])
    if len(line)-start<24 or (strength[start:]>.15).mean()<.75:
        raise ValueError("Insufficient independent rows for an overlap")
    return line,strength,start


def path(mask, mean, rgb, joints, side):
    """Trace towards the outside on each side using only the photo and mean."""
    if (side not in (-1,1) or mask.ndim!=2 or mask.dtype!=bool or
            mean.shape!=mask.shape or rgb.shape!=mask.shape+(3,)):
        raise ValueError("Different source domains")
    span = abs(joints[5,0]-joints[6,0])
    cx,cy = joints[5:7,:2][np.argmax(side*joints[5:7,0])]
    if not 64.<span<mask.shape[1] or not np.isfinite([cx,cy]).all():
        raise ValueError("Unusable shoulder span")
    rows = np.arange(round(cy+.12*span),round(cy+.47*span))
    cols = round(cx)+side*np.arange(-round(span/8.),round(span/8.))
    if rows.min()<0 or rows.max()>=len(mask) or cols.min()<0 or cols.max()>=mask.shape[1]:
        raise ValueError("Clipped shoulder")
    xx,yy = np.meshgrid(cols,rows)
    gap = ~mask[yy,xx]
    holes = np.flatnonzero(gap.any(axis=1))
    if not len(holes):
        raise ValueError("No visible arm separation")
    begin = int(holes[0])
    window = gap[begin:begin+round(.1*span)]
    if not window.any(axis=1).all():
        raise ValueError("Broken arm opening")
    end = begin+int(np.argmin(np.argmax(window,axis=1)))
    goal = int(np.argmax(gap[end]))
    x,y = xx[:end+1],yy[:end+1]
    skin = mask[y,x]&~pigment(rgb)[y,x]
    light = rgb[y,x].mean(axis=-1)
    pairs = skin[:,1:]&skin[:,:-1]&(light[:,1:]<205)&(light[:,:-1]<205)
    drop = np.maximum(-np.diff(mean[y,x],axis=1)*1.e3,0.)
    colour = -np.diff(light,axis=1)
    score = pairs*np.clip((colour-2.)/18.,0.,1.)*np.clip((drop-1.)/2.,0.,1.)
    score *= .25+.75*np.clip(drop/9.,0.,1.)
    score[:,[0,-1]] = 0.
    line,quality,start = follow(score,goal-1)
    # Locate each turn within its pixel interval. Fit the one-dimensional
    # curve, without changing any source normal or depth.
    window = line[:,None]+np.arange(-1,2)
    j = np.arange(len(line))
    local = score[j[:,None],window]
    u = cols[line]+.5*side
    values = u+side*(local[:,2]-local[:,0])/(1.e-7+local.sum(axis=1))
    w = np.maximum(.002,quality)
    w[-1] = 3.
    values[-1] = u[-1]+.5*side
    D = np.diff(np.eye(len(values)),n=2,axis=0)
    fit = np.linalg.solve(np.diag(w)+14*D.T@D,w*values)
    good = quality[start:]>.15
    track = fold.Track(int(rows[start]),int(rows[end]+1),np.r_[fit[start:],fit[-1]+side*.5],-side)
    note = dict(rows=len(good),paired=int(good.sum()),start=track.start,end=track.end,
                dropMm=round(float(np.median(drop[j,line][start:][good])),4),
                contrast=round(float(np.median(colour[j,line][start:][good])),3))
    return track,note

def fields(study):
    view,mask = study.trial.view,study.contact
    mean = repeated_depth(study.solver,view)
    raw = normalize(resize(study.solver.standard.normal,mask.shape))
    usable,directions = available(view.camera,mask,view.valid,view.normal,raw)
    traces = [path(mask,mean,study.photo.rgb,study.photo.joints,side) for side in (-1,1)]
    return mean,usable,directions,traces


def local(view, chart, triangles, count, data, track, split):
    """Fit the same two neighbourhoods, changing only the connectivity."""
    cam = view.camera
    mean,valid,directions,_ = data
    near = track.distance(*chart[:,:2].T)<15.
    affected = near[triangles].any(axis=1)
    ids,reverse = np.unique(triangles[affected],return_inverse=True)
    faces = reverse.reshape(-1,3)
    patch = chart[ids]
    if split:
        p,tri,owners,pairs,tip = fold.split_faces(patch,faces,patch[:,:2],track)
    else:
        p,tri,owners = patch,faces,np.empty(0,dtype=int)
        pairs,tip = np.empty((0,2),dtype=int),None
    xy,prior = p[:,:2],p[:,2]
    u,v = xy.T
    distance = track.distance(u,v)
    x,y = np.rint(xy).astype(int).T
    sampled = np.r_[ids<count,np.zeros(len(owners),dtype=bool)]
    measured = sampled&view.valid[y,x]
    good = np.flatnonzero(sampled&valid[y,x])
    if not len(good):
        raise ValueError("No direction near the overlap")
    # New points can only borrow normals on their own side. Their heights
    # are unknown. Neither observations nor support tags are added.
    _,closest = cKDTree(xy[good]).query(xy)
    proxy = good[closest]
    if split:
        side = track.signed(*patch[:,:2].T)>0
        for sign in (False,True):
            source = good[side[good]==sign]
            new = len(ids)+np.flatnonzero(side[owners]==sign)
            if not len(source):
                raise ValueError("No visible support on this bank")
            _,neighbour = cKDTree(xy[source]).query(xy[new])
            proxy[new] = source[neighbour]
    axis = directions[y[proxy],x[proxy]].astype(float)
    target = unit(axis[tri].sum(axis=1))
    original = face_geometry(cam.unproject(p),tri)[0]
    outside = np.clip((distance[tri].mean(axis=1)-6.)/7.,0.,1.)
    target = unit(target*(1.-outside[:,None])+original*outside[:,None])
    depth,single,seed = prior.copy(),prior.copy(),prior.copy()
    depth[measured] = mean[y[measured],x[measured]]
    single[measured] = view.z[y[measured],x[measured]]
    seed[len(ids):] = seed[owners]
    confidence = np.where(measured,1.,.04)
    confidence[len(ids):] = .0001
    retain = .25*np.clip((distance-1.)/8.,0.,1.)
    reference = retain*prior+(1.-retain)*depth
    planes = projective.objective(xy,tri,cam,seed,reference,single,confidence,
                                  target,length=.022,gain=12.)
    planes.motion *= .02
    mismatch = np.linalg.norm(target-original,axis=1)
    planes.area *= np.minimum(1.,np.deg2rad(7.)/np.maximum(.01,mismatch))
    term = dihedral.preserve(planes,12.,floor=1.2)
    op = bank.bending(xy,pairs,tip) if split else None
    free = distance<14.
    z,costs = bank.Local(term,free,op,.08).solve(12)
    points = cam.unproject(np.column_stack([xy,z])).astype("f").astype(float)
    note = dict(added=len(owners),steps=len(costs)-1,free=int(free.sum()))
    if split:
        gap = track.side*(points[pairs[:,1],2]-points[pairs[:,0],2])
        if not (gap>0.).all():
            raise ValueError("Near and far surface order reversed")
        note["gapMm"] = np.percentile(1000.*gap,[0,50,100]).round(5).tolist()
    return affected,ids,tri,points,free,note


def solve(study, mesh, marks, data, key):
    """Keep the original grid and all existing sampling decisions."""
    if key not in ("continuous","separate"):
        raise ValueError("Unknown overlap trial")
    split = key=="separate"
    view,mask = study.trial.view,study.contact
    chart = registered(view.camera,mesh.xyz,mask)
    count = int(mask.sum())
    chart[:count,:2] = np.column_stack(np.nonzero(mask)[::-1])
    unused = np.ones(len(mesh.faces),bool)
    xyz = mesh.xyz.copy()
    report,extra = {},[]
    for name,(track,explanation) in zip(("left","right"),data[3],strict=True):
        affected,ids,tri,points,free,stats = local(view,chart,mesh.faces,count,data,track,split)
        if not unused[affected].all():
            raise ValueError("Overlapping arm fixtures")
        unused[affected] = False
        active = free[:len(ids)]
        xyz[ids[active]] = points[:len(ids)][active]
        if split:
            update = np.r_[ids,np.arange(len(xyz),len(xyz)+stats["added"])]
            extra.append(update[tri])
            xyz = np.vstack([xyz,points[len(ids):]])
        report[name] = dict(explanation,**stats)
    faces = mesh.faces
    if split:
        faces = anchor_faces(np.vstack([faces[unused],*extra]).astype(faces.dtype),count,len(mesh.xyz))
    added = len(xyz)-len(mesh.xyz)
    result = replace(mesh,xyz=xyz,faces=faces,prior=np.pad(mesh.prior,(0,added)))
    field = np.zeros_like(view.z)
    field[mask] = xyz[:count,2]
    return result,np.pad(marks,(0,added)),field,report
