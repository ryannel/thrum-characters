"""Bound the continuous head and neck arcs used in the private viewer.

Each segment is a single-axis rest-to-pose turn. Easing changes its speed,
never the set of angles. In head coordinates, vertices attached to the Head
joint are stationary. A bound on the second derivative of each remaining
vertex bounds its distance from the linear chord between two poses. Apply
that error as a conservative margin in the project's swept triangle test.
"""
import argparse
import time
from scipy.spatial.transform import Rotation
from common import HERE,ROOT,CACHE,read,sha,save,np
from clay.verify import Rig,POSES
from compare import check_export
from sculpt.sockets import outside
from swept import contacts


def length(v):
    return np.linalg.norm(v,axis=-1)


def cross_bounds(lo,hi,t,maximum,rest):
    """Bound the twice-area on a true arc by enclosing the chord cross product."""
    a,b,c = lo[t].transpose(1,0,2)
    d,e,f = hi[t].transpose(1,0,2)
    u,v,x,y = b-a,c-a,e-d,f-d
    # The chord triangle cross product is a quadratic Bezier curve.
    terms = np.stack((np.cross(u,v),.5*(np.cross(u,y)+np.cross(x,v)),np.cross(x,y)))
    axis = terms[0]/length(terms[0])[:,None]
    proj = (terms*axis).sum(2)
    p,q,r = maximum[t].T
    # Endpoint interpolation errors bound both perturbed edge vectors.
    error = (p+q)*np.maximum(length(v),length(y))+(p+r)*np.maximum(length(u),length(x))+(p+q)*(p+r)
    lower = float(((proj.min(0)-error)/rest).min())
    upper = float(((length(terms).max(0)+error)/rest).max())
    return lower,upper


def moving(rig,part):
    v,_ = rig.parts[part]
    H,N = (rig.centers[k]*1000. for k in ('Head','Neck'))
    h,n = (rig.weights[part][k] for k in ('Head','Neck'))
    rest = 1.-h-n
    fixed = (h==1.)&(n==0.)
    # In head coordinates, H-only points stay constant, N-only points
    # rotate about H at -0.62 and the rest term has speeds -1 and -0.62.
    accel = .62**2*(abs(n)*length(v-H)+abs(rest)*length(H-N))+abs(rest)*length(v-N)
    def pose(angles):
        rotation = lambda frac:Rotation.from_euler('YXZ',frac*np.array(angles),degrees=True).as_matrix()
        posed = rig.pose(part,angles)
        center = N+rotation(.38)@(H-N)
        local = (posed-center)@rotation(1.)+H
        assert np.allclose(local[fixed],v[fixed],atol=1.e-9,rtol=0.)
        local[fixed] = v[fixed]
        return local
    return fixed,accel,pose


def certify(path,*,max_step=3.):
    rig = Rig(path)
    v,t = rig.parts['Skin']
    eye,te = rig.parts['Eyes']
    fixed,accel,pose = moving(rig,'Skin')
    if not moving(rig,'Eyes')[0].all():
        raise ValueError('Expected rigid head inserts')
    with np.load(path.with_name('cage.npz'),allow_pickle=False) as data:
        ext = outside(data['body'],t)
    # Match the existing HM08 swept head-and-neck test, and count the
    # number of faces excluded below this physical cut.
    use = t[v[t,1].min(1)>-148.]
    ext = ext[v[ext,1].min(1)>-148.]
    stationary = fixed[use].all(1)
    still,turn = use[stationary],use[~stationary]
    rims = ext[fixed[ext].all(1)]
    rotating = ext[~fixed[ext].all(1)]
    eye_index = te+len(v)
    ids = np.unique(turn)
    # No static pair can acquire a new contact in the co-moving frame.
    selfhits = contacts([v],use,[[0,0]])[0]
    contact = contacts([np.vstack((v,eye))],np.vstack((rims,eye_index)),[[0,0]],len(rims),tree=True)[0]
    info = dict(glb=sha(path),checker=sha(ROOT/'pipeline/swept.cpp'),viewer=sha(HERE/'viewer.js'),
        cutMm=-148.,totalSkin=len(t),outsidePatch=len(t)-len(use),skinRigid=len(still),skinMoving=len(turn),
        outerRigid=len(rims),outerMoving=len(rotating),eyes=len(te),skinStaticContacts=int(selfhits.sum()),
        eyeStaticContacts=int(contact.sum()),maxStepDegrees=max_step,arcs={})
    assert not selfhits.any() and not contact.any()
    a,b,c = v[turn].transpose(1,0,2)
    rest = length(np.cross(b-a,c-a))
    ts = np.vstack((still,turn))
    eye_pair = np.vstack([eye_index,rotating])
    for key,angles in POSES.items():
        if key=='Rest':
            continue
        assert np.count_nonzero(angles)==1
        radius = float(length(angles))
        count = int(np.ceil(radius/max_step))
        stats = dict(angles=list(angles),trianglesChecked=0,chords=0,subdivisions=0,
                     maximumChordBoundMm=0.,areaLower=1.,areaUpper=1.,unresolved=[])
        def check(left,right,A,B,remaining):
            error = (accel/8.)*np.deg2rad(right-left)**2
            # One bound per vertex for the cross products. The collision
            # proof uses a coarser worst-case bound for all moving vertices.
            margin = float(error[ids].max())+1.e-9
            small,big = cross_bounds(A,B,turn,error,rest)
            selfhit = contacts([A,B],turn,[[0,1]],margin=2*margin)[0]
            clash = contacts([A,B],ts,[[0,1]],len(still),margin,tree=True)[0]
            e = contacts([np.vstack((w,eye)) for w in (A,B)],eye_pair,[[0,1]],len(te),margin,tree=True)[0]
            failed = small<=0 or selfhit.any() or clash.any() or e.any()
            if failed and remaining>0:
                value = .5*(left+right)
                C = pose(np.asarray(angles)*(value/radius))
                stats['subdivisions'] += 1
                check(left,value,A,C,remaining-1)
                check(value,right,C,B,remaining-1)
                return
            stats['chords'] += 1
            stats['trianglesChecked'] += len(turn)
            stats['areaLower'] = min(stats['areaLower'],small)
            stats['areaUpper'] = max(stats['areaUpper'],big)
            stats['maximumChordBoundMm'] = max(stats['maximumChordBoundMm'],margin)
            if failed:
                stats['unresolved'].append(dict(degrees=[left,right],areaLower=small,
                  movingSelf=int(selfhit.sum()),movingStatic=int(clash.sum()),eye=int(e.sum())))
        before = v
        for j in range(1,count+1):
            after = pose(np.array(angles)*j/count)
            check(radius*(j-1)/count,radius*j/count,before,after,3)
            before = after
        info['arcs'][key] = stats
        print(key,stats['chords'],'chords, unresolved',len(stats['unresolved']),
              'area ratios',round(stats['areaLower'],4),round(stats['areaUpper'],4),flush=True)
    info['passed'] = all(not v['unresolved'] for v in info['arcs'].values())
    return info


def run(name,method):
    print(name,method,flush=True)
    start = time.monotonic()
    path = check_export(name,method)
    report = certify(path)
    report['elapsed'] = time.monotonic()-start
    save(HERE/name/'sweeps'/(method+'.json'),report)
    print('Passed',report['passed'],'seconds',round(report['elapsed'],2),flush=True)
    assert report['passed']


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('tasks',nargs='*')
    tasks = args.parse_args().tasks
    if not tasks:
        from experiment import SOURCES,variants
        tasks = [name+'/'+method+'-checked' for name in SOURCES for method in variants(name)]
    for item in tasks:
        run(*item.split('/'))
