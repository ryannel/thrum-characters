"""Recover a short missing section of the lining after contact constraints.

A tooth can pin one diagonal of the strip. A safe fit of the complete
strip can then leave a diagonal sightline at one end of the opening. Use
only the already moving part. Test the exposed tip independently of the
angle at its centre, and keep checking the other cameras during the fit.
"""
import numpy as np
from scipy.stats import qmc
from corner_check import TIP_MM,MIN_SUPPORT_MM,OPEN_TURNS,tip_limit
from lining_clearance import Clearance,active_paths,paths
from lining_section import coverage
from lining_visibility import preserves,RATE
from spread_vowel import posed
from voice_lining import inner_sweep,row_clearance,Sweep,GAP_MM
from buccal import camera,crosses_skin,opening
from raster import raster


def alternatives(rail,main,allowed,samples=11):
    """Lean and raise the existing roll, following its fitted crest."""
    side,_,nodes,u=rail
    drive=np.maximum(0.,main[nodes,2])*allowed
    if not drive.any():return
    drive/=drive.max()
    center=np.average(u,weights=drive)
    spread=np.sqrt(np.average((u-center)**2,weights=drive))
    if spread<.5:return
    at=(u-center)/spread
    # Use a fixed low-discrepancy sequence in local coordinates. Clamp the
    # whole field together so it cannot change the extent of the fold.
    for q in qmc.Sobol(d=12,scramble=True,seed=36).random_base2(samples):
        offset=at-2.*(q[0]-.5)
        taper=np.exp(-.5*(offset/(.3+1.6*q[1]))**2)
        across=np.array([.15+1.35*q[3],1.,.15+1.35*q[4]])
        taper*=drive**(.45+1.3*q[5])*across
        amp=TIP_MM*(.04+.9*q[2]**1.25)
        depth=1.+(.5-q[6])*2.*at
        height=(1.5-2.5*q[7])+(.5-q[8])*1.9*at+(q[11]-.5)*.8*at**2
        outward=1.6-2.*q[9]+(q[10]-.5)*1.5*at
        step=taper[...,None]*np.stack((side*outward,height,depth),2)
        yield step*(amp/max(1.,np.linalg.norm(step,axis=2).max()))


def variations(rail,main,allowed,pool,iteration,samples=8):
    """Refine the best supported solutions in their own local frame."""
    side,_,nodes,u=rail
    drive=np.maximum(0.,main[nodes,2])*allowed
    if not drive.any() or not len(pool):return
    drive/=drive.max()
    seq=qmc.Sobol(d=13,scramble=True,seed=30+iteration).random_base2(samples)
    for j,q in enumerate(seq):
        origin=pool[j%len(pool)]
        delta=pool[int(q[0]*len(pool))]-origin
        move=origin+delta*q[1]**2
        w=np.linalg.norm(move,axis=2)
        if not w.any():continue
        center=np.average(u,weights=w)
        extent=np.sqrt(np.average((u-center)**2,weights=w))
        at=(u-center)/max(.5,extent)
        offset=(at-(q[2]-.5)*3.)/(.42+1.5*q[3])
        taper=np.exp(-.5*offset**2)*[.5*q[4],1.,.5*q[5]]*drive**.52
        axis=2*q[6:9]-1.+(2.*q[9:12]-1.)*np.clip(offset,-2.,2.)[...,None]
        axis[...,0]*=-side
        amp=TIP_MM*(.04+q[12]**2*.32)*(.76**iteration)
        step=(move+amp*taper[...,None]*axis)*allowed[...,None]
        yield step*min(1.,TIP_MM/max(1.e-8,np.linalg.norm(step,axis=2).max()))


def views(meshes,rail,pivots,j,w,rate):
    """Separate support on this side from an actual gap through the head.

    Moving a fold to block more rays can switch the nearest *unbacked*
    tooth from one molar to the next. The gap visible from outside is
    measured with both halves in the depth buffer. Track every near-side
    ray at the tip as well, so the far cheek cannot certify a repair.
    """
    side,_,nodes,_=rail
    center=pivots(w)[j]
    parts=posed(meshes,w)
    v,t=parts['Mouth']
    mobile=np.isin(t,nodes).any(1)
    fixed={**parts,'Mouth':(v,t[~mobile])}
    def project(p,tri):
        x,y,z=(p-center).T
        coords=np.c_[14.-z,17.-y,side*p[:,0]]*[rate,rate,1.]
        return raster(coords,tri,24*rate,36*rate)[2]
    face,tri=parts['Face']
    near=tri[(side*face[tri,0]>0.).any(1)]
    if not len(near) or not mobile.any():return
    aperture=opening(project(face,near)>-9999.)
    measure=row_clearance(aperture,rate,tip_mm=TIP_MM)
    direct=camera(parts,center,side,False,rate)
    if not measure or not direct:return
    head,_,_,fields,_=direct
    rest=np.maximum.reduce([project(p,f) for p,f in fixed.values()])
    surface=v.copy()
    strip=t[mobile]
    base=np.maximum(rest,project(v,strip))
    current=aperture&(base<0.)
    visible=aperture&(base<-9999.)

    def check(move,report=False):
        surface[nodes]=v[nodes]+move
        if not report:return -100. if crosses_skin(fields['Face'],head(surface,strip),rate,center) else 0.
        depth=np.maximum(rest,project(surface,strip))
        a=measure(aperture&(depth<0.),current)
        b=measure(aperture&(depth<-9999.),visible)
        return (*a,*b)
    return check


def readings(seq,hooks,key,d):
    return np.array([f(w.get(key,0.)*d,True) for w,f in zip(seq,hooks)])


def profile_loss(r):
    # A missing outer patch and a hollow directly behind the knot cause
    # different defects. Do not trade one away by averaging the frames.
    maximum=np.array([tip_limit(a)/a for a in r[:,3]])
    return np.maximum(r[:,0]-maximum,0.)+np.maximum(MIN_SUPPORT_MM-r[:,1],0.)/TIP_MM


def supports(a,b):
    # Protect every previously supported ray in the last 5 mm of every
    # row. Keep the two widths independently. The nearest open *row*
    # can switch between molars when one existing slit closes, so rank
    # reversals separately from a new sightline.
    return not b[4] and not b[9] and b[1]>=min(2.6,a[1]) and b[6]>=min(2.6,a[6])


def layers_for(meshes,family,active,steps,key):
    if family=='A':
        return list(inner_sweep(meshes,active,steps,lambda w:w.get(key,0.)))
    frames,links,_=active_paths([family],steps)
    guard=Clearance(meshes,frames,links,active,margin=GAP_MM)
    return [(guard,np.array([[w.get(key,0.)] for w in frames]),guard.test().any(0))]


def residual(before,after,rate):
    """Report each lack of support in pixel units. Zero is feasible."""
    gap=profile_loss(after)*after[:,3]*rate**2
    new=after[:,4]+after[:,9]
    short=np.maximum(0.,np.minimum(2.6,before[:,[1,6]])-after[:,[1,6]])*rate
    return float(gap.sum()+new.sum()+short.sum())


def hidden(before,after):
    """Use the same quantisation allowance as the open-vowel guard."""
    size=np.array([RATE**2,1.,RATE,RATE**2,RATE])
    delta=(after-before)*size
    return float(np.maximum(0.,delta[...,[0,2,3,4]]-1.).sum())


def seat(meshes,rail,pivots,j,family,key,seq,steps=53,extra=()):
    """Resolve the deficit over the active part of one motion, on one side."""
    _,_,nodes,_=rail
    _,_,d=meshes['Mouth']
    base=d.get('__lining_'+family)
    if base is None or key not in d:return
    moving=np.any(d[key][nodes],2)
    if not moving.any():return
    init=np.zeros_like(base[nodes])
    seq=[w for w in seq if w.get(key,0.)>0.]
    if not seq:return
    rates=(8,13)
    def watch(frames,rate):
        return [views(meshes,rail,pivots,j,w,rate) for w in frames]
    # Do not move a fold on unconfirmed silhouette evidence. The two
    # rasters use different grids, aperture erosion and sample positions.
    cameras={}
    for rate in rates:
        probes=watch(seq,rate)
        if not all(probes):return
        old=readings(seq,probes,key,init)
        cameras[rate]=(probes,old)
        bad=profile_loss(old) if rate==rates[0] else np.minimum(bad,profile_loss(old))
        if not bad.any():return
    ids=nodes[moving]
    layers=layers_for(meshes,family,ids,steps,key)
    if not layers:return
    pinned=np.unique(np.concatenate([g.faces[b].ravel() for g,_,b in layers]))
    allowed=moving&~np.isin(nodes,pinned)
    if not allowed.any():return
    sweep=Sweep(layers,nodes)
    # A supported corner can still flash open during a transition. Use
    # the actual resolver between study points, including the tail of the
    # weight. Swept contacts are checked independently across all paths.
    n=len(seq)
    tail=[w for w in extra if w.get(key,0.)>0.]
    for rate,(probes,old) in cameras.items():
        inter=watch(tail,rate)
        if not all(inter):return
        if inter:
            cameras[rate]=(probes+inter,np.vstack([old,readings(tail,inter,key,init)]))
    seq+=tail
    angles=[]
    for w in seq:
        frame=posed(meshes,w)
        tests=[coverage(frame,rail,pivots(w)[j],yaw=y,blade=True) for y in (0,30,50)]
        if not all(tests):return
        angles.append(tests)
    def coverage_at(i,mod):
        return np.array([f(seq[i][key]*mod) for f in angles[i]])
    start=np.array([coverage_at(i,init) for i in range(len(seq))])
    front,reference=cameras[rates[0]]
    worst=int(np.argmax(profile_loss(reference[:n])))

    def evaluate(step):
        # Reject on the worst study first. Refinement is allowed only on
        # candidates that already pass the original study and sweep tests.
        k=front[worst](seq[worst][key]*step,True)
        if k[0]*k[3]>tip_limit(k[3]) or k[1]<MIN_SUPPORT_MM or not supports(reference[worst],k):return
        if not preserves(start[worst],coverage_at(worst,step)):return
        if worst and not preserves(start[0],coverage_at(0,step)):return
        if not sweep.accepts(step[None]):return
        for probes,old in cameras.values():
            row=readings(seq[:n],probes,key,step)
            if profile_loss(row).any() or not all(supports(a,b) for a,b in zip(old,row)):return
        if not all(preserves(start[i],coverage_at(i,step)) for i in range(n)):return
        if any(f(w[key]*step)<-90. for f,w in zip(front,seq)):return
        # Rank intermediate deficits separately. No trade of a missed
        # ray, a contact or extra occlusion for a better mean is allowed.
        miss=0.
        worst_gap=0.
        for rate,(probes,old) in cameras.items():
            row=readings(seq,probes,key,step)
            miss+=residual(old,row,rate)
            worst_gap=max(worst_gap,float(row[:,0].max()))
        if tail:miss+=hidden(start[n:],np.array([coverage_at(i,step) for i in range(n,len(seq))]))
        peak=float(np.linalg.norm(step,axis=2).max())
        return (miss,worst_gap+peak/TIP_MM*.05),step

    pool=[]
    for iteration in range(5):
        if not iteration:batch=alternatives(rail,base,allowed)
        else:batch=variations(rail,base,allowed,[m for _,m in pool],iteration)
        for step in batch:
            result=evaluate(step)
            if result is not None:pool.append(result)
        if not pool:return
        pool=sorted(pool,key=lambda item:item[0])[:8]
        (miss,_),step=pool[0]
        if miss>0.:continue
        if np.any(step[~allowed]):raise ValueError('Moved a pinned tip')
        row=readings(seq,front,key,step)
        print('  lip return',family,int(rail[0]),len(seq),'samples, maximum unsupported fraction',
              round(float(reference[:,0].max()),5),'to',round(float(row[:,0].max()),5),
              'near and visible notch mm',
              reference[:,[2,7]].max(0).round(3).tolist(),'to',row[:,[2,7]].max(0).round(3).tolist(),
              flush=True)
        return step


def window(name,first,last,splits=8):
    """Study frames and resolved intermediate samples through the release."""
    keyframes=paths(25)[name][first:last+1]
    track=paths(25*splits)[name]
    extra=[track[i] for i in range(first*splits,min((last+1)*splits,len(track))) if i%splits]
    return keyframes,extra


def fit(meshes,rails,pivots,steps=53):
    """Check the jaw and the smile-to-vowel turn, then confirm between poses."""
    out={}
    p,t,d=meshes['Mouth']
    current={**meshes,'Mouth':(p,t,d.copy())}
    turns=[int(k.split('.')[1]) for k in OPEN_TURNS if k.startswith('smileVowel.')]
    for family,key,(frames,extra) in [
            ('jaw','__lining_jaw',window('jaw',24,25)),
            ('A','__liningTurn_A',window('full.A',min(turns),max(turns)))]:
        for i,rail in enumerate(rails):
            change=seat(current,rail,pivots,i,family,key,frames,steps,extra)
            if change is None:continue
            move=out.setdefault(key,d[key].copy())
            move[rail[2]]+=change
            current['Mouth'][2][key]=move
    return out
