"""Free a pinned inner cheek knot only after resolving a near contact.

A tooth just inside the fitting margin in one blend can freeze an entire
strip in unrelated poses. Deep contacts belong to the original mouth and
stay pinned. For a graze, try a minute outward movement of the interior
in the contributing pose. A contact needs a second, bounded test that
clears the whole patch in motion. Nothing on the wet edge moves.
"""
import numpy as np
from base import ramp
from lining_clearance import Clearance,active_paths,channel_paths,channels,intervals,paths
from voice_lining import GAP_MM,KEYS,evaluate,support

JAW=(*channels('jaw'),*channels('hinge'))


def isolated(tri,close,contact):
    """Separate grazes from actual contact patches and their neighbours."""
    near=close.any(0)
    if not near.any():return near
    pinned=contact.any(0)
    while True:
        touch=near&np.isin(tri,np.unique(tri[pinned])).any(1)
        if not (touch&~pinned).any():return near&~pinned
        pinned|=touch


def driver(samples,available):
    """A reserve must have leverage at both ends of every tight interval."""
    strengths={k:min(f.get(k,0.) for f in samples) for k in sorted(available)}
    if not strengths:return
    key=max(strengths,key=strengths.get)
    if strengths[key]>=.5:return key


def patches(tri,close):
    """Split by shared vertex, across the entire trajectory."""
    remaining=close.any(0)
    while remaining.any():
        group=np.zeros_like(remaining)
        group[remaining.argmax()]=True
        while True:
            more=remaining&np.isin(tri,np.unique(tri[group])).any(1)
            if not (more&~group).any():break
            group|=more
        remaining&=~group
        yield group


def full_band(nodes,u):
    """Include the last *interpolated* sample on each buccal edge.

    The vowel fold stops one row short of the end of the subdivision.
    A tooth can intersect the triangle spanning that last row. Moving a
    subset of its corners can leave the intersection in the next triangle.
    Both original edge endpoints remain fixed.
    """
    from buccal import FRACTIONS
    if nodes.shape[1]!=len(FRACTIONS)-1 or not (np.diff(nodes,axis=1)==1).all():
        raise ValueError('Unexpected inner lip subdivision')
    step=(u[:,-1]-u[:,0])/(FRACTIONS[-2]-FRACTIONS[0])
    return np.c_[nodes,nodes[:,-1]+1],np.c_[u,u[:,-1]+step*(FRACTIONS[-1]-FRACTIONS[-2])]


def adjust(meshes,rail,steps):
    """Return a change only if every affected interval clears the margin."""
    side,_,nodes,u=rail
    active=support(nodes,u)
    _,_,shapes=meshes['Mouth']
    frames,links,names=active_paths(['A'],steps)
    guard=Clearance(meshes,frames,links,active,margin=GAP_MM)
    close=guard.test()
    if not close.any():return
    guard.margin=0.
    tri=guard.faces
    graze=isolated(tri,close,guard.test())
    del guard
    poses={'__'+k for k in paths(steps)}&shapes.keys()
    attempts=[(False,graze)] if graze.any() else []
    attempts.extend((True,group) for group in patches(tri,close&~graze))
    for contact,target in attempts:
        blocked=np.flatnonzero(close[:,target].any(1))
        ids=links[blocked]
        key=driver([frames[i] for i in np.unique(ids)],poses)
        if not key:continue
        touching=np.isin(nodes,tri[target])&np.isin(nodes,active)
        if not touching.any():continue
        controls,where=full_band(nodes,u) if contact else (nodes,u)
        # A patch touching the seal or reaching beyond the subdivision
        # belongs to the underlying oral anatomy and must stay pinned.
        if contact and not np.isin(tri[target],support(controls,where)).all():continue
        change=clear(meshes,steps,key,side,controls,where,np.median(u[touching]),
                     tri[target],tri[close.any(0)&~target],contact,{names[i] for i in blocked})
        if change is not None:return key,controls,change


def clear(meshes,steps,key,side,nodes,u,center,faces,pinned,contact,blocked):
    """Use a local bound and the entire channel, including inactive vowels."""
    active=support(nodes,u)
    weight=ramp(2.,0.,abs(u-center))*np.isin(nodes,active)
    weight*=~np.isin(nodes,pinned)
    if not weight.any():return
    candidates=[GAP_MM*size*weight[...,None]*np.array([side,0.,front])
                for size in (1.,2.,3.) for front in (1.,0.)]
    if contact:
        # Allow at most one neutral subdivision interval, scaled by the
        # observed local wall thickness. Search neighbouring directions
        # on the dental arch. A failure at this scale leaves the patch fixed.
        v=meshes['Mouth'][0][nodes[weight.any(1)]]
        room=np.median(np.linalg.norm(np.diff(v,axis=1),axis=2))
        directions=np.array([[side,0.,0.],[side,0.,1.],[side,-1.,0.],[side,-1.,1.]])
        directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        candidates=[weight[...,None]*axis*amt for amt in np.linspace(.25*room,room,4)
                    for axis in directions]
    # The selected pose may influence additional directions and speech
    # frames where the original open-vowel guard was inactive.
    frames,links,names=channel_paths([key],steps)
    # Reject at the known contacts first. The remainder still has to
    # pass, including entry and exit where only one endpoint is active.
    near=np.array([k in blocked for k in names],bool)
    for group_ids in (np.flatnonzero(near),np.flatnonzero(~near)):
        for start in range(0,len(group_ids),256):
            seq,pairs=intervals(frames,links,group_ids[start:start+256])
            candidates=check(meshes,seq,pairs,active,faces,weight,nodes,key,candidates)
            if not candidates:return
    return candidates[0]


def check(meshes,seq,pairs,active,faces,weight,nodes,key,candidates):
    group=Clearance(meshes,seq,pairs,active,margin=GAP_MM)
    before=group.test()
    # Identify by vertex indices, independent of the frame batch.
    nearby=np.isin(group.faces,faces).any(1)
    moved=np.isin(group.faces,nodes[weight>0]).any(1)
    coeff=np.asarray([f.get(key,0.) for f in seq])
    trial=np.zeros_like(group.base)
    keep=[]
    for change in candidates:
        trial[:,nodes]=coeff[:,None,None,None]*change
        after=group.test(trial)
        if (after&~before).any() or after[:,nearby|moved].any():continue
        # Leave one fitting margin of working room around the
        # released knot. Merely touching the acceptance boundary
        # leaves the strip unable to start its inward turn.
        if nearby.any():
            group.margin=2.*GAP_MM
            blocked=group.test(trial)[:,nearby].any()
            group.margin=GAP_MM
            if blocked:continue
        keep.append(change)
    return keep


def safe_fraction(accepts,peak):
    """Keep only a tested part of a displacement, down to the guard margin."""
    if not np.isfinite(peak) or peak<=GAP_MM:return 0.
    if accepts(1.):return 1.
    lo,hi=0.,1.
    while (hi-lo)*peak>GAP_MM:
        mid=(lo+hi)*.5
        if accepts(mid):lo=mid
        else:hi=mid
    return lo


def shorter_swing(meshes,nodes,key,steps):
    """Recover room in a transition without moving either endpoint.

    The inward swing that clears a molar on a bare jaw path can occupy
    the same space as the vowel fold. Check every interval of that arc,
    including motions with no vowel weight. Pinned triangles stay fixed.
    """
    from voice_lining import Sweep
    delta=meshes['Mouth'][2]
    if key not in delta or not delta[key][nodes].any():return
    frames,links,_=channel_paths([key],steps)
    if not len(links):return
    guard=Clearance(meshes,frames,links,nodes,margin=GAP_MM)
    locked=guard.test().any(0)
    change=-delta[key][nodes]
    change[np.isin(nodes,guard.faces[locked])]=0.
    weights=np.array([[w.get(key,0.)] for w in frames])
    test=Sweep([(guard,weights,locked)],nodes)
    peak=np.linalg.norm(change,axis=2).max()
    fraction=safe_fraction(lambda a:test.accepts(a*change[None]),peak)
    if fraction:return key,nodes,fraction*change


def reserves(meshes,rail,steps):
    change=adjust(meshes,rail,steps)
    if change is not None:yield change
    for key in ('__liningArc_jaw','__liningArc_hinge'):
        change=shorter_swing(meshes,rail[2],key,steps)
        if change is not None:yield change


def accepts_fold(meshes,nodes,move,steps,keys=KEYS):
    """A fold from a different mesh level must clear this level's whole path."""
    frames,links,_=channel_paths(keys,steps)
    if not len(links):return False
    active=nodes[np.any(move!=0.,axis=(0,-1))]
    if not len(active):return False
    coeff=move.reshape(len(keys),-1)
    for start in range(0,len(links),256):
        seq,pairs=intervals(frames,links,slice(start,start+256))
        guard=Clearance(meshes,seq,pairs,active,margin=GAP_MM)
        # A pinned triangle must stay fixed even if the candidate appears
        # to move it away from the contact at one sampled pose.
        if guard.test().any():return False
        weights=np.array([[w.get(k,0.) for k in keys] for w in seq])
        delta=np.zeros_like(guard.base)
        delta[:,nodes]=(weights@coeff).reshape((len(seq),)+move.shape[1:])
        if guard.test(delta).any():return False
    return True


def jaw_support(meshes,rail,pivots,j,steps,reference,local):
    """Keep the local fit whenever it supports this side of the opening.

    Reduction can change a cusp just enough for the local search to lose
    a whole side. The matching higher-detail grid provides a second
    proposal for the paired free hinge and registered jaw. Test the actual
    reduced neighbours before any dependent smile or vowel is fitted.
    """
    from lining_tip import views,profile_loss
    if not reference or not all(k in reference for k in JAW):return local
    nodes=rail[2]
    track=paths(steps)
    def supported(move,w,rate):
        test=views(meshes,rail,pivots,j,w,rate)
        if not test:return False
        delta=sum(w.get(k,0.)*d for k,d in zip(JAW,move))
        return test(delta)>=0. and not profile_loss(np.array([test(delta,True)])).any()

    current=local if local is not None else np.zeros((len(JAW),*nodes.shape,3))
    if supported(current,track['jaw'][-1],8):return local
    move=np.stack([reference[k][nodes] for k in JAW])
    if not np.isfinite(move).all():return local
    for action in ('jaw','hinge'):
        for rate in (8,13):
            if not supported(move,track[action][-1],rate):return local
    if not accepts_fold(meshes,nodes,move,steps,JAW):return local
    return move


def borrow(meshes,rail,pivots,j,steps,reference):
    """Try a previously solved fold only on an unsupported side.

    The mouth grid survives head reduction intact. Its neighbours change
    with head and dental detail, so solve locally first. Treat the other
    level as one more candidate and test its coverage on this opening.
    """
    from lining_tip import views,profile_loss
    nodes=rail[2]
    if not reference or KEYS[0] not in reference:return
    v=meshes['Mouth'][0]
    zero=np.zeros_like(v)
    move=np.stack([reference.get(key,zero)[nodes] for key in KEYS])
    if not move[0].any() or not np.isfinite(move).all():return
    if not accepts_fold(meshes,nodes,move,steps):return
    track=paths(steps)
    for w in (track['A'][-1],track['surprise'][-1],track['hinge'][steps//2]):
        delta=sum(w.get(key,0.)*d for key,d in zip(KEYS,move))
        for rate in (8,13):
            probe=views(meshes,rail,pivots,j,w,rate)
            if not probe or probe(delta)<0. or profile_loss(np.array([probe(delta,True)])).any():return
            measure=evaluate(meshes,rail,pivots(w)[j],w,rate,replace_strip=True,row_width=True)
            if not measure or measure(delta)<=-90.:return
            missing,width,_=measure(delta,True)
            if missing>=.03 or width<2.25:return
    return move


def fit(meshes,rails,pivots,steps=53,*,reference=None):
    """Retry a missing open fold. Never trade away an existing one."""
    import voice_lining
    prior=voice_lining.fit(meshes,rails,pivots,steps)
    v,t,ds=meshes['Mouth']
    vowel=paths(steps)['A'][-1]
    zero=np.zeros_like(v)
    for j,rail in enumerate(rails):
        nodes=rail[2]
        if prior.get(KEYS[0],zero)[nodes].any():continue
        quality=evaluate(meshes,rail,pivots(vowel)[j],vowel,replace_strip=True,row_width=True)
        if not quality:continue
        missing,width,_=quality(zero[nodes],True)
        if missing<.03 and width>=2.25:continue
        carried=borrow(meshes,rail,pivots,j,steps,reference)
        if carried is not None:
            for k,d in zip(KEYS,carried):
                if d.any():prior.setdefault(k,zero.copy())[nodes]=d
            print('  vowel clearance',int(rail[0]),'rechecked shared fold',flush=True)
            continue
        for key,controls,delta in reserves(meshes,rail,steps):
            updated=prior.get(key,ds[key]).copy()
            updated[controls]+=delta
            attempt={**meshes,'Mouth':(v,t,{**ds,key:updated})}
            new=voice_lining.fit(attempt,rails,pivots,steps,only=j)
            if not new.get(KEYS[0],zero)[nodes].any():continue
            if key.startswith('__liningArc_'):
                # The fitted vowel must actually recover the missing
                # support. A contact-free but ineffective swing is declined.
                from lining_tip import views,profile_loss
                test={**attempt,'Mouth':(v,t,{**attempt['Mouth'][2],**new})}
                probes=[views(test,rail,pivots,j,vowel,rate) for rate in (8,13)]
                if not all(probes) or profile_loss(np.array([f(zero[nodes],True) for f in probes])).any():continue
                print('  vowel clearance',int(rail[0]),key,
                      round(float(np.linalg.norm(delta,axis=2).max()),4),'model mm',flush=True)
            prior[key]=updated
            for k,motion in new.items():
                prior.setdefault(k,zero.copy())[nodes]=motion[nodes]
            break
    return prior
