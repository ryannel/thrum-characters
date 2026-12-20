"""Anatomical starting mesh and acceptance of shared surface updates.

This adapter knows about locks and the head opening. Geometry updates use
the same sensor arrays, independent of subject names or output locations.
"""
from time import monotonic
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from base import ramp
from depth.shell.surface import average
from depth.shell.projection import register
from depth.shell.deform import fit_relief
from .strain import limit
from .margins import backtrack
from .registration import NECK_CUT

def freedom(v,split,span):
    if split==len(v):
        return np.ones(len(v))
    signed=cKDTree(v[split:]).query(v)[0]
    pin=ramp(.015,.083,signed/span)
    return pin*ramp(NECK_CUT+.012,NECK_CUT+.3,v[:,1]/span)


def safe(v,t,split,move,free,bound=.51):
    move[free==0]=0
    if len(v)==split:
        from depth.shell.safety import safe as update
        result,report=update(v,t,move)
        report['moveMm']=np.percentile(np.linalg.norm(result-v,axis=1),[50,95,100]).tolist()
        return result,report
    step,info=limit(v,t,move,free==0,bound=bound)
    solids=t[t.max(1)<split]
    result,reject=backtrack(v,v+step,sparse.eye(len(v),format='csr'),solids,average(t,len(v)),expand=True)
    dist=np.linalg.norm(result-v,axis=1)
    if not np.isfinite(result).all() or np.any(dist[free==0]>1.e-6):
        raise ValueError('Unsafe move at a locked point')
    return result,dict(strain=info,contacts=reject,moveMm=np.percentile(dist,[50,95,100]).tolist())



def reconstruct(v,t,count,images,span,settings,*,exterior=False,debug=False,used=None):
    """Fit the supplied prefix on a single calibrated support.

    All cameras are retained to compare each stage against all observations.
    The neutral body attachment is fixed across the sequence. No camera
    outside the prefix may contribute shape residuals or correspondences.
    """
    begin=monotonic()
    if used is None:used=len(images)
    if not 1<=used<=len(images) or span<=0:
        raise ValueError('Invalid sensor prefix or scale')
    v=v.astype(float)
    log=[]
    sleeve=None
    anchors=None
    bounds3d=None
    snapshot=None
    for op,data in settings:
        if op=='snapshot':
            if data or snapshot is not None or len(v)!=count:
                raise ValueError('Snapshot requires one surface and no pending comparison')
            snapshot=v.copy()
            log.append(dict(step=op))
            continue
        if op in ('solid','complete','split','open','base') and snapshot is not None:
            raise ValueError('Finish comparison before changing topology')
        if op=='sleeve':
            from depth.shell.cuff import estimate
            sleeve,support=estimate(images,span,data.get('start',-1.96)*span,
                                    bend=data.get('bend',0.),hull=data.get('hull',0.),
                                    fit_contour=data.get('fit_contour',False))
            log.append(dict(step=op,params=data,support=support))
            continue
        free=freedom(v,count,span)
        params=data.copy()
        gain=params.pop('gain',1.)
        bound=params.pop('bound',.5)
        stiffness=params.pop('fair',None)
        crease=params.pop('crease',None)
        active=images[:min(used,params.pop('use',used))]
        if op in ('solid','complete','split','open'):
            anchors=None
            bounds3d=None
        if op=='clearance':
            from depth.shell.clearance import bind
            projection={k:params.pop(k) for k in ('smooth','continuous','strength') if k in params}
            bounds3d,stats=bind(v,t,active,span,exterior=exterior,**params)
            log.append(dict(step=op,params=data,support=stats))
            if debug:print('Clearance',stats,round(monotonic()-begin,1),flush=True)
            continue
        if op=='retain':
            from depth.shell.anchors import bind
            anchors,stats=bind(v,t,active,span,exterior=exterior,**params)
            log.append(dict(step=op,params=data,support=stats))
            if debug:print('Anchors',round(monotonic()-begin,1),flush=True)
            continue
        if op=='solid':
            from depth.shell.solid import remesh
            v,t,info=remesh(v,t,span,images=active,**params)
            count=len(v)
            v=v.astype(float)
            log.append(dict(step=op,params=data,proxy=info))
            if debug:print('Solid',info,round(monotonic()-begin,1),flush=True)
            continue
        if op=='split':
            from depth.shell.surface import subdivide,relax
            skin,faces=subdivide(v[:count],t[t.max(1)<count])
            split_guard={}
            if params.get('relax') or params.get('redistribute'):
                from depth.shell.safety import safe as update
                smooth=relax(skin,faces,pairs=int(params.get('relax',0)),amount=.37)
                if params.get('redistribute'):
                    from depth.shell.surface import redistribute
                    smooth=redistribute(smooth,faces,**params['redistribute'])
                if exterior:
                    from depth.shell.boundary import loop
                    boundary=loop(faces,len(skin))
                    smooth[boundary]=skin[boundary]
                skin,split_guard=update(skin,faces,smooth-skin)
            eyes=t[t.min(1)>=count]-count
            log.append(dict(step=op,params=data,count=len(skin),safety=split_guard))
            v,t=np.vstack([skin,v[count:]]),np.vstack([faces,eyes+len(skin)])
            count=len(skin)
            if debug:print('Split',count,round(monotonic()-begin,1),flush=True)
            continue
        if op=='complete':
            if params.pop('cuff',False):
                from depth.shell.cuff import support as extend
            else:
                from depth.shell.boundary import extend
            begin_at=params.pop('start',-2.04)*span
            skin,faces,support=extend(v[:count],t[t.max(1)<count],images,span,start=begin_at,**params)
            eyes=t[t.min(1)>=count]-count
            log.append(dict(step=op,params=data,support=support))
            v,t=np.vstack([skin,v[count:]]),np.vstack([faces,eyes+len(skin)])
            count=len(skin)
            if debug:print('Completion',support,flush=True)
            continue
        if op=='base':
            from depth.shell.base_disk import seal
            if len(v)!=count or not exterior:
                raise ValueError('A single open attachment is required')
            v,t,info=seal(v,t,span,**params)
            count=len(v)
            log.append(dict(step=op,params=data,disk=info))
            if debug:print('Inferred base',info,round(monotonic()-begin,1),flush=True)
            continue
        if op=='open':
            from depth.shell.cuff import estimate,trim
            cuff,model=estimate(images,span,params.pop('start',-1.96)*span,**params)
            v,t,info=trim(v,t,cuff)
            count=len(v)
            exterior=True
            log.append(dict(step=op,params=data,support=model,attachment=info))
            if debug:print('Attachment',info,round(monotonic()-begin,1),flush=True)
            continue
        if op=='compare':
            from depth.shell.evidence import check
            if snapshot is None or gain!=1. or stiffness:
                raise ValueError('Expected an unmodified comparison with a prior snapshot')
            change,stats=check(snapshot,v,t,active,span,**params)
            snapshot=None
        elif op=='position':
            from depth.shell.volume import register as warp
            change,stats=warp(v,t,active,span,free,**params)
        elif op=='space':
            from depth.shell.free_space import fit
            change,stats=fit(v,t,active,span,exterior=exterior,**params)
        elif op=='curvature':
            from depth.shell.curvature import fit
            change,stats=fit(v,t,active,span,exterior=exterior,**params)
        elif op=='screen':
            from depth.shell.screen import fit
            geom=t
            if params.pop('trim',False) and sleeve is not None and not exterior:
                distance=v[:,1]-sleeve.height(sleeve.phase(v[:,[0,2]]))
                geom=t[distance[t].mean(1)>0.]
            change,stats=fit(v,geom,active,span,exterior=exterior or geom is not t,**params)
        elif op=='width':
            from depth.shell.envelope import fit as bounds
            geom=t
            if sleeve is not None and not exterior:
                distance=v[:,1]-sleeve.height(sleeve.phase(v[:,[0,2]]))
                geom=t[distance[t].mean(1)>0.]
            change,stats=bounds(v,geom,active,span,exterior=exterior or sleeve is not None,**params)
        elif op=='turns':
            from depth.shell.turns import resolve
            change,stats=resolve(v,t,**params)
        elif op=='unsupported':
            from depth.shell.unsupported import fit
            change,stats=fit(v,t,active,span,**params)
        elif op=='consensus':
            from depth.shell.consensus import fit
            change,stats=fit(v,t,active,span,**params)
        elif op=='smooth':
            from depth.shell.fairing import supported
            change,stats=supported(v,t,active,span,**params)
        elif op=='polish':
            from depth.shell.fairing import remove
            change,stats=remove(v,t,active,span,**params)
        elif op=='occluding':
            from depth.shell.occluding import fit
            geom=t
            if params.pop('trim',False) and sleeve is not None and not exterior:
                distance=v[:,1]-sleeve.height(sleeve.phase(v[:,[0,2]]))
                geom=t[distance[t].mean(1)>0.]
            change,stats=fit(v,geom,active,span,exterior=exterior or geom is not t,**params)
        elif op=='recess':
            from depth.shell.recess import deepen,paired,carve,perimeter
            operator=perimeter if params.pop('edge',False) else carve if params.pop('carve',False) else paired if params.pop('paired',False) else deepen
            change,stats=operator(v,t,active,span,exterior=exterior,**params)
        elif op=='strain':
            from depth.shell.strain_fit import recover
            change,stats=recover(v,t,active,span,anchors=anchors,**params)
        elif op=='directions':
            from depth.shell.directions import integrate
            change,stats=integrate(v,t,active,span,**params)
        elif op=='rim':
            from depth.shell.rim import fit as align_width
            change,stats=align_width(v,t,active,span,**params)
        elif op=='extent':
            from depth.shell.condition import fit_extent
            change,stats=fit_extent(v,t,active,span,**params)
        elif op=='slopes':
            from depth.shell.slopes import fit as slopes
            change,stats=slopes(v,t,active,span,free,**params)
        elif op=='project':
            change,stats=register(v,t,active,span,free,**params)
        elif op=='relief':
            change,stats=fit_relief(v,t,active,span,free,pitch=params.pop('pitch')*span,**params)
        else:
            raise ValueError('Unknown solve step')
        if stiffness is not None:
            if len(v)!=count:raise ValueError('Fairing expects a uniform solid')
            from depth.shell.condition import fair
            change=fair(v,t,gain*change,**stiffness)
            gain=1.
        if sleeve is not None:
            inside=v[:,1]-sleeve.height(sleeve.phase(v[:,[0,2]]))
            change*=ramp(-.025,.18,inside/span)[:,None]
        if bounds3d is not None:
            from depth.shell.clearance import respect
            change=respect(v,t,gain*change,bounds3d,**projection)
            gain=1.
        if crease is not None:
            from depth.shell.turns import limit as moderate
            change,stats['limited']=moderate(v,t,gain*change,**crease)
            gain=1.
        if op=='recess' and params.get('increment'):
            from depth.shell.surface import topology
            from swept import contacts
            if len(v)!=count or not np.isfinite(change).all() or bounds3d or stiffness or gain!=1.:
                raise ValueError('Continuous recovery expects one unmodified surface')
            trial=v+change
            from depth.shell.safety import storage_clearance
            crossing=int(contacts([trial],t,[[0,0]],margin=storage_clearance(trial))[0].sum())
            if not crossing and not topology(trial,t)['degenerate']:
                guard=dict(initialContacts=0,continuous=True,moveMm=np.percentile(
                    np.linalg.norm(change,axis=1),[50,95,100]).tolist())
                v=trial
            else:
                v,guard=safe(v,t,count,gain*change,free,bound)
                guard.update(continuous=False,refusedContacts=crossing)
        else:
            v,guard=safe(v,t,count,gain*change,free,bound)
        log.append(dict(step=op,params=data,proposal=stats,safety=guard))
        if debug:print(op,guard,round(monotonic()-begin,1),flush=True)

    if snapshot is not None:
        raise ValueError('Missing comparison after snapshot')
    return v,t,count,log,exterior
