"""Depth-first HM08 fit in frozen cameras. This module owns all anatomy and rig rules."""
from dataclasses import dataclass, asdict, replace
import json
import numpy as np
from scipy import sparse
from banana import sha
from base import unit, normals, triangles, ramp, catmull
from conform import LID, mirror, neighbor
from lip_rings import BOOTH
from raster import interp
from depth import fusion, occlusion
from depth.consistency import conflicts
from . import curves, lips, metrics, margins, registration, strain
from .anchors import relax_margins
from .bundle import weights
from .fit import select, safety, validate_motion
from .project import outline
from .rig import Surface, patches, model, eyeballs, export
from .verify import rig_checks


@dataclass(frozen=True)
class Recipe:
    # Lengths are fractions of the recipe's scale anchor.
    anchor_iterations: int = 3
    iterations: int = 4
    fine_iterations: int = 2
    use_depth: bool = True
    rejection: float = .07
    power: float = 1.
    detail: float = .155
    emphasis: float = .10
    slopes: float = .065
    fine_slopes: float = .02
    incidence: float = 0.
    stiffness: float = .025
    bending: float = .04
    screen: float = .04
    fine_stiffness: float = .012
    fine_screen: float = .12
    fine_bending: float = .04
    edge: float = .006
    protect: float = .8
    spread: int = 3
    transitions: float = .018
    step: float = .87
    supplemental: float = .4
    gaps: bool = True

    def __post_init__(self):
        counts = (self.iterations,self.anchor_iterations,self.fine_iterations,self.spread)
        if (self.iterations<1 or any(int(n)!=n or n<0 for n in counts)
                or not all(np.isfinite(v) and v>=0 for v in asdict(self).values())
                or not .5<=self.power<=1. or self.emphasis>=1. or not 0<self.step<=1.
                or min(self.rejection,self.screen,self.fine_screen)<=0):
            raise ValueError('Invalid head fit settings')


def observations(body,panels,report,count,recipe,diagnostics=None,native=None):
    if count not in (4,6,8,10):
        raise ValueError('Expected four main views with optional obliques or poles')
    surface = Surface(body)
    base = surface.smooth(body)
    t = registration.head_triangles(base,surface.tri,report['span'])
    views = []
    primary = (*registration.MAIN,'atlasFront')
    packed = {}
    if native is not None:
        from turnaround.fields import packed_support
        rec = json.loads((native/'registration.json').read_text())
        if rec['inputs']!=report['inputs']:
            raise ValueError('Different native and packed sources')

    def source(key):
        if key not in packed:
            o = panels[key]
            weight = getattr(o,'outlineWeight',1. if key in registration.MAIN else recipe.supplemental)
            view = registration.metric_view(key,o,report['views'][key],weight=weight)
            if native is not None:
                valid = packed_support(native,key,view.z.shape,rec)
                view = replace(view,valid=view.valid&valid)
            packed[key] = view
        return packed[key]

    if recipe.gaps and count>4:
        from depth.rays import face_geometry
        directions,_ = face_geometry(base,t)
        best = np.zeros(len(t))
        for key in primary:
            if key not in panels:
                continue
            view = source(key)
            h,_,_ = view.render(base,t)
            visible = np.unique(h[(h>=0)&view.valid])
            best[visible] = np.maximum(best[visible],directions[visible]@view.camera.R[2])
    for key,o in panels.items():
        if key not in primary and (count==4 or
                (count==6 and key not in registration.POLES) or (count==8 and key in registration.POLES)):
            continue
        # Share one vote across both frontal maps. Extra views have more
        # uncertain pose. Withdraw support for a failed range calibration.
        view = source(key)
        h,b,_ = view.render(base,t)
        valid = h>=0
        points = interp(base,t,h[valid],b[valid])
        confidence = np.zeros_like(view.z)
        confidence[valid] = weights(points,o.confidence,report['span'])
        # Fit through the neck transition but never move the body to
        # explain a cut, clothing, or the end of a ground-truth mask.
        confidence[valid] *= ramp(-2.2,-1.7,points[:,1]/report['span'])
        if key not in primary and recipe.gaps:
            # Obliques and poles primarily fill the foreshortening left
            # by the best main camera. Visibility comes from the fixed
            # depth-blind scaffold and is never used as a scoring mask.
            confidence[valid] *= np.clip(1.-best[h[valid]]**2,0.,1.)
        views.append(replace(view,confidence=confidence,z=view.z if recipe.use_depth else np.zeros_like(view.z)))
    if not recipe.use_depth:
        return views
    # Auxiliary observations cannot silence primary data. A first-hit
    # contradiction lowers the influence of a pixel, never its score weight.
    main = [o for o in views if o.name in (*registration.MAIN,'atlasFront')]
    result = []
    width = recipe.rejection*report['span']
    for o in views:
        # A separation of half a ring interval avoids counting the paired
        # front maps against each other. Parallel rays have no parallax.
        peers = [p for p in main if abs(o.camera.R[2]@p.camera.R[2]) < np.cos(np.pi/8)]
        violation,rows = conflicts(o,peers,width)
        if diagnostics is not None:
            diagnostics[o.name] = rows
        corr = report['views'][o.name]['calibration']['correlation']
        confidence = max(0.,corr)**2/(1+(violation/width)**2)
        result.append(replace(o,range_confidence=confidence))
    return result


def anchors(body):
    lock = np.zeros(len(body))
    for side in BOOTH:
        lock[side[:3]] = 1.
    lock[np.r_[LID,mirror()[LID]]] = 1.
    return lock


def direction(v,q,protection,span):
    W = neighbor(len(v),q)
    flat = normals(v,q)
    axis = unit(W@(W@(W@flat)))
    guard = protection.copy()
    for _ in range(5):
        guard = np.maximum(guard,.82*(W@guard))
    free = (1-guard)*ramp(-2.18,-1.72,v[:,1]/span)
    return axis*free[:,None]


def rim_rows(v,t,panels,maps,span,recipe,blur,packed,log,occluder):
    """Match measured contour distance in the same basis as the range rows."""
    for key,o in panels.items():
        if key not in (*registration.MAIN,'atlasFront'):
            continue
        xy,points,tri,bar,buffer = outline(o,v,t)
        x,y = xy.T
        grad = o.gradient[y,x]*[1,-1]@o.cam.R[:2]
        residual = (.72-o.sdf[y,x])/o.cam.scale
        strength = weights(points,o.confidence,span)*ramp(-2.17,-1.65,points[:,1]/span)
        # A retreating silhouette removes measured rays from the depth
        # equations. Charge for the missing support on the same side of
        # the boundary. Still penalise spill beyond the observed outline.
        amount = recipe.edge + recipe.protect*ramp(0.,2.,-residual*o.cam.scale)
        strength *= getattr(o,'outlineWeight',1.)*span*amount/o.cam.scale
        strength /= 1+(residual/(span*recipe.rejection))**2
        B = sparse.csr_matrix((bar.ravel(),(np.arange(len(tri)).repeat(3),tri.ravel())),
                              shape=(len(tri),len(v)))
        if blur is not None:
            stencil,smoother,axes = blur
            modes = (B@stencil)@smoother
            row = sum(modes.multiply(a).multiply(w[:,None]) for a,w in zip(axes.T,grad.T))
        else:
            row = sum((B@m).multiply(w[:,None]) for m,w in zip(maps,grad.T))
        log[key] = dict(outline=int(len(xy)),interior=0)
        yield row,residual,strength
        if recipe.use_depth and recipe.transitions:
            for block,target,w in occlusion.constraints(v,t,packed[key],maps,span*recipe.rejection,
                                                         span*recipe.transitions,buffer[1:],occluder):
                log[key]['interior'] += int(np.count_nonzero(w))
                yield block,target,w


def refine(v,q,stencil,t,lock,panels,views,span,recipe,fine=False,along=None,occluder=None):
    """Project through subdivision during the solve. Smooth displacements only."""
    skin = triangles(q)
    t = registration.head_triangles(stencil@v,t,span)
    G,mass = strain.operator(v,skin)
    a,b,c = v[skin].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1)*.5
    length = span*(recipe.fine_stiffness if fine else recipe.stiffness)
    screen = recipe.fine_screen if fine else recipe.screen
    L = G.T@sparse.diags(area.repeat(2))@G
    stiffness = length**2*L+sparse.diags(screen*mass)
    curvature = recipe.fine_bending if fine else recipe.bending
    if curvature:
        # Thin-plate penalty on the change, at a physical (not pixel) scale.
        stiffness += (curvature*span)**4*L.T@sparse.diags(1./mass)@L
    settings = fusion.Settings(use_depth=recipe.use_depth,width=recipe.rejection*span,power=recipe.power,detail=recipe.detail*span,
        emphasis=recipe.emphasis,slopes=(recipe.fine_slopes if fine else recipe.slopes)*span,
        incidence=recipe.incidence)
    logs = []
    start = v.copy()
    axes = direction(v,q,lock,span)
    if along is not None:
        # The frontal correspondence solver determines two coordinates.
        # Solve the remaining coordinate on the measured camera rays. This
        # cannot change a feature's projected (x,y) to minimise depth loss.
        free = np.linalg.norm(axes,axis=1)*(axes@along>0.)
        axes = free[:,None]*along
    fixed = np.linalg.norm(axes,axis=1)<1.e-10
    maps = fusion.basis(axes,stencil)
    packed = {view.name:view for view in getattr(views,'views',views)}
    blur = None
    if recipe.spread and panels:
        # A silhouette extremum may slide across the surface. Acting on
        # the single most forward vertex produces a crease in the other
        # cameras. Constrain the local mean control displacement instead.
        blend = .5*(sparse.eye(len(v))+neighbor(len(v),q))
        blur = stencil,blend**(recipe.spread*(2 if fine else 1)),axes
    prior = sum(sparse.diags(a)@stiffness@sparse.diags(a) for a in axes.T)
    for it in range(recipe.fine_iterations if fine else recipe.iterations):
        surface = stencil@v
        pull = -np.sum(axes*(stiffness@(v-start)),axis=1)
        counts = {}
        rims = rim_rows(surface,t,panels,maps,span,recipe,blur,packed,counts,occluder)
        x,stats = fusion.increment(surface,t,views,maps,settings,prior=prior,pull=pull,
                                   constraints=rims,occluder=occluder)
        step = axes*x[:,None]*recipe.step
        move,guard = strain.limit(v,skin,step,fixed,bound=.48)
        v = v+move
        logs.append(dict(iteration=it,guard=guard,views=stats,contours=counts,peak=float(abs(move).max()),
                         rms=float(np.linalg.norm(move)/np.sqrt(len(move)))))
    return v,logs


def register_landmarks(body,views,span,recipe):
    """Complete the depth-blind landmark scaffold on its two-dimensional gauge."""
    principal = [replace(o,range_confidence=None) for o in views if o.name in ('front','atlasFront')]
    ray = principal[0].camera.R[2]
    if not all(np.allclose(o.camera.R[2],ray) for o in principal):
        raise ValueError('Different frontal directions')
    s = Surface(body)
    ids = s.ids
    result = body.copy()
    step = replace(recipe,iterations=recipe.anchor_iterations)
    result[ids],log = refine(body[ids],s.quad,s.S,s.tri,anchors(body)[ids],{},principal,span,step,along=ray)
    return result,log


def cage(body,panels,views,span,recipe):
    surface = Surface(body)
    ids = surface.ids
    proposed = body.copy()
    proposed[ids],steps = refine(body[ids],surface.quad,surface.S,surface.tri,
                                anchors(body)[ids],panels,views,span,recipe)
    return proposed,steps


def detail(body,skin,panels,views,span,recipe,inserts):
    ids,q,_ = patches(body)
    S,first = catmull(len(ids),q)
    mid = S@body[ids]
    U,last = catmull(len(mid),first)
    if not np.array_equal(triangles(last),skin.t) or not np.allclose(U@mid,skin.v):
        raise ValueError('Different export subdivision')
    # Use the same stencil as the eventual full-body export.
    fitted,steps = refine(mid,first,U,skin.t,S@anchors(body)[ids],panels,views,span,recipe,
                          fine=True,occluder=(inserts.v,inserts.t))
    # Protect the neighbourhood of an actual collision rather than
    # attenuating the *entire* head when two lip margins touch.
    faces = registration.head_triangles(skin.v,skin.t,span)
    try:
        fitted,local = margins.backtrack(mid,fitted,U.tocsr(),faces,neighbor(len(mid),first),expand=True)
    except ValueError as exc:
        local = dict(rejected=str(exc))
    move = U@(fitted-mid)
    return move,steps,local


def guarded(v,t,move):
    """Preserve contact-free topology at the export's storage precision."""
    log = []
    for gain in (1.,.75,.5,.25,0.):
        test = v+gain*move
        row = safety(v,test,t)
        log.append(dict(gain=gain,**row))
        if row['ok']:
            return test,log
    raise ValueError('No valid export step')


def fit(folder,calibration,target,*,count=10,recipe=Recipe(),trace=None,native=None):
    raw,p,points,panels,report = registration.load(folder,calibration)
    span = report['span']
    conflicts_by_view = {}
    views = observations(raw,panels,report,count,recipe,conflicts_by_view,native)
    use = {o.name:panels[o.name] for o in views}
    stats = dict(inputs=report['inputs'], calibration=sha(calibration/'cameras.json'),
                 recipe=asdict(recipe), outlineOnly=report['outlineOnly'],conflicts=conflicts_by_view,
                 views={o.name:o.record() for o in views}, published=False)
    start = raw
    if recipe.anchor_iterations:
        start,stats['landmarks'] = register_landmarks(raw,views,span,recipe)
        if trace:
            s = Surface(raw)
            trace('landmark ranges',s.smooth(start),s.tri)
    body,stats['cage'] = cage(start,use,views,span,recipe)
    if trace:
        s = Surface(raw)
        trace('range cage',s.smooth(body),s.tri)
    body,stats['contacts'] = margins.resolve(raw,body,expand=True)
    relaxed,eyes = relax_margins(body,p)
    body,stats['margins'] = margins.resolve(body,relaxed,expand=True)
    joints,parts = model(body,stats)
    skin = parts[0]
    t = skin.t
    neutral = skin.v.copy()
    if trace:
        trace('subdivision',skin.v,t)
    front = panels['front']
    if recipe.fine_iterations:
        dense = views
        if native is not None:
            dense = registration.NativeRays(views,native,calibration,recipe.use_depth)
            stats['native'] = sha(native/'registration.json')
        initial,stats['initialSeating'] = curves.seat(skin.v,t,eyes,front,front.points,span)
        move,stats['fine'],stats['fineContacts'] = detail(body,skin,use,dense,span,recipe,
                                                         eyeballs(initial,joints))
        skin.v,stats['detailGuard'] = guarded(skin.v,t,move)
        if trace:
            trace('fine',skin.v,t)
    eyes,stats['seating'] = curves.seat(skin.v,t,eyes,front,front.points,span)
    globes = eyeballs(eyes,joints)
    parts.append(globes)
    def eye_error(v):
        rows = metrics.aperture(front,front.points,(v,t),(globes.v,globes.t))
        return dict(error=float(1-np.mean([row['iou'] for row in rows])))
    def lip_error(v):
        return dict(error=lips.measure(v,t,p,span)[1]['meanErrorMm'])
    def place(move,objective):
        before = skin.v
        return select(before,move,(0.,.5,1.),objective,lambda a:safety(before,a,t))
    change,stats['lid'] = curves.apertures(skin.v,t,globes,front,front.points)
    skin.v,stats['lidSearch'] = place(change,eye_error)
    change,stats['lip'] = lips.closure(skin.v,t,p,span)
    skin.v,stats['lipSearch'] = place(change,lip_error)
    stats['lips'] = lips.measure(skin.v,t,p,span)[1]
    stats['eyes'] = metrics.aperture(front,front.points,(skin.v,t),(globes.v,globes.t))
    target.parent.mkdir(parents=True,exist_ok=True)
    export(target,joints,parts)
    stats['rig'] = rig_checks(target,True)
    validate_motion(stats['rig'])
    stats['sha256'] = sha(target)
    file = target.with_name('cage.npz')
    np.savez(file,body=body,centres=np.array([c for c,r,i in eyes]),radii=np.array([r for c,r,i in eyes]),
             rings=np.array([i for c,r,i in eyes]),subdivision=neutral,offsets=skin.v-neutral)
    stats['cageHash'] = sha(file)
    target.with_name('report.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    return stats
