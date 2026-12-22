"""Grow a hollow surface one observation at a time using the head solver.

A stage can depend on the accepted prefix and its incoming camera only.
Later frames and never-fitted photographs enter a separate scoring pass.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from h3_body import HERE, ROOT, RAW, HOME, Camera, Surface, digest, read, fit, job
from h3_cameras import read_photo, prepare_front, initialise, refine, working_view, corroborate
from h3_orbit import plan, check_receipt
from sculpt import checks
from sculpt.store import Cache, atomic, encode, key
from sculpt.sequence import Sequence, as_surface

OUTPUT = RAW.parent / 'sequence'
PROFILES = {
    'range':dict(length=0.,mute=False,correct=False,align=False),
    'relief':dict(length=.009,mute=True,correct=True,align=False),
    'register':dict(length=.009,mute=True,correct=True,align=True),
    'near':dict(length=.009,mute=True,correct=True,align=True,
                strategy=dict(tangents=True,reconcile=True,max_departure=.036,horizon=.04,overlap=2)),
    'bounded':dict(length=.009,mute=True,correct=True,align=True,
                   strategy=dict(tangents=True,reconcile=True,max_departure=.079,horizon=.05,overlap=2,shrink=0)),
    'rim':dict(length=.009,mute=True,correct=True,align=True,rim=True,
               strategy=dict(tangents=True,reconcile=True,max_departure=.079,horizon=.05,overlap=2,shrink=0)),
    'fixed':dict(length=.009,mute=True,correct=True,align=True,rim=True,fixed=True,
                 strategy=dict(tangents=True,reconcile=True,max_departure=.079,horizon=.05,overlap=2,shrink=0)),
}
LIMIT = .02
PROFILES["hybrid"] = dict(PROFILES["rim"],profiles=True)
PROFILES["dense"] = dict(PROFILES["hybrid"],factor=2)
PROFILES["detail"] = dict(PROFILES["dense"],local=True)
PROFILES["supplement"] = dict(PROFILES["detail"],tiles=True)
PROFILES["opposite"] = dict(PROFILES["detail"],opposite=True)
PROFILES["oppositeTiles"] = dict(PROFILES["supplement"],opposite=True)
PROFILES["opposingPairs"] = dict(PROFILES["opposite"],pairs=True)
PROFILES["regional"] = dict(PROFILES["oppositeTiles"],pairs=True)
PROFILES["balanced"] = dict(PROFILES["opposingPairs"],origin=True)
PROFILES["balancedTiles"] = dict(PROFILES["regional"],origin=True)
PROFILES["framed"] = dict(PROFILES["supplement"],poses="detail")
PROFILES["framedPairs"] = dict(PROFILES["regional"],poses="opposingPairs")
PROFILES["landmarks"] = dict(PROFILES["detail"],poses="detail",landmarks=True)
PROFILES["landmarkTiles"] = dict(PROFILES["supplement"],poses="detail",landmarks=True)


def fingerprint():
    import scipy
    files = [HERE/name for name in ('h3_body.py','h3_cameras.py','h3_colour.py','h3_angles.py',
                                    'h3_outline.py','h3_sequence.py','h3_local_relief.py','h3_sensors.py')]
    for d in ('sculpt','depth','depth/shell'):
        files += [f for f in (ROOT/'pipeline'/d).iterdir() if f.suffix in ('.py','.cpp','.h')]
    files += list((ROOT/'pipeline').glob('raster.*'))
    return dict(python=platform.python_version(),machine=platform.machine(),
                system=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
                opencv=cv2.__version__,code={str(p.relative_to(ROOT)):digest(p) for p in files})


def inputs(cast,pins,order=None):
    rows = {r["view"]:r for r in plan(cast,pins)}
    names = list(order or rows)
    if not names or names[0]!="front" or len(set(names))!=len(names) or set(names)-set(rows):
        raise ValueError("Specify a unique list starting with front")
    for slot in names:
        row = rows[slot]
        if not row["image"] or not row["fields"]:
            raise ValueError(f"Unpinned input {slot}. Choose a reviewed photograph first.")
        check_receipt(row,read(RAW/row['job']/'receipt.json'))
    return [rows[n] for n in names]


def prepare(photo, first, sequence, options):
    if options.get("local"):
        photo = replace(photo,meta=dict(photo.meta,local=True))
    if first is None:
        raw = prepare_front(photo)
    else:
        raw = initialise(first, photo)
        if not options['correct']:
            # Re-anchor the uncorrected range at the image centre.
            raw = replace(raw,meta=dict(raw.meta,slope=0.))
        if options.get("opposite") and photo.meta['angle']==[180,0]:
            from sculpt.opposite import aligned
            camera,info=aligned(first.view,raw.view)
            raw=replace(raw,view=replace(raw.view,camera=camera),
                        meta=dict(raw.meta,fit="opposite" if info["accepted"] else "no outline gain",opposite=info))
        elif options['align']:
            use_bundle = ((options.get('fixed') and len(sequence.views)>=2) or
                          (options.get("profiles") and abs(photo.meta["angle"][0])==90))
            method = corroborate if use_bundle else refine
            raw = method(first,raw,sequence,working_view(raw,options['length'],mute=options['mute']))
        if options.get("pairs") and photo.meta['angle']!=[180,0]:
            from sculpt.opposite import antipode
            peer = min(sequence.views,key=lambda p: p.camera.R[2]@raw.view.camera.R[2])
            if peer.camera.R[2]@raw.view.camera.R[2] < -np.cos(np.deg2rad(10.)):
                guess,trace = antipode(peer,raw.view)
                previous = raw.meta.get('fit')
                if trace['accepted']:
                    raw = replace(raw,view=replace(raw.view,camera=guess))
                raw=replace(raw,meta=dict(raw.meta,priorFit=previous,opposite=trace,
                            fit="opposite" if trace["accepted"] else previous))
    prepared = working_view(raw,options['length'],mute=options['mute'])
    if options.get("origin") and first is not None:
        from sculpt.opposite import range_origin
        cam,trace=range_origin(sequence.views,prepared)
        raw=replace(raw,view=replace(raw.view,camera=cam),meta=dict(raw.meta,rangeOrigin=trace))
        prepared=replace(prepared,camera=cam)
    return raw, prepared


def save_stage(directory, seq, accepted):
    view = accepted[-1]
    obs = [v.view for v in accepted]
    measured = fit.support(seq.surface, obs, LIMIT)
    actual = seq.export(directory/'surface.glb', measured)
    np.savez(directory/'stamp.npz',q=seq.mesh[0],faces=seq.mesh[1],code=seq.mesh[2])
    return dict(camera=view.view.camera.record(),meta=view.meta,log=seq.log[-1],
                pixels=seq.triangles.copy(),topology=actual.topology(),
                unsupported=int((measured==0).sum()))


def restore_stage(folder, data, sequence, photo, options):
    raw = replace(photo,meta=data['meta'],view=replace(photo.view,camera=decoded_camera(data['camera'])))
    incoming = working_view(raw,options['length'],mute=options['mute'])
    with np.load(folder/'stamp.npz',allow_pickle=False) as arrays:
        mesh = tuple(arrays[k] for k in ('q','faces','code'))
    if sequence is None:
        sequence = Sequence(incoming,raw.meta['span'],rim=options.get('rim',False))
    else:
        for old,new in zip(sequence.mesh,mesh,strict=True):
            if not np.array_equal(old,new[:len(old)]):
                raise ValueError("A prior vertex, triangle or normal changed on disk")
        surface = as_surface(sequence.front,mesh)
        sequence.verify(surface)
        sequence.mesh,sequence.surface = mesh,surface
        sequence.register(incoming)
        sequence.log.append(data['log'])
    if sequence.triangles!=data['pixels']:
        raise ValueError("A stored first-hit triangle changed")
    actual,_ = Surface.reload(folder/'surface.glb')
    if not all(np.array_equal(a,b) for a,b in (
            (actual.xyz,sequence.surface.xyz),(actual.faces,sequence.surface.faces))):
        raise ValueError("Cached GLB no longer matches the range stamp")
    sequence.verify(actual)
    return raw,sequence


def decoded_camera(record):
    """Keep scalar promotion identical to freshly measured camera scales."""
    return Camera(**dict(record,scale=np.float64(record["scale"])))


def same_pose(photo,template,options,first=None):
    """Keep calibration independent of supplementary gradients and later views."""
    meta=template["meta"]
    if any(meta.get(k)!=photo.meta.get(k) for k in ("angle","job","span","sampleFactor","inside","usable")):
        raise ValueError("Different source or sample grid in camera pass")
    camera=decoded_camera(template["camera"])
    if options.get("landmarks") and first is not None:
        from h3_cameras import centres, PAIRS
        from h3_optics import registered
        xyz = centres(first)
        fitted = registered(dict(joints=photo.joints[:,:2],base=camera),
            dict(joints=first.joints[:,:2],base=first.view.camera),xyz[:,2],0.)
        def loss(cam):
            return float(np.median(np.linalg.norm(cam.project(xyz)[:,:2]-photo.joints[PAIRS,:2],axis=1)))
        meta = dict(meta,fit="landmarks",priorCamera=camera.record(),
                    jointMedian=dict(before=loss(camera),after=loss(fitted)))
        camera = fitted
    updated=replace(photo,view=replace(photo.view,camera=camera),
                    meta=dict(meta,local=options.get('local',False),tiles=photo.meta.get('tiles'),
                              calibrationPass=template["source"]))
    return updated,working_view(updated,options['length'],mute=options['mute'])


def solve(cache, rows, photos, options, environment, poses=None):
    sequence = None
    accepted, history = [], []
    parent = None
    for row,photo in zip(rows, photos,strict=True):
        name = photo.view.name
        pose = None if poses is None else poses[len(accepted)]
        def build(folder):
            nonlocal sequence
            raw,incoming = (same_pose(photo,pose,options,accepted[0] if accepted else None) if pose else
                            prepare(photo, accepted[0] if accepted else None, sequence, options))
            if sequence is None:
                sequence = Sequence(incoming,raw.meta['span'],rim=options.get('rim',False))
            else:
                sequence.add(incoming,max_step=.016,**options.get('strategy',{}))
            accepted.append(raw)
            return save_stage(folder,sequence,accepted)

        deps = dict(parent=parent,photo=photo.view.record(),meta=photo.meta,job=row['job'],
                    image=row['image'],fields=row['fields'],options=options,environment=environment)
        if pose is not None:
            deps['pose']=pose
        folder,data = cache.stage("Commit "+name,deps,build)
        if cache.trace[-1]['state']=='reuse':
            raw,sequence = restore_stage(folder,data,sequence,photo,options)
            accepted.append(raw)
        parent = folder.name
        history.append((folder,data))
        a = data['log']['after']
        print(name,cache.trace[-1]['state'],a['hits'],'of',a['inside'],'outside',a['outside'],
              'triangles',data['topology']['triangles'],'locks',len(data['pixels']),flush=True)
    return history,accepted

def angle(camera):
    a,b,c = camera.R[2]
    return np.round(np.degrees([np.arctan2(a,c),np.arcsin(np.clip(b,-1,1))]),2).tolist()


def frames_for(cache, readings, span):
    return [dict(**r.view.record(),name=r.view.name,job=r.meta["job"],target=r.meta["angle"],
                 angle=angle(r.view.camera),bias=float(r.view.camera.offset[2]),
                 images=job.frame_images(cache,r.view,r.rgb,span)) for r in readings]


def reference_for(cast,book,order):
    """Only point to a native review containing the actual ordered photographs."""
    jobs = {row["job"] for row in inputs(cast,book["files"],order)}
    for role in ("orbitSelected","orbitReserve","orbitTen"):
        if jobs<=set(book["groups"].get(role,{}).get("jobs",())):
            return book["published"].get(role)
    return None


def publish(cache, cast, profile, options, history, accepted, checks_only, pins, reference=None):
    """Expose comparable GLBs in the shared viewer. The solver never sees checks_only."""
    span = cast['heightMetres']
    readings = accepted+checks_only
    views = [r.view for r in readings]
    frames = frames_for(cache,readings,span)
    cal = key(frames)
    reg = key([v.record() for v in views])
    parent = None
    family = key([folder.name for folder,_ in history])
    builds,records = {},[]
    for i,(folder,data) in enumerate(history,1):
        name = data["log"]["view"]
        stage = f'{profile}-{family[:16]}-{i:02d}'
        def score(out):
            actual,_ = Surface.reload(folder/'surface.glb')
            return checks.measure(actual,views,LIMIT)
        checked,stats = cache.stage("Score "+name,dict(solver=folder.name,frames=cal),score)
        glb = cache.blob(cache.read(folder/'surface.glb'),'glb')
        own = data['log']['after']
        previous = data['log'].get('previous',{})
        note = ("One open front sheet. The rim uses nearest valid range on "
                f"{data['log']['support']:,} unsupported samples." if i==1 else
                f"{own['gained']:,} new foreground hits. {len(previous)//2} earlier "
                "view(s) checked at 1× and 2× after GLB export.")
        record = dict(schema=1,subject=cast['id']+'-h3-sequence',title=cast['id'].title()+' · Ordered views',
            task="3.1",stage=stage,label=f"{i:02d} · {name} · {profile}",note=note,
            parent=parent,settings=options,inputs={r.meta['job']:pins[r.meta['job']]['image.png'] for r in readings},
            decision="A hollow range study. Samples outside the reference remain locked. Open edges and missing observations stay visible.",
            scale=f"{span:g} m design height",rights="Private adult character study",absolute=False,
            units='m',span=span,step=1/accepted[0].view.camera.scale,calibration=cal,registration=reg,
            solver=folder.name,check=checked.name,glb=glb,source='Predicted fields',
            frames=[dict(f,used=j<i) for j,f in enumerate(frames)],
            stats=dict(views=stats,topology=data['topology'],unsupported=data['unsupported'],supplied=0),
            diagnostic=dict(stage=data['log'],pose=data['meta'],pixels=data['pixels']),
            sequence=dict(profile=profile,index=i,total=len(accepted),family=family,reference=reference,
                          control=[p.view.name for p in checks_only]))
        parent = cache.blob(encode(record),'json').split('.')[0]
        builds[name] = parent
        records.append(dict({k:record[k] for k in ('subject','title','task','stage','label','registration','calibration')},
                            key=parent))
    for entry in records:
        atomic(cache.home/'review/catalog'/(entry['key']+'.json'),encode(entry))
    return builds


def run(cast, pins, profile, *, order=None, held=(), dry=False, reference=None, home=HOME, public=True):
    rows = inputs(cast,pins,order)
    options = PROFILES[profile]
    span = cast['heightMetres']
    if any(h not in pins for h in held):
        raise ValueError("Pin all comparison captures first")
    images = [r['image'] for r in rows]+[pins[h]["image.png"] for h in held]
    if len(set(images))!=len(images):
        raise ValueError("A check photo cannot also enter the fit or repeat")
    report = dict(subject=cast['id'],profile=profile,calls=0,retries=0,usd=0,options=options,
                  order=[r['job'] for r in rows],held=list(held))
    if dry:
        return report
    start = time.perf_counter()
    cache = Cache(home,False)
    photos = [read_photo(r["job"],pins,span,factor=options.get('factor',1) if i==0 else 1)
              for i,r in enumerate(rows)]
    env = fingerprint()
    poses = None
    if options.get("poses"):
        base = PROFILES[options['poses']]
        if base.get("tiles") or base.get("factor",1)!=options.get("factor",1):
            raise ValueError("Use a non-supplemented camera pass with the same grid")
        calibration,_ = solve(cache,rows,photos,base,env)
        poses = [dict(source=p.name,camera=d['camera'],meta=d['meta']) for p,d in calibration]
        report['poses'] = [p['source'] for p in poses]
    if options.get('tiles'):
        from h3_local_relief import bind
        photos = [bind(p) for p in photos]
    if options.get('landmarks'):
        env = dict(env,landmarks=digest(HERE/'h3_optics.py'))
    history,accepted = solve(cache,rows,photos,options,env,poses)
    controls = []
    for i,h in enumerate(held,1):
        photo = read_photo(h,pins,span)
        photo = replace(photo,view=replace(photo.view,name=f'Check {i} · '+photo.view.name))
        controls.append(initialise(accepted[0],photo))
    if public:
        report['builds'] = publish(cache,cast,profile,options,history,accepted,controls,pins,reference)
    report.update(stages=[dict(solver=f.name,**d) for f,d in history],
                  trace=cache.trace,seconds=round(time.perf_counter()-start,2))
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--subject',type=Path,default=HERE/'orla-orbit.json')
    cli.add_argument('--profile',choices=PROFILES,default='relief')
    cli.add_argument('--order',nargs='+')
    cli.add_argument('--held',nargs='*',default=[])
    cli.add_argument('--plan',action='store_true')
    cli.add_argument('--no-publish',action='store_true')
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    book = read(HERE/'h3-turns.json')
    cast = read(args.subject)
    ref = reference_for(cast,book,args.order)
    result = run(cast,book['files'],args.profile,order=args.order,held=args.held,dry=args.plan,
                 reference=ref,public=not args.no_publish)
    if args.plan:
        print(json.dumps(result,indent=2))
    else:
        path = args.out or OUTPUT/(cast['id']+'-'+args.profile+'.json')
        atomic(path,encode(result))
        print(path,result['seconds'],'seconds',flush=True)
        if 'builds' in result:
            keys = list(result['builds'].values())
            print(f'http://127.0.0.1:5204/sculpt/?a={keys[0]}&b={keys[-1]}&v=0')
