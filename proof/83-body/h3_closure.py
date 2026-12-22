"""Close an accepted prefix independently. Never promote this result as a view lock."""
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np

from h3_sequence import (HERE, HOME, OUTPUT, ROOT, LIMIT, Camera, Cache, Surface, key, read,
                         atomic, encode, digest, read_photo, working_view, fit, checks, fingerprint)
from depth.shell import field, surface, outline, normal_fit
from sculpt.sequence import on_grid
from sculpt import paired


def read_build(home, name):
    file = home/'review'/(name+'.json')
    if not name.isalnum() or len(name)!=64 or digest(file)!=name:
        raise ValueError("Restore the locked record")
    return read(file)


def read_mesh(home, record):
    path = home/'review'/record['glb']
    if path.name!=record['glb'] or digest(path)!=path.stem:
        raise ValueError("Wrong sculpt")
    return Surface.reload(path)[0]


def observations(home, series, pins):
    """Validate all camera and field identities before comparing stages."""
    last = series['stages'][-1]
    end = read_build(home,series['builds'][last['log']['view']])
    raw,working = [],[]
    for i,f in enumerate(end['frames']):
        name = f['name']
        src = read_photo(f['job'],pins,end['span'],name,
                         factor=series['options'].get('factor',1) if i==0 else 1)
        view = replace(src.view,camera=Camera(**f['camera']))
        if any(f[k]!=v for k,v in view.record().items()):
            raise ValueError("Original field no longer matches "+name)
        raw.append(view)
        if i<len(series['stages']):
            stage = series['stages'][i]
            if not f['used'] or stage['log']['view']!=name or stage['camera']!=f['camera']:
                raise ValueError("Order or pose changed")
            src = replace(src,view=view,meta=stage['meta'])
            opts = series['options']
            v = working_view(src,opts['length'],mute=opts['mute'])
            working.append(field.Exposure(name,v.camera,v.foreground,v.z,v.normal,v.valid))
        elif f['used']:
            raise ValueError("An independent check entered the fit")
    return raw,working


def movement(before,after,views):
    out = {}
    for v in views:
        a,x = on_grid(v.camera,before,v.z.shape)
        b,y = on_grid(v.camera,after,v.z.shape)
        joint = (a>=0)&(b>=0)
        changed = np.abs(x[joint]-y[joint])*1000
        out[v.name] = dict(common=int(joint.sum()),changed=int((changed>0).sum()),
            medianMm=float(np.median(changed)),p95Mm=float(np.percentile(changed,95)),
            lost=int(((a>=0)&(b<0)).sum()),added=int(((a<0)&(b>=0)).sum()))
    return out


def voting(exposures,policy):
    """Keep the original fields. Limit which cameras can carve the outline."""
    if policy=='full':
        return exposures
    if policy not in ('level','core','axes'):
        raise ValueError("Unknown camera weighting")
    selected=[]
    for frame in exposures:
        x,y,z=frame.camera.R[2]
        # A profile yaw can differ from 90° after alignment. Use the actual axis.
        axial=abs(y)<.26 and min(abs(x),abs(z))<.38
        decisive=abs(y)<.26 and (policy=='level' or axial or (policy=='core' and z>0))
        selected.append(frame if decisive else replace(frame,silhouette=False,gain=.35*frame.gain))
    if sum(f.silhouette for f in selected)<2:
        raise ValueError("At least two outline observations are required")
    return selected


def close(exposures,step,*,span=.38,blur=.86,passes=4,steps=2,policy='full',levels=0,hands=None):
    """Use the head field at a physical scale suitable for body parts.

    Span here sets local integration lengths, not the character's height.
    """
    exposures = voting(exposures,policy)
    data,origin = field.field(exposures,step,span,truncation=.16,slack=.04)
    if hands is None:
        v,t = surface.exterior(data,origin,step,blur=blur,close=1)
    else:
        v,t = hands.insert(data,origin,step,blur)
    del data
    before = v.copy()
    v = outline.fit_outline(v,t,[e for e in exposures if e.silhouette],span,step,passes=passes)
    v = normal_fit.refine(v,t,exposures,span,step,steps=steps)
    if hands is not None:
        v = hands.protect(before,t,v)
    for _ in range(levels):
        # Preserve the coarse topology. Splitting shared edges gives the
        # measured gradients more samples without carving a new silhouette.
        step *= .5
        v,t = surface.subdivide(v,t)
        candidate = surface.redistribute(v,t,passes=3,shrink=.04)
        v = normal_fit.guarded_update(v,t,candidate-v)
        before = v.copy()
        v = normal_fit.refine(v,t,exposures,span,step,steps=steps,
                              falloff=.042,bias=.045,smooth=6)
        if hands is not None:
            v = hands.protect(before,t,v)
    return Surface(v.astype('f').astype(float),t,np.zeros(len(v),'f'))


def one(cache, series, accepted, raw, exposures, count, settings, environment):
    before = read_mesh(cache.home,accepted)
    if not 3<=count<=len(exposures) or count!=accepted['sequence']['index']:
        raise ValueError("Check count")
    inputs = exposures[:count]
    keep = settings.get('paired',False)
    if keep not in (False,True,'registered'):
        raise ValueError("Unknown front retention setting")
    rear = None
    if keep=='registered':
        rear = next((e for e in inputs if np.allclose(
            e.camera.R[2],-inputs[0].camera.R[2],atol=1.e-7,rtol=0.)),None)
        if rear is None:
            raise ValueError("This prefix has no opposite camera")
    if keep and not series['options'].get('rim'):
        raise ValueError("Use the rim profile to retain the observed front")
    front = read_mesh(cache.home,read_build(cache.home,series['builds'][raw[0].name])) if keep else None
    front_view = raw[0]
    def run(out):
        hands = None
        if settings.get('hands'):
            if keep:
                raise ValueError("Compare hand estimates separately from the two-layer surface")
            from h3_cameras import DIM, RAW
            from h3_distal import Hands
            with np.load(RAW/series['order'][0]/'fields.npz',allow_pickle=False) as data:
                joints = data['pose'].astype(float)*np.array([*DIM,1.])
            joints[:,:2] = (joints[:,:2]+.5)*series['options'].get('factor',1)-.5
            hands = Hands(inputs[0],joints,factor=settings.get('hand_grid',1))
        wrist = settings.get('wrist')
        params = {k:v for k,v in settings.items() if k not in ('paired','hands','hand_grid','wrist','detail')}
        model = close(inputs,hands=None if wrist else hands,**params)
        extra = {}
        if settings.get('detail'):
            from h3_refine import detail as local_detail
            model,extra['refinement'] = local_detail(model,voting(inputs,params.get('policy','full')),
                accepted['span'],settings['step']/2**settings.get('levels',0),settings['detail'])
        if wrist:
            from h3_wrist import isolate, supplied as transition
            model,extra['wrist'] = isolate(model,hands,pitch=wrist)
        if keep:
            model,extra = paired.close(front,front_view.camera,front_view.foreground,model,rear=rear)
        support = fit.support(model,raw[:count],LIMIT)
        # Mark every unsupported vertex of a closed estimate as inferred.
        supplied = support==0
        if hands is not None:
            estimated = hands.inferred(model)
            if wrist:
                estimated |= transition(model.xyz,hands)
            extra['handEstimate'] = int(estimated.sum())
            supplied |= estimated
        extra['supplied'] = int(supplied.sum())
        model = replace(model,prior=supplied.astype('f'))
        path = out/'surface.glb'
        model.export(path,support)
        actual,seen = Surface.reload(path)
        if not all(np.array_equal(a,b) for a,b in (
            (actual.xyz,model.xyz),(actual.faces,model.faces),(support,seen),(actual.prior,model.prior))):
            raise ValueError("Changed GLB")
        detail = surface.topology(actual.xyz,actual.faces)
        if not detail['closed']:
            raise ValueError("Not a single closed exterior")
        if keep:
            extra['export'] = paired.compare_front(front,actual,front_view.camera,front_view.z.shape)
        return dict(topology=actual.topology(),audit=detail,changed=movement(before,actual,raw[:count]),
                    unknown=int((seen==0).sum()),**extra)
    folder,result = cache.stage("Extract closed "+str(count),dict(
        solver=accepted['solver'],settings=settings,environment=environment),run)
    def score(out):
        actual,_ = Surface.reload(folder/'surface.glb')
        return checks.measure(actual,raw,LIMIT)
    checked,stats = cache.stage("Score closed "+str(count),dict(
        solver=folder.name,frames=accepted['calibration']),score)
    glb = cache.blob(cache.read(folder/'surface.glb'),'glb')
    first = result['changed'][raw[0].name]
    record = dict(accepted,stage=f"shell-{count:02d}-{settings['step']}",step=settings['step'],
        source="Closed estimate",label=f"{count:02d} · Closed · {1000*settings['step']:g} mm",
        note=f"Separate extraction. Front lost {first['lost']:,} pixels. Median shared depth change {first['medianMm']:.1f} mm.",
        decision="The head solver closed the observed fields into a new surface. No view lock applies. Pink marks vertices without support within 20 mm.",
        glb=glb,solver=folder.name,check=checked.name,parent=series['builds'][raw[count-1].name],
        diagnostic=result,settings=settings,
        stats=dict(topology=result['topology'],views=stats,unsupported=result['unknown'],supplied=result['supplied']))
    record['closure'] = record.pop('sequence')
    if settings.get('detail'):
        record['label']+=f" · Detail {settings['detail']}"
        record['stage']+=f"-detail{settings['detail']}"
        record['decision']+=" Shared edges split around the head and feet. Detail uses the original views."
    if settings.get('hands'):
        record['label']+=' · Hands'
        record['stage']+='-hands'
        if settings.get('wrist'):
            record['label']+=f" · Local {1000*settings['wrist']:g} mm"
            record['stage']+=f"-local{settings['wrist']}"
            record['decision']+=" Each wrist transition is estimated. The other body triangles retain their original resolution."
        elif settings.get('hand_grid'):
            record['label']+=f" {settings['hand_grid']}×"
            record['stage']+=str(settings['hand_grid'])
        record['decision']+=" Front finger gaps determine shape. Pink includes the estimated thickness of each hand."
    if settings.get('levels',0):
        levels = settings['levels']
        record['label']+=f" · {levels} split"
        record['stage']+=f"-split{levels}"
        record['decision']+=" Each split keeps the coarse connectivity and refits to observed normals."
    if settings.get('policy','full')!='full':
        record['label']+=' · '+settings['policy']
        record['stage']+='-'+settings['policy']
        record['decision']+=' Only the selected outlines carve the field. Other views supply lower-weight range and normals.'
    if keep:
        record.update(stage=f"paired-{count:02d}-{settings['step']}",
            label=f"{count:02d} · Front retained · {1000*settings['step']:g} mm",
            source="Front retained",note="The original front is unchanged at 1× and 2× after export.",
            decision="Front lock only. The opposite side comes from the head solver’s closed fit. "
                     f"{result['missingRear']:,} front rays had no compatible opposite hit. "
                     "This two-layer estimate merges overlapping forms. Check the sides, wrists and toes.")
        if rear is not None:
            record.update(stage=f"registered-{count:02d}-{settings['step']}",
                label=f"{count:02d} · Front + rear range · {1000*settings['step']:g} mm",
                decision="Only the front is locked. The opposite map supplies relief over the closed fit. "
                         f"{result['missingRear']:,} rays lacked both samples. "
                         "The rim is inferred. Inspect narrow limbs and overlapping forms.")
    k = cache.blob(encode(record),'json').split('.')[0]
    entry = dict({name:record[name] for name in ('subject','title','task','stage','label','registration','calibration')},key=k)
    atomic(cache.home/'review/catalog'/(k+'.json'),encode(entry))
    return dict(build=k,**result)


def build(series,counts,settings,home=HOME):
    cache = Cache(home,False)
    env = fingerprint()
    env['shell'] = {p.name:digest(p) for p in (ROOT/'pipeline/depth/shell').iterdir()
                    if p.suffix in ('.py','.cpp','.h')}
    env['adapter'] = digest(Path(__file__))
    if settings.get('hands'):
        env['hands'] = digest(HERE/'h3_distal.py')
    if settings.get('wrist'):
        env['wrist'] = digest(HERE/'h3_wrist.py')
    if settings.get('detail'):
        env['detail'] = digest(HERE/'h3_refine.py')
    raw,exposures = observations(home,series,read(HERE/'h3-turns.json')['files'])
    output = dict(calls=0,retries=0,usd=0,settings=settings,stages={})
    for n in counts:
        parent = series['builds'][raw[n-1].name]
        accepted = read_build(home,parent)
        if accepted['registration']!=read_build(home,series['builds'][raw[0].name])['registration']:
            raise ValueError("Registration changed")
        row = one(cache,series,accepted,raw,exposures,n,settings,env)
        output['stages'][str(n)] = row
        print(n,row['topology'],round(row['audit']['volume']*1000,1),'L',flush=True)
        print(f"http://127.0.0.1:5204/sculpt/?a={parent}&b={row['build']}&v=0",flush=True)
    return output


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('--counts',nargs='+',type=int,required=True)
    cli.add_argument('--step',type=float,default=.006)
    cli.add_argument('--levels',type=int,choices=(0,1,2),default=0)
    cli.add_argument('--detail',type=int,choices=(1,2,3),help="Local refinement of head and feet")
    cli.add_argument('--hands',action='store_true',help="Keep separated front fingers with explicit estimated thickness")
    cli.add_argument('--hand-grid',type=int,choices=(2,3,4,5,6),help="Split sample intervals crossing a hand")
    cli.add_argument('--wrist',type=float,help="Local hand spacing in metres with separate wrist transitions")
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--paired',action='store_true',help="Keep a rim stamp and estimate its far side")
    group.add_argument('--registered',action='store_true',help="Retain the front and incorporate the opposing range")
    cli.add_argument('--policy',choices=['full','level','core','axes'],default='full')
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    keep = 'registered' if args.registered else args.paired
    settings = dict(step=args.step,paired=keep,policy=args.policy)
    if args.levels:
        settings['levels'] = args.levels
    if args.detail:
        settings['detail'] = args.detail
    if args.hands or args.hand_grid:
        settings['hands'] = True
    if args.hand_grid:
        settings['hand_grid'] = args.hand_grid
    if args.wrist is not None:
        if not .0007<=args.wrist<=.004:
            cli.error('Choose a local grid spacing in the range 0.0007 to 0.004 m')
        settings.update(wrist=args.wrist,hands=True,hand_grid=6)
    output = build(read(args.history),args.counts,settings)
    suffix = '-registered' if args.registered else '-paired' if args.paired else '-closed'
    if args.levels:
        suffix += f'-split{args.levels}'
    if args.hands or args.hand_grid:
        suffix += '-hands'+str(args.hand_grid or '')
    if args.wrist:
        suffix += '-local'+str(args.wrist)
    if args.detail:
        suffix += '-detail'+str(args.detail)
    atomic(args.out or OUTPUT/(args.history.stem+suffix+'.json'),encode(output))
