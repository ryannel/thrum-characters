"""Private, portrait-only diffuse scan, registration, clay fit and read-back."""
from pathlib import Path
import json
from banana import ROOT,sha
from . import scaled_recipe
from .capture import prompt,read,save,submit

BASE = ROOT/'.cache/depth'
PRECISION = ROOT/'templates/depth-precision.json'


def command(subparsers,identifier):
    p = subparsers.add_parser('depth',help='Capture or solve a private portrait-only depth study')
    p.add_argument('name',type=identifier)
    p.add_argument('image',type=Path,help='Chosen upright frontal portrait')
    p.add_argument('--recipe',type=Path,default=ROOT/'templates/recipe.json')
    p.add_argument('--views',type=int,choices=(4,10),default=10)
    p.add_argument('--metered',action='store_true',help='Use a separate, exposure-balanced copy after a blocked sheet')
    p.add_argument('--meter-mask',type=Path,
        help='Use existing skin labels from this portrait to meter exposure after a lighting failure')
    p.add_argument('--unlit',action='store_true',help='Use the tested unlit template in a separate directory')
    p.add_argument('--expanded',action='store_true',
        help='Choose finer relative depth codes for the first map request. Absolute depth is less repeatable.')
    p.add_argument('--atlas',type=Path,help='Read a previously reviewed atlas directory (local stages only)')
    p.add_argument('--fields',type=Path,help='Read a separate directory of registered maps (local stages only)')
    p.add_argument('--portrait-fields',type=Path,help='Add existing registered depth, mask and normal of this exact portrait (local stages only)')
    p.add_argument('--evidence',action='store_true',
        help='Save matched clay previews and native depth and signed errors for the checked GLB (offline only)')
    p.add_argument('--balance',action='store_true',
        help='Also test a separate fit to outlines and local depth, retaining the checked GLB (offline only)')
    p.add_argument('--visibility',action='store_true',
        help='Also test the experimental visibility fit using independent depth support (offline only)')
    p.add_argument('--relief',action='store_true',
        help='Also compare directional relief from depth and normals on a separate export (offline only)')
    p.add_argument('--joint',action='store_true',
        help='Also test a separate fit that protects each main camera during the depth and relief search (offline only)')
    stage = p.add_mutually_exclusive_group()
    stage.add_argument('--plan',action='store_true',help='List roles and prompts without writing (default)')
    stage.add_argument('--sheet',action='store_true',help='Request one missing sheet and review its colour (paid)')
    stage.add_argument('--review',action='store_true',help='Rerun the colour and pose review locally')
    stage.add_argument('--maps',metavar='REVIEW_SHA256',help='Request missing fields for a visually checked plate (paid)')
    stage.add_argument('--check-rays',action='store_true',
        help='Check registered silhouettes and range intervals locally before fitting a sculpt')
    stage.add_argument('--offline',action='store_true',help='Check the inputs and solve a private clay GLB locally')


def _folder(args,root):
    base = 'unlit' if args.unlit else 'primary'
    if args.metered or args.meter_mask:
        base = 'unlit-metered' if args.unlit else 'metered'
    if args.meter_mask:
        return root/(base+'-labelled')/sha(args.meter_mask)
    return root/base


def _source(args,root):
    from .conditioning import conditioned
    from .capture import retry
    portrait = args.image.resolve()
    folder = _folder(args,root)
    legacy = False
    if args.atlas:
        folder = args.atlas.resolve()
    if args.metered or args.meter_mask:
        previous = root/'unlit' if args.unlit and (root/'unlit/review.json').is_file() else root/'primary'
        retry(portrait,previous)
        return folder,conditioned(portrait,folder,create=args.sheet,meter_mask=args.meter_mask),legacy
    if args.atlas and (folder/'illumination.png').exists():
        return folder,conditioned(portrait,folder),legacy
    if args.atlas and (folder/'balanced.png').exists():
        # A previous unlit scan may have used a portrait-derived exposure
        # mask. Reproduce it from the original, including its whole chain.
        from clay.poles import verified
        from .illumination import checked_conditioning
        verified(folder,portrait.parent)
        ref = checked_conditioning(folder/'balanced.png',portrait.parent)
        if sha(portrait)!=sha(portrait.parent/'front.png'):
            raise ValueError('Different source of the earlier unlit study')
        return folder,ref,True
    return folder,portrait,legacy


def execute(args,cfg):
    local = args.offline or args.check_rays
    for option in ('joint','relief','visibility','balance','evidence'):
        if getattr(args,option) and not args.offline:
            raise ValueError(f'Use --{option} only with --offline')
    if args.portrait_fields and not local:
        raise ValueError('Use --portrait-fields with --offline or --check-rays')
    if (args.atlas or args.fields) and (not local or args.metered or args.meter_mask or args.unlit):
        raise ValueError('Use imported inputs with --offline or --check-rays')
    if args.fields and not args.atlas:
        raise ValueError('Supply --atlas with --fields')
    cfg = scaled_recipe(cfg)
    portrait = args.image.resolve()
    digest = sha(portrait)
    root = BASE/args.name/digest
    if not (args.sheet or args.maps or args.review or local):
        folder = _folder(args,root)
        roles = ['sheet','depth','normal']
        ref = 'exposure-balanced portrait' if args.metered or args.meter_mask else 'chosen portrait'
        if args.meter_mask:
            ref = 'one portrait, exposure metered with existing labels '+sha(args.meter_mask)
        print(json.dumps(dict(portrait=digest,recipe=sha(args.recipe),root=str(folder),
            views=args.views,paid=False,publication=False,studioJobs=0,
            approvedReviewRequired=True,requests=[dict(role=role,prompt=prompt(role,
                unlit=args.unlit and role=='sheet',wide=args.expanded and role=='depth'),
                conditioning=ref if role=='sheet' else 'approved sheet',
                submitted=(folder/(role+'-submission.json')).is_file()) for role in roles]),indent=2))
        return
    from . import admit,conditioning
    atlas,ref,legacy = _source(args,root)
    fields = args.fields.resolve() if args.fields else atlas
    if args.sheet or args.review:
        if args.sheet:
            # Refuse an unusable input before a request. The transport
            # never resends an ambiguous attempt or replaces a receipt.
            conditioning.frontal(portrait)
            submit('sheet',ref,atlas,expected=sha(ref),paid=True,unlit=args.unlit)
        result = admit.review(atlas,ref,cfg)
        print('Inspect',atlas/'preview.jpg','and',atlas/'review.json')
        if result['blocked']:
            raise ValueError('Colour not approved. No fields requested.')
        print('After visual review use --maps',sha(atlas/'review.json'))
        return
    if args.maps:
        image = admit.approved(atlas,ref,args.maps)
        for k in ('depth','normal'):
            submit(k,image,fields,paid=True,expected=sha(image),portrait=ref,review=args.maps,
                   wide=args.expanded and k=='depth')
        print('Capture complete. Use --offline to register, fit and check the exported result.')
        return
    from .inputs import pack
    from .fields import audit
    from clay import registration,depth_fit
    from dataclasses import asdict
    from hashlib import sha256
    review = sha(atlas/'review.json')
    if args.expanded and not read(fields/'depth-submission.json').get('wide'):
        raise ValueError('The selected maps used the ordinary range. Omit --expanded to replay them.')
    options = dict(source=digest,review=review,recipe=cfg,
                   fields=[sha(fields/(k+'.png')) for k in ('depth','normal')],
                   fit=asdict(depth_fit.Recipe()))
    close = args.portrait_fields
    if close:
        options['close'] = {k:sha(close/k) for k in ('front.points.json','depth.png','normal.png','mask.png')}
    key = sha256(json.dumps(options,sort_keys=True).encode()).hexdigest()
    dest = root/('checks' if args.check_rays else 'experiments')/key
    packed,cal,native = (dest/k for k in ('input','registered','native'))
    result = dest/str(args.views)
    pack(portrait,cfg,atlas,fields,packed,review,reference=ref,legacy=legacy,portrait_fields=close,
         meter_mask=args.meter_mask)
    registration.prepare(packed,cal)
    reg = read(cal/'cameras.json')
    raw = audit(atlas,fields/'depth.png',fields/'normal.png',cal,native,portrait=close,packed=packed)
    limits = read(PRECISION)['limits']
    if args.check_rays:
        from .ray_check import inspect
        inspect(atlas,cal,native,result,limits,args.views)
        print('Private ray check',result/'index.json')
        print('Preview',result/'preview.jpg')
        return
    support = None
    if args.evidence or args.visibility:
        from .support import prepare
        support = prepare(native,raw,result/'support',limits,reg['span'],args.views)
        print('Native source support',support.folder/'index.json',flush=True)
    target = result/'clay.glb'
    stats = depth_fit.fit(packed,cal,target,count=args.views,native=native)
    print('Private candidate',target,'SHA256',stats['sha256'],flush=True)
    scores = compare(target,reg,cal,raw,native,limits)
    save(result/'score.json',scores)
    from sculpt.finish import fit as finish
    checked = result/'checked'/'clay.glb'
    info = finish(target,cal,checked)

    def report(file,fit,label):
        if args.evidence:
            from .diagnostic import Evidence
            out = file.parent/'evidence'
            with Evidence(out,atlas,portrait,reg) as log:
                final = compare(file,reg,cal,raw,native,limits,evidence=log,support=support)
            print('Private previews and native measurements',out/'index.json',flush=True)
        else:
            final = compare(file,reg,cal,raw,native,limits,support=support)
        if final['glb']!=fit['sha256'] or fit['published'] is not False:
            raise ValueError('Changed candidate during measurement')
        save(file.with_name('score.json'),final)
        print(label,file,'SHA256',fit['sha256'],flush=True)
        print('Experimental only. Independent required views',final['acceptance'],flush=True)

    report(checked,info,'Checked candidate')
    # Each candidate branches from the same checked geometry and evidence.
    for enabled,folder,label,options in (
            (args.balance,'balanced','Coupled',{}),
            (args.visibility,'visibility','Visibility',dict(support=support)),
            (args.relief,'relief','Relief',dict(directional=True)),
            (args.joint,'joint','Joint',dict(joint=True))):
        if not enabled:
            continue
        from clay import balance
        extra = result/folder/'clay.glb'
        refined = balance.fit(packed,cal,native,checked,extra,limits,count=args.views,**options)
        report(extra,refined,label+' candidate')


def compare(target,reg,cal,raw,native,limits,*,evidence=None,support=None):
    """Score only the re-imported GLB with the original sealed observations."""
    import numpy as np
    from .fields import measurement
    from clay import score
    if raw['calibration']!=sha(cal/'cameras.json') or reg!=read(cal/'cameras.json'):
        raise ValueError('Different registration')
    fixture = score.Fixture.load(cal,reg)
    geometry = fixture.geometry(target)
    results = {}
    by_support = {}
    for key in raw['views']:
        view = measurement(native,key,raw,normals=True)
        with np.load(native/(key+'.npz'),allow_pickle=False) as data:
            domain = data['domain']
        windows = score.windows(view,fixture,domain)
        result,fields,hit,z = score.measure(view,geometry,domain,windows,limits,fixture.span)
        if support is not None:
            by_support[key] = support.measure(view,fields,windows,result)
        if evidence is not None:
            evidence.add(view,geometry[0],domain,hit,z,fields,result)
        del fields,hit,z
        results[key] = result
        print(key,'depth',result['depth']['median'],'p95',result['depth']['p95'],
              'within',result['depth']['within'],'coverage',result['depth']['coverage'],flush=True)
    scores = dict(glb=sha(target),calibration=raw['calibration'],evidence=sha(native/'registration.json'),
                  limits=limits,views=results,acceptance=score.certify(results),published=False)
    if support is not None:
        scores['support'] = dict(index=sha(support.folder/'index.json'),views=by_support)
    if evidence is not None:
        evidence.seal(scores)
    return scores
