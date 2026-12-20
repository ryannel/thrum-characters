"""Link every study observation to its original receipt and fixed registration."""
from pathlib import Path
import sys
from common import ROOT,HERE,BASE,read,sha,save,np,saved
from report import table,csv_file,num,pct,order,title
from coverage import sources
from data import paths,depth_file
from clay.observations import DENSE
from turnaround.capture import plate

OBSERVATIONS = {'colourDepth':'RGB to Z','colourNormal':'RGB to N','depthNormal':'Z to N'}


def relative(path):
    return str(path.relative_to(ROOT))


def receipts(name):
    """Old observations predate the study attempt ledger. Include them too."""
    src = ROOT/'sources'/name
    saved(name)
    atlas = read(BASE/name/'source.json')
    known = read(HERE/'attempts.json')['attempts']
    index = {x['receiptHash']:k for k,items in known.items() for x in items if x['receiptHash']}
    records = {}
    def add(file,parent):
        receipt = file.with_suffix('.json')
        row = read(receipt)
        assert row['inputs']=={parent.name:sha(parent)} and row['sha256']==sha(file)
        records[relative(file)] = dict(receipt=relative(receipt),receiptHash=sha(receipt),
            ledger=index.get(sha(receipt),'pre-existing reference'),parent=relative(parent),
            **{k:row[k] for k in ('model','prompt','config','inputs','sha256','size')})
    for k in ('mask','depth','normal'):
        add(src/(k+'.png'),src/'front.png')
    trials = read(HERE/name/'coverage.json')['attempts']
    for k,folder in sources(name):
        s = plate(folder)
        file, = read(folder/'sheet.json')['inputs']
        parent = src/file if file=='front.png' else folder/file
        add(s,parent)
        r = trials[k]
        row = records[relative(s)]
        assert row['prompt']==r['prompt'] and row['sha256']==r['sha256'] and sha(folder/'review.json')==r['review']
        row.update(attempt=k,review=r['review'],flags=r['light']['flags'],blocked=r['colourBlocked'],
                   geometryOnly=(folder/'geometry-only.json').exists())
        if row['geometryOnly']:
            assert r['colourBlocked'] and atlas['sheet']==row['sha256']
            row['restriction'] = read(folder/'geometry-only.json')
        if parent!=src/'front.png':
            from turnaround.illumination import checked_conditioning
            from turnaround.conditioning import conditioned
            restored = checked_conditioning(parent,src) if file=='balanced.png' else conditioned(src/'front.png',folder)
            assert sha(restored)==sha(parent)
            row['conditionedFrom'] = sha(src/'front.png')
    all_cohorts = {}
    for path in sorted((HERE/name).glob('*-fields.json')):
        target = path.name.removesuffix('-fields.json')
        _,folder,fields,_ = paths(name,target)
        image = plate(folder)
        depth = depth_file(name,target,fields)
        normal = fields/'normal.png'
        add(depth,image)
        add(normal,image)
        row = records[relative(image)]
        if row['blocked']:
            assert row['geometryOnly'] and target in ('saved','solo')
            assert all(records[relative(file)]['ledger']!='78-depth' for file in (depth,normal))
        all_cohorts[target] = dict(sheet=relative(image),depth=relative(depth),normal=relative(normal),
            includePortrait='atlasFront' in read(path)['views'],fields=path.name,sha256=sha(path))
    report = dict(source=relative(src/'front.png'),portrait=sha(src/'front.png'),recipe=sha(src/'recipe.json'),
            historicalSource=sha(BASE/name/'source.json'),records=records,cohorts=all_cohorts)
    save(HERE/name/'receipts.json',report)
    return report


def colour(name,lines):
    base = HERE/name
    data = read(base/'coverage.json')['attempts']
    light = read(base/'photometry.json')
    assert light['poses']==sha(base/'coverage.json')
    lines.extend(['## Colour and pose','',
        'Each row fits all ten colour cells on the same study 75 head. Positive pitch looks down. The light check reads the original pixels. A failed plate can supply a historical silhouette diagnostic only. The prior exception for geometry remains limited to the old, already captured fields. No failed plate received a new map.',
        '',
        'The identity check uses 22 iris-normalised front landmarks against the chosen portrait, in model mm. Side and nasal columns are the paired lighting tests in EV. Ring EV is the median across eight neighbouring pairs of the area-weighted median absolute difference in linear-light log luminance. It uses mutually visible points at incidence ≥ 0.5 and 1.5 mm smoothing. Misregistration, beard occlusion, texture and illumination can all change this number. Dashes mark missing or restricted evidence.',
        ''])
    rows,summary,poses,areas,angles = [],[],[],[],[]
    for key,c in data.items():
        v = c['views']
        lm = c['identity']
        front = c['light']['front']
        blocked = ', '.join('cell '+i+' '+', '.join(a) for i,a in c['light']['flags'].items())
        status = (blocked or 'blocked') if c['colourBlocked'] else 'clear'
        drift = light['attempts'][key].get('pairs')
        assert (drift is None)==c['colourBlocked']
        ev = np.median([q['absoluteEV'][1] for q in drift[:8]]) if drift else None
        rows.append([key,status,num(lm['medianMm']),num(lm['p95Mm']),
                     num(front['sideEV'],3),num(max(front['nasalEV']),3),num(ev,3),
                     num(100*np.median([z['detail']['fineP75'] for z in v.values()])),
                     num(100*np.median([z['detail']['mediumP75'] for z in v.values()]))])
        ring = c['ring']
        peak = max(c['duplicateChecks'],key=lambda x:x['standardizedCorrelation'])
        s = [x['scaleNative'] for x in v.values()]
        summary.append([key,*[num(v[k]['pose'][4],1) for k in ('above','below')],
                        num(min(ring['steps']),1),num(max(ring['steps']),1),
                        num(max(map(abs,ring['error'])),1),num(max(abs(v[k]['pose'][4]) for k in DENSE[:8]),1),
                        num(min(s),1)+'–'+num(max(s),1),sum(x['clipped'] for x in v.values()),
                        peak['view']+' / '+peak['nearest'],num(peak['standardizedCorrelation'],3)])
        angles.append([key,*[num(x%360,1) for x in ring['azimuth']]])
        for i,k in enumerate(DENSE):
            r = v[k]
            _,_,_,yaw,pitch,roll = (r['pose']+[0.])[:6]
            lm = r.get('checkLandmarks',{})
            near = c['duplicateChecks'][i] if i<8 else {}
            poses.append([key,k,c['colourBlocked'],yaw,pitch,roll,r['scaleNative'],r['clipped'],
                          r['contourMedian'],r['contourP95'],lm.get('count'),lm.get('medianMm'),lm.get('p95Mm'),
                          r['detail']['pixels'],r['detail']['fineP75'],r['detail']['mediumP75'],
                          near.get('nearest'),near.get('standardizedCorrelation')])
        for region,pole in [('crown','above'),('underside','below')]:
            r = c['coverage'][region]
            areas.append([key,region,*[num(r[f],0) for f in ('areaMm2','mainMm2','obliqueGainMm2',
                'poleGainMm2','blindMm2')],num(r['byView'][pole]['pxPerMm2'],1),pct(r['fraction'])])
    csv_file(base/'poses.csv',['attempt','view','blocked','yaw','pitch','roll','nativePxPerMm','borderContact',
             'contourMedianMm','contourP95Mm','projectedSites','projectedMedianMm','projectedP95Mm',
             'pixels','fineP75','mediumP75','closest','standardizedCorrelation'],poses)
    table(lines,['Attempt','Review','ID','ID P95','Side','Nasal','Ring EV','Fine %','Mid %'],rows,2)
    lines.extend(['Fine and mid are median cell P75 contrast in native luminance between the original and a 1.25 px Gaussian, and between 1.25 and 4 px. Only the eroded head interior contributes. Noise, compression, pigment changes and facial hair also affect these detail indicators. [Photometric overlap](photometry.json) includes the pole pairs.',
                  '','### Azimuths from the colour cells','',
                  'Angles follow the requested turn from front toward picture left. The back half is weakly determined by contours and seeded by the requested azimuths. A high thumbnail correlation can reflect a similar silhouette. No detector establishes rear identity.'])
    table(lines,['Attempt',*[str(i*45)+'°' for i in range(8)]],angles)
    table(lines,['Attempt','Above','Below','Min step','Max step','Max miss','Max tilt','px/mm','Edge','Most alike','Corr'],summary)
    lines.extend(['Edge counts cells touching any border, including the cut neck. Every retained cell passed the separate crown and side silhouette test. Max miss is absolute azimuth error. Max tilt is the largest absolute pitch on the level ring. See [all per-cell observations](poses.csv) and [full pose hypotheses](coverage.json) for roll, transferred landmarks, candidate basins, contour error, clipping and angle uncertainty. The profile and rear cameras have no independent facial landmarks.',
        '','### Visible surface before requesting maps','',
        'Area in mm² uses three fixed barycentric samples per triangle. A sample must have a first hit, be inside the photographed outline and have incidence ≥ 0.5. Each gain counts only the newly covered area. The last two columns give projected native pixels per mm² in the named pole and total support from all views. Fine features smaller than the true image detail may be lost even at high pixel density.'])
    table(lines,['Attempt','Region','Total','Main','+ oblique','+ pole','Blind','px/mm²','Seen %'],areas,2)


def registration(name,lines,meta):
    base = HERE/name
    lines.extend(['## From pixels to rays','',
        'Each fit uses a fixed rigid camera and a positive affine depth conversion per view. The camera reports store the full rotation, scale, offsets, pole search alternatives and support hashes. The native fields record the rescaled camera at exact pixel centres. Held errors below are in mm against the prior on disjoint calibration samples. A good prior fit does not prove that the camera or the real surface is correct.',
        '',
        'Rim columns give whole silhouette intersection over union in percent, then symmetric outer-contour P95 distance in native pixels. The three interior checks measure displacement of edge energy. Each entry gives resolved / attempted, then median and P95 displacement in native pixels. Read those distances together with the unresolved counts. Ambiguous templates carry no claim of alignment. No offset enters a fit or changes the scoring rays. The last columns compare the normal map to depth slopes in degrees at two radii.',
        ''])
    fields,calib,summary = [],[],[]
    targets = list(meta['cohorts'])
    for target in targets:
        item = meta['cohorts'][target]
        source = read(base/item['fields'])
        camfile = ('cameras.json' if target=='saved' else target+'/cameras.json')
        assert sha(base/camfile)==source['calibration']
        cameras = read(base/camfile)
        support = read(base/(target+'-support.json'))
        assert support['cameras']==source['calibration']
        geometry = []
        checks = []
        for k in order(target):
            cam = cameras['views'][k]
            z = cam['calibration']
            e = support['views'][k]
            n = e['valid']
            raw = source['views'][k]
            native = raw['camera']
            pose = (cam['pose']+[0.])[:6]
            vals = [native['scale'],*native['offset'],*pose[3:],z['scale'],z['bias'],z['correlation'],
                    z['fitted']['count'],z['held']['count'],z['held']['median'],z['held']['p95']]
            calib.append([target,k,*raw['size'],*vals,*cam['normalSigns'],n,e['unknown'],e['corroborated'],
                          e['contradiction'],e['mixed'],source['calibration']])
            geometry.append([title(target,k),*[num(x,1) for x in pose[3:]],num(native['scale']),
                num(z['scale']),num(z['bias']),num(z['correlation'],3),
                num(z['held']['median']),num(z['held']['p95']),pct(e['corroborated']/n),
                pct(e['contradiction']/n),pct(e['mixed']/n),pct(e['unknown']/n)])
            assert n==sum(e[g] for g in ('corroborated','unknown','contradiction','mixed'))
            r = raw['rim']
            row = [title(target,k)]
            for f in ('depth','normal'):
                row.append(num(100*r[f]['iou'])+' / '+num(r[f]['pixels']['p95'],1))
            angles = [j['degrees']['median'] for j in raw['slope']]
            for g,m in OBSERVATIONS.items():
                test = raw['interior'][g]
                all_,hits = test['all']['n'],test['resolved']
                assert all_==hits['n']+test['unresolved']
                row.append(f"{hits['n']}/{all_}   {num(hits['median'],1)} · {num(hits['p95'],1)}")
                fields.append([target,k,g,*raw['size'],raw['spanPixels'],
                    *[value for key in ('depth','normal') for value in (r[key]['iou'],r[key]['pixels']['p95'],
                       r[key]['omitted'],r[key]['added'])],raw['depthUnavailable'],raw['normalUnavailable'],
                    test['box'],test['radius'],test['skippedAtEdge'],all_,hits['n'],test['unresolved'],
                    hits['within1'],hits['within2'],hits['median'],hits['p95'],*angles,
                    *[j['degrees']['p95'] for j in raw['slope']]])
            checks.append([*row,*[num(x,1) for x in angles]])
        vs = [r for k,r in source['views'].items() if k!='front' or not item['includePortrait']]
        assert len(vs)==10
        med = lambda fn:float(np.median([fn(x) for x in vs]))
        summary.append(['['+target+']('+item['fields']+')',
                        *[num(med(lambda r:r['rim'][s]['iou'])*100,2) for s in ('depth','normal')],
                        *[pct(sum(v['interior'][s]['resolved']['n'] for v in vs)/
                              sum(v['interior'][s]['all']['n'] for v in vs)) for s in OBSERVATIONS],
                        *[num(med(lambda r:r['slope'][j]['degrees']['median']),1) for j in (0,1)]])
        if target not in ('saved','direct','wide'):
            continue
        lines.extend(['### '+target.capitalize()+' evidence','',
            '[Whole-camera calibration]('+camfile+') · [Per-tile offsets]('+item['fields']+
            ') · [Cross-view support]('+target+'-support.json)'])
        table(lines,['View','Yaw','Pitch','Roll','px/mm','Z scale','Z bias','r','Held','Held P95',
            'Agree %','Conflict %','Mixed %','Unknown %'],geometry)
        table(lines,['View','Rim Z','Rim N',*OBSERVATIONS.values(),'0.4 mm','1.6 mm'],checks)
    csv_file(base/'calibration.csv',['target','view','width','height','nativePxPerMm','x','y','z','yaw','pitch','roll',
          'depthScale','depthBias','correlation','trained','held','heldMedianMm','heldP95Mm','normalX','normalY',
          'normalZ','solverRays','unknown','corroborated','contradiction','mixed','sha256'],calib)
    csv_file(base/'registration.csv',['target','view','modalities','width','height','spanPixels',
          *[k+j for k in ('depth','normal') for j in ('IoU','P95Px','omitted','added')],
          'noDepth','noNormal','windowPx','radiusPx','edgeSkips','tried','resolved','unresolved',
          'within1','within2','medianPx','p95Px','median04deg','median16deg','p9504deg','p9516deg'],fields)
    lines.extend(['### All sheet assignments','',
        'Each line uses the ten tiles only. The rim and slope figures are medians across cells. Interior percentages pool resolved and attempted matches. Some rows reuse exactly the same images with different camera calibration or supplementary evidence. See [the source assignments](receipts.json).'])
    table(lines,['Target','Z IoU %','N IoU %','RGB–Z %','RGB–N %','Z–N %','0.4 mm °','1.6 mm °'],summary)
    print(name,len(fields),'interior tests,',len(calib),'gauges',flush=True)


def reach(name,lines):
    lines.extend(['## How much extra surface has depth support?','',
        'The final gauge can differ from the earlier colour-only angle estimate. Here the camera fit starts from the same depth-blind scaffold as the solver. The area reference remains the old exported surface. Three samples per triangle, the final neck cut, view incidence, occlusion and source validity determine whether there is a usable observation. The pole column counts only area newly visible beyond the ring. Its supported subset also has an agreeing depth observation from a second direction. A second direction may corroborate a point at grazing incidence even when it cannot supply a well-sampled patch of its own.',
        '',
        'All areas are mm². The last five columns partition the whole region. An agreeing view has at least one match and no contradiction in its peer tests. Partial means an agreeing view and also a disputed view. Disputed includes mixed evidence inside a single view when no view agrees without contradiction. Unknown has no positive or negative peer evidence. Blind requires inference. All measurements concern the exterior. They cannot establish skin shape beneath a beard.',
        '', '![Coverage and conflicting evidence](reach.jpg)'])
    rows = []
    for cohort in ('saved','direct','wide'):
        path = HERE/name/(cohort+'-reach.json')
        report = read(path)
        assert report['source']==sha(HERE/name/(cohort+'-support.json'))
        for region,r in report['regions'].items():
            first = r['firstSupported']
            assert np.isclose(sum(r['byClass'].values()),r['totalMm2'])
            assert np.isclose(sum(q['totalMm2'] for q in first.values()),r['totalMm2'])
            rows.append(['['+cohort+']('+path.name+')',region,num(r['totalMm2'],0),
                 *[num(first[group]['totalMm2'],0) for group in ('main','oblique','pole')],
                 num(first['pole']['anyAgreement'],0),
                 *[num(r['byClass'][c],0) for c in ('consistent','partial','contradicted','unconfirmed','blind')]])
    table(lines,['Set','Region','Total','Main','+ oblique','+ pole','Pole supported',
                 'Agree','Partial','Disputed','Unknown','Blind'],rows,2)


def main(name):
    meta = receipts(name)
    lines = ['# '+name.capitalize()+' capture review','',
        '[Study](../README.md) · [Sculpt results](README.md) · [Prompt and source receipts](receipts.json) · [Attempt ledger](../attempts.json) · [Camera CSV](calibration.csv) · [Map registration CSV](registration.csv)','',
        'Early denotes the saved 75 evidence. Orla’s actual sheet came from study 68 and her maps from 69. Arun’s early colour remains blocked. Diffuse and balanced use the unlit template. Orbit uses the explicit camera instructions. The replacement is '+
        next(x['attempt'] for x in meta['records'].values() if x['sha256']==meta['records'][meta['cohorts']['direct']['sheet']]['sha256'])+
        '. All new sheet requests used one portrait or its recorded exposure correction. Every new map used the reviewed sheet alone.','']
    colour(name,lines)
    reach(name,lines)
    registration(name,lines,meta)
    (HERE/name/'capture.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    for name in sys.argv[1:]:
        main(name)

