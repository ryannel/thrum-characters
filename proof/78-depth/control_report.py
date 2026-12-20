"""Readable clean-room tests, negative cases and the route from rays to rigs."""
from common import HERE, ROOT, CACHE, read, sha, np
from control import MAIN,DEST
from report import table, num,pct
from depth.evaluate import all_pass
from experiment import variants,SOURCES,CHECKED
from compare import check_export

HEADS = [('head','500 independent displacements','precision','ellipsoid'),
         ('hm-head','18 controls on the subdivided head','hm-precision','hm-control'),
         ('bounded','2,756 independent cage sites','free-precision','bounded-control')]


def heads(lines):
    lines.extend(['## Known geometry','',
        'Each target is representable in its declared displacement basis. Render the maps, set the precision, then give the solver only the start mesh, basis, cameras and depth samples. The solver receives neither the answer nor target vertex correspondences. The final depth comes from positions read back from the exported GLB. The first four cameras are level. Each fifth camera is a different off-grid yaw and pitch, withheld until evaluation.',
        '',
        'The one-pixel erosion applies only at the outside silhouette. Interior occlusion edges stay in the test. [A second rasteriser](control.py) evaluates triangles in double precision at integer pixel centres. For each camera measure the largest discrepancy against the source raster. Repeat after rounding coordinates to float32 metres, and after moving the stored coordinates to their adjacent lower and higher representable numbers. The larger of those four maxima plus the direct discrepancy covers the two passes. These are empirical precision measurements on the clean targets. They are separate from the tolerance for real maps.',
        '',
        'Start gives the percentage already within the per-camera limit before fitting. Every pass requires a hit and an in-tolerance measurement at **every** valid pixel. All distances in the table are model mm.'])
    rows = []
    for tag,title,stamp,glb in HEADS:
        s = read(DEST/(tag+'.json'))
        precision = read(DEST/(stamp+'.json'))
        if 'precision' in s:
            assert s['precision']==sha(DEST/(stamp+'.json'))
            precision = precision['precision']
        assert s.get('glb',s.get('sha256'))==sha(CACHE/(glb+'.glb'))
        assert s.get('correctInputMaxMotion',s.get('unchanged'))==0.
        assert not all_pass(s['start'],MAIN)
        assert all_pass(s['exported'],[*MAIN,'held'])
        for k,r in s['exported'].items():
            v = r['depth']
            assert v['tolerance']==precision[k]['tolerance']
            assert v['valid']==v['covered']==v['agreeing']==precision[k]['interior']
            before = pct(s['start'][k]['depth']['within']) if k in s['start'] else '—'
            rows.append([f'[{title}](control/{tag}.json)',k,before,
                         f"{v['agreeing']:,} / {v['valid']:,}",num(v['median'],7),num(v['p95'],7),
                         num(v['worstObserved'],7),f"[{num(v['tolerance'],7)}](control/{stamp}.json)"])
    table(lines,['Target','Camera','Start %','Within / valid','Median','P95','Worst','Limit'],rows,2)
    s = read(DEST/'bounded.json')
    f = read(DEST/'free.json')
    assert s['precision']==f['precision'] and s['start']==f['start']
    assert s['controller']==sha(ROOT/'pipeline/depth/optimize.py')
    assert not all_pass(f['exported'],MAIN)
    lines.extend(['* The [first test](control.py) adds a smooth shape change and a small bump on an irregular triangular ellipsoid. Moving the bump coefficient by 3.5 mm changes the tallest sampled site by 2.314046 mm. The re-imported result measures 2.314042 mm. The largest displacement error in this intervention is under 0.000008 mm.',
        '* The [second test](hm08.py) uses the HM08 subdivision stencils and skin export. Controls cover the bridge root, tip, both wings, lid margins, lips, philtrum, cheeks, chin, jaw, ears, back and crown. Changes in visibility and the subdivision surface are part of the test.',
        '* The [third test](free.py) uses the same protected head directions as the portrait solver. The starting mesh determines which controls see at least one square mm of incidence-weighted data. The solver can vary those 2,756 sites independently. The largest starting vertex change is 1.606 mm. All three correct-start checks move by exactly zero.',
        '',
        '### A failed clean control','',
        'With the undamped driver, a change of first hit on a weakly observed triangle can send the next update outside its linear approximation. The large [free-cage test diverged](control/free.json). It failed all four views. The failed GLB is isolated from the viewer. The [bounded driver](../../pipeline/depth/optimize.py) uses the same range derivative and changes the trial step. It renders again before acceptance, assigns missing samples the maximum loss, and adjusts diagonal damping. It uses no target vertex positions. The [second run](control/bounded.json) used exactly the same cameras, target, start, basis and precision file. Maximum remaining vertex error before export was '+num(s['maximumPositionErrorMm'],8)+' mm.',
        '',
        'The [same bounded driver on the first control](control/transfer/head.json) passes all main and held rays, with the original precision file unchanged. These controls isolate range reconstruction. The photographic fit uses the same first-hit Jacobian and normal equations with a different update policy, landmark restrictions, a shape prior, contacts, and noisy normal and contour observations. Success on clean ranges does not certify those additional operations.',''])


def bias(lines):
    s = read(DEST/'bias.json')
    assert s['precision']==sha(DEST/'free-precision.json')
    assert s['regularizedFixedMm']==0 and s['stages']['continued']['allRays']
    assert s['recipe']==read(HERE/'frozen.json')['design']['recipe']
    lines.extend(['### What the photographic regularisation costs','',
        'The [bias experiment](bias.py) starts the production cage update from the unmodified template on the same clean free-cage maps. It keeps the standard relative displacement, strain and bending penalties, the four cage iterations, range robustifier and anatomical directions. It omits estimated landmarks, normals, outline constraints, eye inserts and finishing. The zero-noise reference lets us isolate bias in that update. Its correct-start run has zero motion.',
        '',
        'The first row group uses the actual regularised result. The second keeps the estimated displacements on the 2,756 permitted directions of the clean control, setting unsupported changes back to rest. The last continues from that estimate using bounded range steps in the same basis without the photographic prior. Every stage is exported, read back and tested. Large isolated maxima occur at depth discontinuities even with submillimetre median error.'])
    rows = []
    for k,item in s['stages'].items():
        assert item['sha256']==sha(CACHE/('bias-'+k+'.glb')) and item['safety']['ok']
        for name,ray in item['rays'].items():
            r = ray['depth']
            rows.append([k,name,f"{r['agreeing']:,} / {r['valid']:,}",*[num(r[p],7)
                          for p in ('median','p95','worstObserved')]])
    table(lines,['Stage','View','Within / valid','Median mm','P95 mm','Worst mm'],rows,2)
    lines.extend(['[Recorded steps](control/bias.json) · [Terminal output](checks/bias.txt) · [GLB validation](checks/glb-measured.txt)',
        '',
        'The photographic update alone fails this clean precision test. Removing its shape prior allows an exact recovery on these mutually consistent maps. Doing so indiscriminately on contradictory real captures would also give inconsistent ranges more influence.',''])


def negative(lines):
    s = read(DEST/'transfer/head.json')
    assert s['correctInputMaxMotion']==0 and all_pass(s['exported'],[*MAIN,'held'])
    assert all_pass(s['restoredRange'],MAIN) and all_pass(s['resection'],MAIN)
    assert not all_pass(s['wrongPose'],MAIN) and not all_pass(s['wrongScale'],MAIN)
    assert not all_pass(s['conflict'],[*MAIN,'conflict'])
    assert s['singleBadView']['conflict']['depth']['far']['largest']==99
    lines.extend(['## Labels, scales and incompatible data','',
        'First evaluate the right shape through deliberately wrong poses or an incorrect range conversion. Then start again with the wrong shape, correct the affected calibration only and solve. The camera test estimates a rigid weak-perspective projection from 17 noncoplanar fiducials. Ten more are held out. The range test uses a global positive scale and offset on separate fiducials. These controls assume known correspondences. They do not measure the reliability of facial landmark detection.',
        '',
        'The last two tests include an extra copy of the front with a 3 mm discrepancy on an 11 by 9 pixel rectangle beginning at (166, 154). On the correct shape, the median and P95 on that conflicting view are both zero. Its connected 99-pixel failure still rejects the case. Fitting both maps also fails. Each cell reports agreeing pixels divided by valid pixels.'])
    def fmt(v):
        return f"{v['depth']['agreeing']:,} / {v['depth']['valid']:,}"
    rows = [[title,*[fmt(s[k][v]) if v in s[k] else '—' for v in (*MAIN,'conflict')]]
            for k,title in [('wrongPose','Wrong poses'),('resection','Recovered poses'),
                            ('wrongScale','Wrong range'),('restoredRange','Recovered range'),
                            ('singleBadView','One conflicting copy'),('conflict','Fit both versions')]]
    table(lines,['Test','Front','Left','Rear','Right','Copy'],rows)
    rows = []
    for k,d in s['calibration'].items():
        rows.append([k,num(d['heldPx'],10),num(d['range']['scale'],6),num(d['range']['bias'],6)])
    table(lines,['Camera','Worst held position error in px','Recovered scale','Recovered offset in mm'],rows)
    lines.extend(['[Control commands and output](checks/transfer.txt) · [Calibration parameters](control/transfer/head.json) · [Feasibility test and impossible constraints](control/gauge.json)',''])
def body(lines):
    s = read(DEST/'body-measured.json')
    assert s['controller']==sha(ROOT/'pipeline/depth/optimize.py')
    assert s['precision']==sha(DEST/'body-precision.json')
    assert s['units']=='m'
    refs = read(DEST/'body-precision.json')['limits']
    rows = []
    for k,data in s['fits'].items():
        assert data['unchanged']==0. and data['export']==sha(CACHE/('measured-body-'+k+'.glb'))
        assert data['export']==read(DEST/'transfer/body.json')['fits'][k]['export']
        assert all_pass(data['rays'],MAIN)
        rows.append([k,*[num(u*1000,6) for u in data['recovered']],
            *[data['rays'][key]['depth']['valid']-data['rays'][key]['depth']['agreeing']
              for key in ('extra','close')]])
    lines.extend(['## Full-length occlusion and sampling','',
        'The [body test](body.py) uses the same camera model, basis, visibility, fusion, GLB read-back and pixel test in metres. The dressed HM08 mesh has 12,909 vertices and 25,132 triangles. The model frame stays fixed. Four 350 px/m main cameras are followed by a 45° camera, then a 2,100 px/m head crop. At left, removing the foreground sleeve exposes 4,751 torso samples at least 1 cm behind it. The oblique sees about 491 cm² of surface missed by the ring of four.',
        '',
        'Select two control vertices by visibility on the unmodified model, before injecting geometry. The first is on the inside leg and touches 475 valid oblique samples. The other touches 61 samples in the close camera. The four main views see neither. The corrections share one 172-column system. Magnitudes below are in mm. The counts in the last columns include every out-of-tolerance ray.',
        '',
        '![Full-length depth, occlusion and the two hidden areas](control/body.jpg)'])
    table(lines,['Fitted inputs','Leg, target 2','Head, target 0.3','Oblique failures','Close failures'],rows)
    rows = []
    for k,item in s['fits']['mixed']['rays'].items():
        r = item['depth']
        assert r['passed'] and r['tolerance']==refs[k]['tolerance']
        rows.append([k,f"{r['agreeing']:,} / {r['valid']:,}",*[num(1000*r[v],7)
                       for v in ('median','p95','worstObserved','tolerance')]])
    table(lines,['Camera','Within / valid','Median mm','P95 mm','Worst mm','Limit mm'],rows)
    lines.extend(['The [first body check](control/body.json) used a 0.01 mm comparison. The [measured replay](body_recovery.py) wrote a [separate precision file](control/body-precision.json) before the bounded solve and reproduced all three bounded exports byte for byte. It started with different geometry, and the correct-start checks moved by zero. The [complete results](control/body-measured.json) include held cameras after every fit. This tests geometric observability and resolution mixing on a fixed basis. It does not fit a body from a photograph or test a production body rig.',''])

def motion(lines):
    lines.extend(['## What the real rigs passed','',
        'Each checked export keeps the skin topology, 52 joints and the original weight arrays. Each has one connected skin. The local rig check covers neutral plus half and full excursion of left, right, nod, up and tilt. The insert test measures both eyes against the outside of the socket and tests for detached visible areas. Intended contact with interior socket geometry is outside that test.',
        '',
        'The [continuous check](motion.py) reads the GLB and uses the actual head and neck motion in the private viewer. In head coordinates, rigid vertices do not move. Over each angular interval the vertex chord error is bounded by the maximum second derivative times the squared interval divided by eight. The swept test includes that amount in the contact margin and bounds the triangle area along the arc. It tests the head and neck patch above the fixed −148 mm cut, including moving against moving, and also the exterior against the eye inserts. Adjacent triangles sharing a vertex are exempt. Area ratios use the neutral pose.',
        '',
        'The table aggregates only the contact and rig checks. Each link gives the full ten-view result and all angle intervals.'])
    rows = []
    for name in SOURCES:
        results = []
        before = 0
        satellites = 0
        gaps = []
        for method in variants(name):
            m = method+CHECKED
            r = read(HERE/name/'sweeps'/(m+'.json'))
            fit = read(HERE/name/'fits'/(m+'.json'))['fit']
            assert r['passed'] and r['glb']==sha(check_export(name,m))==fit['sha256']
            before += int(not fit['before']['clear'])
            satellites += int(any(o['satellitePx'] for o in fit['before']['optical']))
            assert fit['after']['clear'] and not any(o['satellitePx'] for o in fit['after']['optical'])
            gaps += [o['lowerBoundMm'] for eyes in fit['after']['poses'].values() for o in eyes]
            results.extend(r['arcs'].values())
        rows.append([f'[{name.title()}]({name}/sweeps/ten-checked.json)',len(variants(name)),before,
          satellites,0,num(min(gaps),5),len(results),sum(r['chords'] for r in results),
          num(min(r['areaLower'] for r in results),3),num(max(r['areaUpper'] for r in results),3)])
    table(lines,['Subject','Rigs','Before, unsafe','Before, detached','After, unsafe','Gap mm','Arcs','Chords','Min area','Max area'],rows)
    lines.extend(['No unresolved contacts or collapsed triangles occurred on the tested paths. [Motion output](checks/sweeps.txt) · [Insertion output](checks/inserts.txt) · [GLB validation](checks/glb-inserts.txt) · [Browser tests](checks/browser.txt)',
        '',
        'These checks do not cover jaw opening, blinking, speech, the full body motion envelope, or arbitrary compound rotations. Every new GLB is private and experimental. The publication checks remain separate.',''])


if __name__=='__main__':
    lines = ['# Geometry controls and rig checks','',
             '[Study](README.md) · [Commands](reproduction.md) · [Orla](orla/README.md) · [Arun](arun/README.md)','']
    heads(lines)
    bias(lines)
    negative(lines)
    body(lines)
    motion(lines)
    (HERE/'controls.md').write_text(chr(10).join(lines))
    print('Verified all clean controls, falsification cases, body and motion tables.')

