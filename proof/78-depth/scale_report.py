"""Audit epipolar range predictions against the unused native outlines."""
from common import HERE, ROOT, sha, read, np
from report import table, num, csv_file
from render import page, label, export, ImageDraw, MINT, GOLD, TEXT, DIM, FIRE, BG
from scale_check import MAIN, LABELS, witnesses, describe, FREEZE
from collections import defaultdict
import csv

PEOPLE = ('orla','arun')
SETS = ('saved','direct')
TRIALS = [('diagonal','perpendicular'),('perpendicular','diagonal')]
TITLE = dict(saved='Saved',direct='Replacement',front='Front',left='Left',rear='Back',right='Right')


def readback(n,s):
    p = HERE/n/(s+'-scale.json')
    d = read(p)
    assert d['program']==sha(HERE/'scale_check.py') and d['protocol']==sha(HERE/'scale-protocol.md')
    assert d['calculator']==sha(ROOT/'pipeline/depth/epipolar.py') and d['design']==sha(FREEZE)
    assert d['rows']==sha(p.with_suffix('.csv'))
    series = defaultdict(list)
    with p.with_suffix('.csv').open() as f:
        for r in csv.DictReader(f):
            series[r['source'],r['witness']].append(r)
    result = {}
    for pair,rows in series.items():
        k,j = pair
        q = d['views'][k]['witnesses'][j]
        assert q['rows']==len(rows)
        crop = np.array([int(r['cropped']) for r in rows],bool)
        assert q['cropped']==crop.sum()
        residuals = {label:np.array([float(r[label+'ResidualMm'] or 'nan') for r in rows]) for label in LABELS}
        for key,a in residuals.items():
            for subset,include in [('complete',crop|~crop),('uncropped',~crop)]:
                stats = describe(a,include,d['limitMm'],residuals['scaffold'])
                for field,value in q[subset][key].items():
                    if isinstance(value,float):
                        assert abs(stats[field]-value)<.000001
                    else:
                        assert stats[field]==value
        result[pair] = residuals,crop
    assert len(result)==24
    return d,result


def compile_rows():
    breakdown,totals = [],[]
    cases = {}
    for n in PEOPLE:
        for kind in SETS:
            d,rows = readback(n,kind)
            for k in MAIN:
                case = d['views'][k]
                for peer,r in case['witnesses'].items():
                    for group in ('complete','uncropped'):
                        for method,item in r[group].items():
                            breakdown.append(dict(person=n,capture=kind,source=k,witness=peer,
                                rows=group,method=method,fit=peer in case['training'].get(method,[]),
                                cropped=r['cropped'],sourceOnly=r['sourceOnly'],witnessOnly=r['witnessOnly'],
                                missingDepth=r['missingDepth'],pitch=r['pitch'],sine=r['sine'],**item))
                for method,group in TRIALS:
                    panels = witnesses(k)[group]
                    assert panels==tuple(case['training'][group])
                    assert not set(panels).intersection(case['training'][method])
                    def joint(label):
                        return np.concatenate([rows[k,p][0][label] for p in panels])
                    old = joint('scaffold')
                    for label in ('scaffold',method):
                        values = joint(label)
                        r = describe(values,np.ones_like(values,bool),d['limitMm'],old)
                        assert r['within']==sum(case['witnesses'][p]['complete'][label]['within'] for p in panels)
                        spec = case['fit'][label]
                        angles = case['normals'][label]
                        row = dict(person=n,capture=kind,source=k,unused=group,method=label,
                              scale=spec['scale'],bias=spec['bias'],factor=spec['scale']/case['fit']['scaffold']['scale'],
                              endpoint=spec.get('endpoint',False),medianSmall=angles[0]['degrees']['median'],
                              medianLarge=angles[1]['degrees']['median'],fraction=r['within']/r['total'],
                              coverage=r['paired']/r['total'],**r)
                        cases.setdefault((n,kind,k,method),{})[label] = row
                        totals.append(row)
    for name,data in [('scale-witnesses',breakdown),('scale-summary',totals)]:
        keys = list(data[0])
        assert all(list(a)==keys for a in data)
        csv_file(HERE/(name+'.csv'),keys,[list(a.values()) for a in data])
    print(len(breakdown),'witness checks and',len(totals),'paired rows')
    return cases


def figure(cases):
    im = page(1660,1052,'Range scale',
         'Can one set of outlines predict another?',
         'Fraction of native strips within 2.896 mm of the unused outlines. All cameras, pixels and support masks stay fixed.')
    draw=ImageDraw.Draw(im)
    for x,ink,name in ((36,TEXT,'Original scaffold'),(305,GOLD,'Silhouette estimate'),(648,FIRE,'Zero slope')):
        draw.ellipse((x,167,x+13,180),ink)
        label(im,(x+25,174),name,19,ink,'bold','lm')
    for col,(method,group) in enumerate(TRIALS):
        x0=340+col*673
        def x(v):
            return x0+v*6.92
        label(im,(x0,216),method.title()+' fit',24,MINT,'bold')
        label(im,(x0,252),'Test on '+group+' outlines',18,DIM)
        for f in (0,20,40,60,80):
            u=x(f)
            draw.line((u,305,u,943),(61,75,82),1)
            label(im,(u,296),str(f)+'%',16,DIM,'mono','ms')
        for s,(n,kind) in enumerate((a,b) for a in PEOPLE for b in SETS):
            y=322+160*s
            if not col:
                label(im,(36,y),n.title(),22,TEXT,'bold')
                label(im,(36,y+37),TITLE[kind],18,DIM)
                if s:
                    draw.line((36,y-15,1620,y-15),(54,72,78),1)
            for i,k in enumerate(MAIN):
                a=cases[n,kind,k,method]
                row=y+8+34*i
                if not col:
                    label(im,(299,row),TITLE[k],18,DIM,'normal','rm')
                old,new=[100*a[name]['fraction'] for name in ('scaffold',method)]
                assert max(old,new)<=80
                p,q=x(old),x(new)
                draw.line((p,row,q,row),(138,153,155),3)
                for u,ink,r in ((p,TEXT,7),(q,FIRE if not a[method]['scale'] else GOLD,5)):
                    draw.ellipse((u-r,row-r,u+r,row+r),ink)
                label(im,(x(80)+16,row),f'{new-old:+.1f}',17,MINT if new>old else DIM,'mono','lm')
    label(im,(36,984),'Each number at right is a change in percentage points. Missing strips count as errors. A zero slope discards depth variation.',19,DIM)
    export(im,HERE/'scale.jpg')

def document(cases):
    control = read(HERE/'control/scale.json')
    assert control['solver']==sha(ROOT/'pipeline/depth/epipolar.py')
    assert control['design']==sha(HERE/'scale-protocol.md')
    assert control['program']==sha(HERE/'scale_control.py')
    lines = ['# Could the starting shape be setting the wrong depth scale?','',
      '[Study](README.md) · [Test design](scale-protocol.md) · [Every camera](scale-summary.csv) · '
      '[Every prediction](scale-witnesses.csv) · [Scale estimator](../../pipeline/depth/epipolar.py)','',
      'The original range conversion is tied to a depth-independent starting shape. The alternative '
      'uses only the source depth codes, fixed cameras and other silhouettes. It works on the known '
      'solids. On the captured sheets it usually makes the prediction of an unused outline worse. '
      'Neither alternative qualified for a new shape experiment. The original measurements stand.','',
      '![Held outline agreement before and after each calibration](scale.jpg)','',
      '## One quantity two cameras should agree on','',
      'Take two orthographic cameras A and B. In the front and exact profile case, the closest '
      'part of each frontal row should coincide with the outer edge of that profile at the same '
      'height. In general take strips perpendicular to the two viewing directions. Within each '
      'strip, find the furthest point along the projection of A’s direction towards its observer '
      'in B’s image. A closer object hiding that point in A would have to project even further. '
      'This test therefore works through limb overlap as well as on a convex shape.','',
      'The measured quantity is an extreme. A stray foreground pixel can matter. The test assumes '
      'a common, completely framed exterior. Use the original pixel centres. Fit on the packed '
      'grid, measure on the native grids, and include missing strips as failures. A strip is two '
      'coarser-pixel pitches wide. The extra CSV columns mark cropping at either frame. The '
      'supplement also reports results after omitting these strips.','',
      'For each proposed slope, take the maximum projected coordinate in each strip and solve '
      'the intercept by weighted median. Give each witness image equal total weight. Sample the '
      'profile in 128 intervals and refine sampled local minima. There is no guarantee of finding '
      'every minimum. Projection depends only on the two cameras, the source range and the '
      'witness mask. A single affine conversion applies across the source.','',
      '## Calibrated controls','',
      'The known conversion is 1.31 times the code plus a fixed offset. The initial comparison '
      'uses the codes directly. The second and third estimates use two perpendicular witnesses '
      'or four tilted cameras. In the last column each perpendicular camera label is rotated '
      'by 17° while the mask stays put. Errors are median absolute depth in source pixel pitches.']
    rows = []
    for case,data in control['cases'].items():
        r = data['results']
        rows.append([case.title(),num(data['rate']),num(r['wrong']['horizontalPx']['median']),
                     *[value for key in ('perpendicular','tilted','mislabelled') for value in (
                        num(r[key]['parameters']['scale'],5),num(r[key]['horizontalPx']['median']))]])
    table(lines,['Case','Px per unit','Start','Perp. slope','Error','Tilted slope','Error','Wrong pose slope','Error'],rows)
    lines += ['The solid and head use mm. The full body uses metres. Foreground centres can '
      'fall half a pixel inside a true boundary. Even the exact distances have nonzero '
      'strip errors on another grid. The [control records](control/scale.json) include this floor, '
      'P95 and an unused tilted camera for every case. This is a calibration check, separate from '
      'the [clean reconstruction test](controls.md) with known metric depth.','',
      '## Cameras left out of the scale estimate','',
      'Each row tests one of the four main source images. The first estimate uses four diagonal '
      'outlines and tests the two perpendicular outlines. The other estimate reverses their roles. '
      'The source images exclude the supplementary close portrait. These cameras were held out of '
      'the additional scale estimate only. They are part of the original registration.','',
      'Factor divides the estimated slope by the original one. Old and new give the percentage '
      'within 2.896 mm of the measured outline. Coverage is the share of all strips where both '
      'measurements exist. Median and P95 include missing strips at infinity, shown as a dash. '
      'The last two columns give changes in median normal disagreement in degrees at 0.4 and '
      '1.6 mm. Positive means worse.']
    for method,group in TRIALS:
        rows,delta = [],[]
        for (person,kind,k,trial),d in cases.items():
            if method!=trial:
                continue
            a,b=d['scaffold'],d[method]
            diffs = [b[key]-a[key] for key in ('fraction','medianSmall','medianLarge')]
            delta.append(diffs)
            rows.append([person.title(),TITLE[kind],TITLE[k],num(b['factor'],3),
              num(a['fraction']*100,1),num(b['fraction']*100,1),num(b['coverage']*100,1),
              num(b['median']),num(b['p95']),*[f'{x:+.2f}' for x in diffs[1:]]])
        diff = np.array(delta)
        med = np.median(diff,axis=0)
        lines += ['',f'### Estimate from {method} outlines and test on {group} outlines','',
           f'Agreement improves in {sum(diff[:,0]>0)} of {len(rows)} comparisons. '
           f'The median change is {med[0]*100:+.2f} percentage points. Typical normal '
           f'disagreement changes by {med[1]:+.2f}° and {med[2]:+.2f}°.']
        table(lines,['Person','Sheet','Source','Factor','Old %','New %','Cover %','Median','P95','Δ 0.4','Δ 1.6'],rows,3)
    lines += ['The zero factor for Arun’s saved left view is the minimum found at the search '
      'boundary. A constant-depth sheet discards all relief. This failed estimate is kept in '
      'the table. The original calibration also predicts fewer than one in four unused '
      'perpendicular strips on this view.','',
      '## A failure of the first search','',
      'The [first version](revisions/scale/epipolar.py) stopped at twice a slope bound for '
      'exactly projecting every source pixel inside the overall extents. A single far code '
      'can make that interval tiny even when it never contributes to a maximum. Four '
      'estimates on Arun’s replacement front and right reached that upper limit. The '
      '[earlier outputs](checks/scale-limits.txt) and [input-specific fits](revisions/scale/arun-direct.json) '
      'preserve this result. The revised method reran all cases and all three controls on unchanged inputs.','',
      'The [revised bound](../../pipeline/depth/epipolar.py) uses the largest code d in each '
      'strip. At slope k the ideal intercept plus k × d lies between two constants. Obtain the '
      'lower limit from the best projection at zero slope and the upper from the best projection '
      'among pixels at code d. The triangle inequality then bounds the possible absolute loss '
      'from below by k times the weighted absolute deviation of d from its median minus a '
      'constant derived from those endpoints. Stop when that lower bound reaches the loss '
      'already achieved at zero slope. If the codes at the maxima all agree, check through '
      'the final change of active line. The one-far-code [regression](../../tests/test_depth_epipolar.py) '
      'recovers the exact slope.','',
      '## Source records','']
    for n in PEOPLE:
        for s in SETS:
            p = n+'/'+s+'-scale'
            lines.append(f'* {n.title()} {TITLE[s].lower()} · [Fits and profiles]({p}.json) · [Native strips]({p}.csv)')
    lines += ['','[Focused tests](checks/epipolar-tests.txt) · [Known shapes](checks/scale-control.txt) · '
             '[Portrait checks](checks/scale.txt) · [Reproduction](reproduction.md)','']
    (HERE/'scale.md').write_text('\n'.join(lines))


if __name__=='__main__':
    cases = compile_rows()
    figure(cases)
    document(cases)

