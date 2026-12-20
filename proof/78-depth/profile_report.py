"""Paired profiles, independent closeups and native camera tests after storing the rig."""
from common import HERE,read,sha,save,np
from report import num,pct,table,csv_file,scores,order,title,view_rows
from band_views import records,MODELS
from compare import BANDS,check_export
from clay import score
from render import Source
from turnaround.fields import measurement


def evaluate_close(name,candidate,*,folder='balanced'):
    """The replacement fit has no access to the saved portrait's close fields."""
    s = Source(name,'saved')
    k = 'front'
    limits = read(HERE/'tolerances.json')['limits']
    view = measurement(s.native,k,s.raw,normals=True)
    mask = s.domain(k)[0]
    roi = score.windows(view,s.fixture,mask)
    result = {}
    for label,file in [('before',check_export(name,'direct-checked')),('after',candidate)]:
        row,_,_,_ = score.measure(view,s.fixture.geometry(file),mask,roi,limits,s.fixture.span)
        result[label] = dict(glb=sha(file),view=row)
    for field in BANDS:
        assert result['before']['view'][field]==scores(name,'saved','direct-checked')[k][field]
    save(HERE/name/folder/'withheld.json',dict(calibration=sha(s.cal/'cameras.json'),
             evidence=sha(s.native/'registration.json'),limits=limits,**result))
    return [r['view'] for r in result.values()]


def trial(person,key):
    method = MODELS[key]
    file,new,fit,sweep = records(person,method,'balanced')
    root = HERE/person
    ref = read(root/'scores'/key/(method+'-checked.json'))
    outlines = read(root/(key+'-outlines.json'))
    updated = read(root/'balanced'/(key+'-outlines.json'))
    report = read(root/'balanced'/(key+'.json'))
    for tag in ('calibration','evidence'):
        assert ref[tag]==new[tag]==outlines[tag]==updated[tag]
    assert ref['limits']==new['limits']
    assert updated['cameras']==outlines['cameras']
    assert updated['methods']['balanced']['glb']==new['glb']==report['glb']
    assert new['acceptance']==score.certify(new['views'])
    old = outlines['methods'][method+'-checked']
    assert old['glb']==ref['glb']==fit['parent']
    before = read(root/'fits'/(method+'-checked.json'))['sections']['GLB']
    def width(rows):
        section, = [r for r in rows if r['below']==19]
        return section['width']
    view_pairs = []
    for k in order(key):
        a,b = ref['views'][k],new['views'][k]
        cover = report['coverage'][k]
        assert cover['lost']==0 and cover['gained']==b['depth']['covered']-a['depth']['covered']
        for field in BANDS:
            assert a[field]['valid']==b[field]['valid']
            assert a[field]['tolerance']==b[field]['tolerance']
        for zone,region in a['regions'].items():
            assert region['interior']==b['regions'][zone]['interior']
            if region['interior']:
                assert region['mask']==b['regions'][zone]['mask']
        view_pairs.append((k,a,b,cover))
    return dict(name=person,key=key,method=method,ref=ref['views'],current=new['views'],pairs=view_pairs,
                arcs=len(sweep['arcs']),chords=sum(v['chords'] for v in sweep['arcs'].values()),
                widths=(width(before),width(report['section'])),old=old['views'],
                new=updated['methods']['balanced']['views'],gain=fit['trials'][-1]['gain'],
                held=evaluate_close(person,file) if key=='direct' else None)


def before_after(pair,digits=2):
    return ' → '.join(num(v,digits) for v in pair)


def summary(lines,runs):
    rows = []
    for r in runs:
        n,k = r['name'],r['key']
        def side(key,section):
            for m in ['old','new']:
                p = r[m][key]['profile']
                if section=='line':
                    yield p['line19']['forwardMm']
                else:
                    yield p['sections'][section]['covered']['signedMedian']
        rows.append([f'[{n.title()}]({n}/{k}-profiles.jpg)',k,before_after(r['widths'],1),
                     *[before_after(side(v,section)) for section in ('line','tip') for v in ('left','right')]])
    table(lines,['Person','Sheet','Width','Row L','Row R','Tip L','Tip R'],rows,2)
    rows = []
    for r in runs:
        n,k = r['name'],r['key']
        gain = sum(x['gained'] for _,_,_,x in r['pairs'])
        rows.append([n.title(),k,f"{r['gain']:.2f}",f"{gain:,}",
                     *[before_after([r[x][v]['spill']['outsideMm2'] for x in ('old','new')],0)
                       for v in ('left','right')],r['arcs'],r['chords']])
    table(lines,['Person','Sheet','Step','Hits gained','Excess L mm²','Excess R mm²','Arcs','Chords'],rows,2)
    lines += ['Every result preserves every previously covered valid source pixel on all its input views. '
              'The excess columns count projected area outside the fixed masks, including the neck. '
              'The GLBs retain the skinned mesh and joint weights. All 11 sampled poses and all five swept '
              'head motions per rig passed.']
    rows = []
    for r in runs:
        if r['held'] is None:
            continue
        a,b = r['held']
        person = r['name']
        rows.append([f'[{person.title()}]({person}/balanced/withheld.json)',
                     before_after(t['depth']['median'] for t in (a,b)),
                     *[before_after((100*t[k]['within'] for t in (a,b)),2) for k in BANDS],
                     before_after((100*t['depth']['coverage'] for t in (a,b)),2)])
    lines += ['','## Independent portrait depth','',
              'The replacement fit sees the identity landmarks and its ten-view sheet. Both candidates '
              'are tested in the same saved close camera. The close depth and normals are withheld from both fits.']
    table(lines,['Person','Median mm','Depth %','Local %','Fine %','Hit %'],rows)


def cases(lines,runs):
    csv = []
    for r in runs:
        n,k = r['name'],r['key']
        m = r['method']
        lines += [f"## {n.title()} · "+('Saved sheet and portrait' if k=='saved' else 'Replacement sheet'), '',
                  f"[Open in the private viewer](http://127.0.0.1:5202/?person={n}&target={k}&build={m}-balanced&view=left) · "
                  f"[GLB checks and sweeps]({n}/balanced/{k}.json) · [Native scores and patches]({n}/balanced/{k}-scores.json) · "
                  f"[Before]({n}/{k}-outlines.json) · [After]({n}/balanced/{k}-outlines.json)",'',
                  f"![{n.title()} paired side views]({n}/{k}-profiles.jpg)",'',
                  'Values below refer to the coupled candidate. A dash in P95 means misses reach the 95th percentile.']
        table(lines,['Camera','Valid px','Hit %','Median','P95','Hit P95','Depth %','Local %','Fine %','Normal °'],
              view_rows(r['current'],k))
        lines.append('Changes against the checked ten-view export in percentage points. Positive values mean more rays pass.')
        rows = []
        for v,a,b,counts in r['pairs']:
            changes = [100*(b[u]['within']-a[u]['within']) for u in BANDS]
            rows.append([title(k,v),*[f'{d:+.2f}' for d in changes],f"{counts['gained']:,}",counts['lost']])
            for u in BANDS:
                fields = ('within','coverage','median','p95','coveredP95','valid','agreeing','missing')
                csv.append([n,k,v,u,*[c[u][f] for c in (a,b) for f in fields],
                            counts['gained'],counts['lost'],*[b[u][f]['largest'] for f in ('near','far','holes')]])
        table(lines,['Camera','Δ depth','Δ local','Δ fine','Gained px','Lost px'],rows)
    csv_file(HERE/'coupled.csv',['person','sheet','view','field',
        *[when+'_'+f for when in ('before','after') for f in fields],
        'gained','lost','largestNearPx','largestFarPx','largestHolePx'],csv)
    print('Camera-bands',len(csv),'gained',sum(x['gained'] for r in runs for *_,x in r['pairs']))


def clean(lines):
    p = HERE/'control/relative'
    edge = read(p/'edge.json')
    lines += ['## A single switched ray on clean geometry','',
              'The same [2,756 independent controls](control/free-precision.json) start from the original mesh. '
              'This comparison adds the coupled relief operator and omits the photographic prior, outline loss '
              'and anatomical regularisation. The table counts **failures** after export. Tolerances, masks, cameras, '
              'initial geometry and withheld view stay fixed.']
    trials = [('free','Unbounded'),('unfiltered','Limited step'),('bounded','Limited step and robust cells')]
    rows = []
    for label,description in trials:
        report = read(p/(label+'.json'))
        assert report['unchanged']==0. and report['operator']==sha(HERE.parents[1]/'pipeline/depth/relative.py')
        rows.append([f'[{description}](control/relative/{label}.json)',
                     *[v['depth']['valid']-v['depth']['agreeing'] for v in report['exported'].values()],
                     num(report['maximumPositionErrorMm'],7)])
    table(lines,['Controller','Front','Left','Back','Right','Held','Peak point error mm'],rows)
    x,y = edge['pixelXY']
    goal,old,new = [e['rangeMm'][1][1] for e in edge['renders'].values()]
    lines += [f"In the left view at ({x}, {y}), one hit changes from {goal:.5f} to {old:.5f} mm. "
              f"Bounded averaging restores the original first triangle at {new:.5f} mm. See the [3 × 3 witness](control/relative/edge.json). "
              'The corrected controller leaves a correct input exactly unchanged. The [500-site control](control/relative/head.json) '
              'also separates wrong camera labels, wrong scales and conflicting maps. On the [body](control/relative/body.json), '
              'the oblique recovers the 2 mm hidden patch. The high-resolution head camera recovers the 0.3 mm patch. '
              'Each added view passes every valid interior ray only after its evidence becomes available.','',
              '[Stress test](checks/coupled-bounded.txt) · [Earlier controller](checks/coupled-unfiltered.txt) · '
              '[Independent controls](checks/relative-control.txt) · [Real fits](checks/balanced.txt) · [Regression tests](checks/balance-tests.txt)']


def main():
    runs = [trial(n,k) for n in ('orla','arun') for k in MODELS]
    lines = ['# 78 · Width and forward projection','',
        '[Study](README.md) · [Native results](coupled.csv) · [Run the comparison](reproduction.md)','',
        'The transverse ruler can improve while the profile still protrudes. On the saved Orla inputs, '
        'the checked width improves from 23.2 to 20.2 mm. Yet at the test row the left profile projects '
        '5.08 mm beyond the observed outline, up from 4.15 mm. The right profile projects 4.84 mm, up from 4.01. '
        'A ray outside the observed silhouette has no reference depth to pull it back.','',
        '## A second fit, compared on fixed rays','',
        'The [follow-up](balance-design.json) was developed on the saved Orla inputs. '
        'Both people had already been studied. These are exploratory comparisons. '
        'The initial study, evidence, reference cameras, calibration and tolerances stay fixed.','',
        'The [surface constraint](../../pipeline/depth/envelope.py) integrates the distance of exterior surface samples '
        'beyond the observed outline. A one-pixel diagonal allows for sampling. '
        'The [coupled fit](../../pipeline/depth/relative.py) differentiates absolute depth and two scales of local relief '
        'together. It weights samples by agreement before pooling errors and derivatives on the same rays. '
        'The [head adapter](../../pipeline/clay/balance.py) applies the update through the subdivision basis, '
        'rechecks contacts and restores the support of any lost ray with a smooth taper along the surface. '
        'Every restored shape is tested again at export precision.','',
        'In the [first trial](checks/balance-half-orla.txt) and [a revised taper](checks/balance-taper-orla.txt), '
        'the safety checks admitted only a half step. Both left 4.35 and 4.12 mm of excess projection. '
        'Restoring support until no more vertices needed protection allowed a full step. '
        'Giving the outline [more weight](checks/balance-pressure-orla.txt) reduced the offsets to 1.76 and '
        '1.65 mm, but widened the section to 20.8 mm and cost 0.63 percentage points on rear depth. '
        'These exploratory Orla runs are excluded from the paired results.','',
        'All distances below are model mm. Each arrow runs from the checked ten-view fit to the additional '
        'coupled fit. The transverse width uses the original ruler. Row L and R sample the foremost occupied '
        'column 19 mm below the origin of each recovered side camera. Tip is the median signed offset over '
        'a fixed range of rows between two registered landmarks. The reference and render each lose one rim pixel. '
        'Positive means too far forward. Tilt and roll mean the side rows need not cross the exact centre of the frontal ruler.']
    summary(lines,runs)
    cases(lines,runs)
    clean(lines)
    (HERE/'profiles.md').write_text('\n'.join(lines)+'\n')
    print('Sweeps',sum(r['arcs'] for r in runs),'chords',sum(r['chords'] for r in runs))


if __name__=='__main__':
    main()
