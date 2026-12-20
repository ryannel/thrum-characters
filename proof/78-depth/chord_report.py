"""Paired directional relief evidence. The checked parent supplies the coverage floor."""
from common import HERE,ROOT,read,sha,np
from report import num,pct,title,order,table,csv_file
from compare import score_file,BANDS
from additional import records
from chord_fit import verify,path,METHODS
from peer_report import METRICS,rates
from ridge import LABELS


def cases(trial='chords'):
    if trial=='chords':
        guard = verify()
        role = 'guarded'
    elif trial=='reserve':
        from reserve_fit import verify as coverage_design
        guard = coverage_design()
        role = 'reserve'
    elif trial=='hull':
        from hull_fit import verify as hull_design
        guard = hull_design()
        role = 'hull'
    elif trial=='mutual':
        from mutual_fit import design as mutual_design
        guard = mutual_design()
        role = 'mutual'
    else:
        raise ValueError('Unknown experiment')
    for name in ('orla','arun'):
        for kind,m in METHODS.items():
            root = HERE/name
            folder = root/trial
            label = m+'-checked'
            parent = read(score_file(name,kind,label))
            baseline = read(root/(kind+'-outlines.json'))
            old = read(root/(kind+'-peer-scores.json'))
            info = read(folder/(kind+'.json'))
            edge = read(folder/(kind+'-outlines.json'))
            score = read(folder/(kind+'-peer-scores.json'))
            file,new,fit,sweep = records(name,kind,trial)
            assert guard==info['design'] and edge['cameras']==baseline['cameras']
            assert old['peers']==score['peers']==sha(root/(kind+'-peers.json'))
            assert parent['glb']==old['candidates'][label]==info['parent']
            assert new['glb']==edge['methods'][role]['glb']==score['glb']==sha(file)
            assert all(new[k]==parent[k] for k in ('calibration','evidence','limits'))
            assert not new['acceptance']['depthAndRelief']
            width = read(root/'fits'/(label+'.json'))['sections']['GLB'][2]
            assert width['below']==info['section'][2]['below']==19
            outlines = [r['views'] for r in (baseline['methods'][label],edge['methods'][role])]
            frames = {}
            for key in order(kind):
                a,b = parent['views'][key],new['views'][key]
                oc = info['coverage'][key]
                assert oc['lost']==0 and oc['gained']==b['depth']['covered']-a['depth']['covered']
                groups = old['views'][key][label],score['views'][key]
                for band in BANDS:
                    assert all(a[band][k]==b[band][k] for k in ('valid','tolerance'))
                    assert rates(groups[1],band)['valid']==rates(groups[0],band)['valid']
                frames[key] = (a,b,oc,groups)
            yield dict(name=name,kind=kind,label=label,frames=frames,outlines=outlines,
                       width=(width['width'],info['section'][2]['width']),motion=sweep)


def change(a,b):
    return [100*(b[k]['within']-a[k]['within']) for k in BANDS]


def csvs(runs,stem='directional',role='guarded'):
    rows = []
    features = []
    for r in runs:
        n,k = r['name'],r['kind']
        for view,(a,b,coverage,groups) in r['frames'].items():
            for method,data,stats in zip(('checked',role),(a,b),groups,strict=True):
                for band in BANDS:
                    head = [n,k,view,method,band]
                    for label,row in [('all',data[band]),('supported',rates(stats,band))]:
                        rows.append([*head,label,*[row.get(f) for f in METRICS],
                            *[row.get(g,{}).get('largest') for g in ('near','far','holes')],
                            data['normalDegrees']['median'],data['normalDegrees']['p95']])
                    for label,region in data['regions'].items():
                        test = region.get(band,{})
                        features.append([*head,label,region['interior'],region.get('sourceMissing'),
                                      *[test.get(f) for f in METRICS]])
    prefix = ['person','target','camera','method','band']
    csv_file(HERE/(stem+'.csv'),prefix+['rays',*METRICS,'nearPx','farPx','largestHolePx',
             'allNormalMedian','allNormalP95'],rows)
    csv_file(HERE/(stem+'-regions.csv'),prefix+['area','interior','sourceMissing',*METRICS],features)
    print('View rows',len(rows),'regional rows',len(features))

def witness(lines):
    ref = read(HERE/'orla/ridge.json')
    lines += ['# 78 · When two smooth observations make a crease','',
        '[Study](README.md) · [Per-view measurements](directional.csv) · [Regions](directional-regions.csv) · '
        '[Procedure](reproduction.md)','',
        'The right side of Orla’s checked clay has a pronounced ridge above the ear. '
        'At native row 906 the measured depths at columns 1052, 1110 and 1168 put the middle pixel '
        f"{ref['byDepth']:.2f} mm behind a line between the ends. Integrating the measured normals "
        f"through those pixels and the two midpoints puts it {-ref['bySlopes']:.2f} mm in front. "
        'The checked mesh projects 2.39 mm in front. This [specific row](orla/ridge.json) was chosen '
        'after inspection to explain the failure. No coordinates or feature labels enter the fit.','',
        '![Orla, native ridge samples and angular changes](orla/ridge.jpg)','',
        'At that exported centre point the right depth asks for 6.55 mm less projection. '
        'The two right obliques ask for 2.69 and 3.63 mm more along their own axes. '
        'The point projects only 0.38 mm inside the close frontal outline along the row. '
        'These demands use different directions. Their values cannot be added as displacements. '
        'The original fit pulls the sides inward while trying to preserve a narrow extremum for other cameras. '
        'Across the plotted strip this reduces median range error and increases maximum normal error.','',
        '## Three trials on the same Orla pixels','',
        'The [new term](../../pipeline/depth/chords.py) compares a rendered chord height to the interval between '
        'two measured estimates. It leaves values inside the interval unchanged. The first estimate comes from '
        'three depths, the second from Simpson integration of the tangent slopes at five pixels. '
        'It tests horizontal, vertical and both diagonal directions near radii of 6 and 1.5 mm. '
        'Gaps and visible inserts interrupt the sample. Grazing angles, sudden first-hit changes and disagreement '
        'between the two fields reduce the weight. A second term in the guarded trial gives existing inliers '
        'less freedom to move near the edge of their depth tolerance. That restraint is soft. '
        'A separate re-render enforces zero lost coverage on the later trials.','',
        'These are [additional experiments](chords-design.json) after the original evaluation. '
        'Both identities were already familiar. Only Orla’s saved sheet was used for development. '
        'The early trial alters the cage and detail stages. The late trial adds the term to the '
        '[coupled fit](profiles.md). The guarded trial also restrains prior inliers. '
        'Only the last variant was transferred. All use the original fixed rays and precision.']
    rows = []
    for label in LABELS:
        item = ref['models'][label]
        rows.append([LABELS[label],num(-item['heightMm']),num(item['angularPeak']),num(item['rangeMedian'])])
    table(lines,['Version','Centre projection mm','Peak normal error °','Strip median depth error mm'],rows)
    rows = []
    parent = read(score_file('orla','saved','ten-checked'))['views']
    for role,slug in [('cage','cage'),('coupled','coupled'),('guarded','saved')]:
        details = read(HERE/'orla/chords'/(slug+'.json'))
        test = read(HERE/'orla/chords'/(slug+'-scores.json'))
        assert ref['models'][role]['glb']==test['glb']==details['glb']==sha(path('orla','saved',role))
        rows.append([f'[{LABELS[role]}](orla/chords/{slug}-scores.json)',num(details['section'][2]['width'],1),
            *[f"{sum(v[tag] for v in details['coverage'].values()):,}" for tag in ('lost','gained')],
            *[num(change(parent[k],test['views'][k])[0],3) for k in order('saved')[:4]]])
    lines += ['The next table compares each trial with the checked ten-view model. Losses and gains cover '
              'all eleven cameras. Deltas are percentage points within the fixed absolute limit.']
    table(lines,['Trial','Width mm','Lost','Gained','Front Δ','Left Δ','Rear Δ','Right Δ'],rows)
    lines += ['The early fit comes closest to the measured bend here. It loses previously covered rays and '
              'profile depth agreement. The guarded version retains every prior ray, but the ridge remains distinct. '
              'A whole-view improvement therefore cannot establish local accuracy.','',
              '[Pilot replays](checks/chords-pilots.txt) · [Guarded replay](checks/chords-orla.txt) · '
              '[Five-pixel check](checks/ridge.txt) · [Transfer](checks/chords-transfer.txt)','']

def transfer(lines,runs,trial='chords'):
    version = {'chords':'Guarded','reserve':'Corrected','hull':'Opposing outlines','mutual':'Joint descent'}[trial]
    rows = []
    summary = []
    net = 0
    for r in runs:
        n,k = r['name'],r['kind']
        for view in order(k)[:4]:
            a,b,c,(src,test) = r['frames'][view]
            delta = change(a,b)
            supported = [100*(rates(test,f)['within']-rates(src,f)['within']) for f in BANDS]
            rows.append([n.title(),k,title(k,view),f"{c['gained']:,}",
                  *[f'{v:+.3f}' for v in delta+supported]])
            summary.append(delta+supported)
        net += sum(v[2]['gained'] for v in r['frames'].values())
    wins = (np.array(summary)>0).sum(0)
    lines += ['## Transfer to the other inputs','',
        f"The {version.lower()} pass improves depth on {wins[0]} of 16 main cameras, local relief on {wins[1]} and "
        f"fine relief on {wins[2]}. Across all 42 input cameras it gains {net:,} previously missing hits "
        'and loses none. Supported columns count only [uncontradicted pixels with independent support](peers.md). '
        'They never substitute for the results over all valid rays. Changes are in percentage points.']
    table(lines,['Person','Sheet','View','Gained','Depth Δ','Local Δ','Fine Δ',
                 'Supported depth Δ','Local Δ','Fine Δ'],rows,3)
    print('Main improvements',wins,'gained',net)
    rows = []
    for r in runs:
        name,kind = r['name'],r['kind']
        def pair(a):
            return ' → '.join(num(x) for x in a)
        details = ' · '.join(f'[{text}]({name}/{trial}/{kind}{suffix}.json)' for text,suffix in
            [('Score','-scores'),('Rig',''),('Profiles','-outlines'),('Support','-peer-scores')])
        def line(key):
            return pair([o[key]['profile']['line19']['forwardMm'] for o in r['outlines']])
        rows.append([name.title(),kind,details,pair(r['width']),line('left'),line('right')])
    lines += ['The profile test uses the same fixed row definitions as the [coupled fit](profiles.md). '
              'Positive offsets mean the silhouette projects too far forward. All figures below are model mm.']
    table(lines,['Person','Sheet','Evidence','Frontal width','Left offset','Right offset'],rows,3)
    lines += ['### Close portrait held out from each replacement fit','',
              'Both fits use only the replacement sheet for ranges. These rows compare them with the same '
              'separately registered portrait depth, without adding it to the solve.']
    rows = []
    for name in ('orla','arun'):
        hold = read(HERE/name/trial/'withheld.json')
        for tag,k in [('Checked','before'),(version,'after')]:
            view = hold[k]['view']
            rows.append([f'[{name.title()}]({name}/{trial}/withheld.json)',tag,num(view['depth']['median']),
                       num(view['depth']['p95']),*[num(100*view[f]['within']) for f in BANDS],
                       num(100*view['depth']['coverage'])])
    table(lines,['Person','Version','Median mm','P95 mm','Depth %','Local %','Fine %','Coverage %'],rows,2)
    lines += ['The local and fine scores can improve together while particular regions regress. '
              'A missing P95 means at least the tail of the fixed reference is uncovered.','',
              '### Frontal features and opposing evidence','',
              'These fixed windows count every available source sample. The parent and new absolute fractions '
              'are percentages. Local and fine changes are in percentage points. A zero is a measured failure.']
    for r in runs:
        n,k = r['name'],r['kind']
        rows = []
        for view in (('atlasFront','front') if k=='saved' else ('front',)):
            a,b,_,_ = r['frames'][view]
            for f in ('bridge','tip','wings','nostrils','lidA','lidB','lips','earA','earB'):
                x,y = (datum['regions'][f] for datum in (a,b))
                if not x.get('depth',{}).get('valid'):
                    continue
                rows.append([title(k,view),f,f"{x['depth']['valid']:,}",pct(x['depth']['within']),
                     pct(y['depth']['within']),*[f'{d:+.2f}' for d in change(x,y)[1:]]])
        key = 'atlasFront' if k=='saved' else 'front'
        lines += [f"#### [{n.title()} · {k}](http://127.0.0.1:5202/?person={n}&target={k}&build={METHODS[k]}-{trial}&view={key})"]
        table(lines,['Camera','Region','Valid','Checked %',version+' %','Local Δ','Fine Δ'],rows,2)

def clean(lines):
    goal = read(HERE/'control/chords.json')
    assert goal['precision']==sha(HERE/'control/free-precision.json')
    assert goal['policy']==sha(HERE/'chords-design.json')
    assert goal['unchanged']==0.
    lines += ['## Known geometry','',
        'The [clean test](chord_control.py) renders matching range and facet normals on the original '
        '2,756-site MakeHuman problem. Only the four main cameras enter the solve. '
        'It adds the directional inequalities to the bounded coupled controller. '
        'There is no earlier photographic fit to retain. The correct shape generates no corrective rows '
        'and moves by zero. A different starting shape gives the following results after GLB export. '
        'The previous numerical tolerances are unchanged.']
    rows = []
    for key,v in goal['exported'].items():
        result = v['depth']
        assert result['passed'] and result['agreeing']==result['valid']
        rows.append([key,f"{result['valid']:,}",f"{result['agreeing']:,}",num(result['worstObserved'],8),num(result['tolerance'],8)])
    table(lines,['Camera','Valid','Agreeing','Worst mm','Limit mm'],rows)
    lines += ['[Run log](checks/chords-control.txt) · [Full data](control/chords.json) · [Regression tests](checks/chord-tests.txt)','',
        'The unit tests also cover both sides of the interval, an incorrect normal on correct depth, '
        'missing measurements, occluders, changes of units and tangent integration. At a shared triangle edge, '
        'float rounding can select either normal. The synthetic incident weights changed by 0.05% between metres '
        'and millimetres with rays on edges. Each selected derivative still recovers the predicted displacement. '
        'A separate test with the rays off shared edges checks that the normalised energy is scale invariant.','']


def main():
    runs = list(cases())
    csvs(runs)
    lines = []
    witness(lines)
    transfer(lines,runs)
    clean(lines)
    (HERE/'directional.md').write_text('\n'.join(lines)+'\n')
    print('Main observations',len(runs)*4,'input cameras',sum(len(r['frames']) for r in runs))


if __name__=='__main__':
    main()
