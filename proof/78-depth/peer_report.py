"""Readable reports for the native evidence partitions and occlusion experiment."""
from common import HERE,read,sha,np
from compare import score_file,BANDS
from report import num,pct,title,order,table,csv_file
from native_peers import policy,CATEGORIES
from paired_balance import METHODS
from additional import records

METRICS = ['valid','covered','coverage','agreeing','within','median','p95',
           'coveredP95','signedMedianObserved','worstObserved']


def rates(row,field='depth'):
    return row[field]['groups']['supported']


def load(name,kind):
    root = HERE/name
    peers = root/(kind+'-peers.json')
    ref = read(peers)
    assert ref['settings']==policy(name,kind)
    data = read(root/(kind+'-peer-scores.json'))
    assert data['peers']==sha(peers)
    cases = data['views']
    candidates = data['candidates']
    group = ['visibility']
    if (name,kind)==('orla','saved'):
        group.insert(0,'boundary')
    allviews = {}
    for method in candidates:
        file = (root/'balanced'/(kind+'-scores.json') if method=='coupled'
                else score_file(name,kind,method))
        item = read(file)
        assert candidates[method]==item['glb']
        allviews[method] = item['views']
    for label in group:
        path,stats,_,_ = records(name,kind,label)
        values = read(root/label/(kind+'-peer-scores.json'))
        assert values['glb']==sha(path) and values['peers']==sha(peers)
        candidates[label] = sha(path)
        allviews[label] = stats['views']
        for k,r in values['views'].items():
            cases[k][label] = r
    for k,item in cases.items():
        assert list(item)==list(candidates)
        for label,bands in item.items():
            for field in BANDS:
                totals = allviews[label][k][field]
                groups = bands[field]['groups']
                assert totals['valid']==ref['views'][k]['valid']
                for entry in CATEGORIES:
                    assert groups[entry]['valid']==ref['views'][k]['groups'][entry]
                for col in ('valid','covered','agreeing'):
                    assert totals[col]==sum(value.get(col,0) for value in groups.values())
    return dict(name=name,kind=kind,cases=cases,raw=ref['views'],scores=allviews,
                checked=METHODS[kind]+'-checked',four='four' if kind=='saved' else 'directFour')


def tables(runs):
    groups,regions = [],[]
    for run in runs:
        n,k = run['name'],run['kind']
        for key,candidates in run['cases'].items():
            for label,bands in candidates.items():
                for field in BANDS:
                    head = [n,k,key,label,field]
                    row = bands[field]
                    for group,r in row['groups'].items():
                        groups.append([*head,group,*[r.get(f) for f in METRICS],
                                       *[r.get(g,{}).get('largest') for g in ('near','far','holes')]])
                    for area,r in row['supportedRegions'].items():
                        summary = run['scores'][label][key]['regions'][area]
                        regions.append([*head,area,summary['interior'],summary['sourceMissing'],
                                        *[r.get(f) for f in METRICS]])
    prefix = ['person','target','camera','fit','band']
    csv_file(HERE/'peer-groups.csv',prefix+['status']+METRICS+['nearPx','farPx','largestHolePx'],groups)
    csv_file(HERE/'peer-regions.csv',prefix+['region','interior','sourceMissing']+METRICS,regions)
    print('Native groups',len(groups),'non-empty supported regions',len(regions))


def start(lines,runs):
    lines += ['# 78 · Which depth samples agree across cameras?','',
      '[Study](README.md) · [Groups](peer-groups.csv) · [Supported regions](peer-regions.csv) · '
      '[Commands](reproduction.md)','',
      'The original evidence groups are computed on the solver grid. This follow-up compares each native '
      'source pixel with the other native images before using any candidate. The same tests and fixed cameras '
      'still score **every valid ray**. The colours diagnose source support. They do not determine acceptance.','',
      '## Reading the maps','',
      'Project each measured point into the other cameras with at least 22.5° of parallax away from both '
      'parallel and opposed directions. Use just the ten sheet cameras as witnesses. The optional portrait '
      'receives an independent check and has no vote.','',
      '* **Teal** marks at least one match and no contradiction. All four pixel centres surrounding '
      'the projected point have to be valid and within the frozen absolute tolerance of its depth.',
      '* **Coral** marks a contradiction with no match. The projected point is nearer than all four valid '
      'measurements by more than tolerance, or falls beyond the observed outline by more than tolerance plus '
      'the margin for one eroded pixel diagonal and half a pixel diagonal of rounding.',
      '* **Gold** indicates a match in one direction and a contradiction in another.',
      '* **Slate** indicates no decision. This includes points behind a nearer surface, missing depth, '
      'projections outside the frame and footprints that straddle a jump.','',
      'These tests check consistency under a shared scaffold, camera poses and depth gauges. Other views can '
      'repeat a common error. A lone disagreement can be caused by pose or affine conversion. '
      'Neither outcome establishes real geometry. The [code](../../pipeline/depth/peers.py) keeps the counts '
      'of supporting and opposing views separate. [Tests](checks/peer-tests.txt) cover scale, a foreground '
      'occluder, crops, a depth hole, contradictory observations and a false match from interpolation.','',
      'The six camera columns give the supported share of valid depth pixels on each sheet. '
      'The same camera can have a large region of single-view evidence with no independent measurement.']
    rows = []
    for r in runs:
        n,k = r['name'],r['kind']
        raw = r['raw']
        rows.append([n.title(),f'[{k}]({n}/{k}-peers.json)',
                     *[pct(raw[j]['groups']['supported']/raw[j]['valid']) for j in (*order(k)[:4],'above','below')]])
    table(lines,['Person','Sheet','Front %','Left %','Back %','Right %','High %','Low %'],rows,2)
    lines += ['The new sheet gives less uncontradicted support in the front and both poles for each person. '
              'The larger view of the crown and underside does not guarantee reliable new ranges.','',
              '## From a misplaced edge to an error of 58 mm','',
              'The [Orla trace](orla/saved-edges.json) selects the largest absolute miss in each fixed ear window '
              'among supported rays with a visible exported point within the tolerance radius in 3D. A neighbour '
              'explains the problem but earns no credit. At (595, 1305) the reference measures +40.12 mm. '
              'The checked GLB returns −17.99 mm. A visible sample 14 pixels right and 19 up lies 2.51 mm from '
              'the measured 3D point. The exact ray still sees the wrong sheet. Across this window 1,533 of '
              '2,706 wrong hits have such a neighbour. On the other side the number is 2,966 of 6,479.','',
              '![Fixed pixels and original range profiles](orla/edge-rows.jpg)','',
              'The [two frontal fields](orla/front-edges.json) have parallel axes at different sampling rates. '
              'Measure the strongest inward step exceeding twice the limit in each fixed ear window on each '
              'sheet row. Compare only when the closest portrait row also has a measured step. The median '
              'horizontal separations are 0.61 and 0.91 mm over 321 and 273 sheet rows, against 0.11 mm from '
              'half a horizontal pixel in each image. A portrait row may correspond to multiple sheet rows. '
              'The two largest jumps can represent different folds. [Arun](arun/front-edges.json) has only 11 and 46 '
              'paired rows. Missing or beard-covered observations cannot establish the skin location.','',
              '## The visibility experiment','',
              'A first-hit range derivative assumes a fixed triangle. The [additional rows](../../pipeline/depth/steps.py) '
              'account for the area transferred between a near and a far sheet when the foreground edge moves. '
              'Horizontal and vertical scans compare robust depth costs on the exact switching strip. '
              'The two directions split the cost by the squared components of the projected normal. '
              'A hole interrupts the strip. The derivative acts only on the model.','',
              'The boundary-only pilot adds these rows to the [coupled fit](profiles.md) on the saved Orla inputs. '
              'The next test multiplies the range terms, including local relief and switching costs, by '
              '(1 + matches) / (1 + conflicts) averaged on the fitting cells. Tied observations keep unit weight. '
              'Normal and exterior silhouette weights stay fixed. These regularised odds are a heuristic. '
              'The observations are correlated. Every candidate starts independently from its checked ten-view '
              'export. All follow the [same pre-transfer settings](visibility-design.json). The original split '
              'is exhausted at this stage. These comparisons are exploratory.','',
              'On the original two marked rays, the absolute errors change from 58.11 to 59.74 mm and '
              '57.86 to 55.15 mm. The first switch moves towards the measured edge but falls just short. '
              'See the [raw plotted samples](orla/edge-rows.json).']

def visibility(lines,runs):
    lines += ['','## Does the additional fit help?', '',
              'Each entry is the change in percentage points within the frozen tolerance relative to the '
              'checked ten-view model. The first three changes cover the whole camera. The last three cover '
              'the same tests on native pixels with uncontradicted peer support only. No weights enter the score.']
    rows = []
    stable = np.zeros(6,int)
    for r in runs:
        n,k = r['name'],r['kind']
        for view in order(k)[:4]:
            old,new = [r['scores'][tag][view] for tag in [r['checked'],'visibility']]
            a,b = [r['cases'][view][tag] for tag in [r['checked'],'visibility']]
            gains = np.array([new[t]['within']-old[t]['within'] for t in BANDS]+
                             [rates(b,t)['within']-rates(a,t)['within'] for t in BANDS])
            stable += gains>0
            rows.append([n.title(),k,title(k,view),*[f"{100*j:+.2f}" for j in gains]])
    table(lines,['Person','Sheet','View','All depth','All local','All fine','Supported depth',
                 'Supported local','Supported fine'],rows,3)
    print('Main cameras improved of 16',stable)
    lines += [f"The visibility test improves absolute depth on {stable[0]} of 16 main cameras and on "
              f"the supported subset of {stable[3]}. Fine relief improves on {stable[2]} whole cameras and "
              f"on {stable[5]} supported subsets. Each loss remains a regression on that camera. "
              'The additional fit is a study variant. Neither person clears the required tests.','',
              'The held-out close depth gives an external check on the replacement captures. The saved ten-view '
              'fits include this depth, so those results are training observations.']
    rows = []
    for r in runs:
        n,k = r['name'],r['kind']
        if k!='direct':
            continue
        def row(label):
            data = read(HERE/n/label/'withheld.json')
            if label=='visibility':
                assert data['after']['glb']==sha(records(n,k,label)[0])
            return data
        vis = row('visibility')
        original = row('balanced')
        for tag in ('before','limits','calibration','evidence'):
            assert vis[tag]==original[tag]
        for tag,item in [('Checked',vis['before']),('Coupled',original['after']),('Visibility',vis['after'])]:
            d = item['view']
            rows.append([f'[{n.title()}]({n}/visibility/withheld.json)',tag,num(d['depth']['median']),
                         num(d['depth']['p95']),*[num(d[b]['within']*100) for b in BANDS],num(d['depth']['coverage']*100)])
    table(lines,['Person','Fit','Median mm','P95 mm','Depth %','Local %','Fine %','Hit %'],rows,2)
    lines += ['## Reliability inside the affected features','',
        'For the saved Orla inputs the following table isolates the change due to boundary rows before '
        'introducing independent support weights. It counts only supported pixels in each fixed region. '
        'The total interior size beside it shows how much of the region that subset covers.']
    r = runs[0]
    items = []
    for v,zones in [('atlasFront',('bridge','tip','wings','nostrils','lidA','lidB','lips','earA','earB')),
                     ('front',('bridge','tip','earA','earB')),('left',('earB','jaw')),('right',('earA','jaw')),
                     ('above',('crown',)),('below',('underside',))]:
        for area in zones:
            stats = r['scores'][r['checked']][v]['regions'][area]
            if not stats['interior']:
                continue
            def entry(name):
                return r['cases'][v][name]['depth']['supportedRegions'].get(area)
            row = entry('coupled')
            if not row:
                continue
            items.append([title('saved',v),area,f"{stats['interior']:,}",f"{row['valid']:,}",
                   *[pct(entry(key)['within']) for key in ('legacy',r['checked'],'coupled','boundary','visibility')]])
    table(lines,['Camera','Feature','Interior','Supported','75 %','Checked %','Coupled %','Boundary %','Weighted %'],items,2)
    lines += ['On the two sheet ear regions the boundary correction improves the fraction within tolerance. '
              'The portrait ear regions remain mostly wrong. A method can help a group without fixing its largest miss. '
              'The [per-feature CSV](peer-regions.csv) contains all nonempty supported regions and three error bands for both people.']


def camera_tables(lines,runs):
    for r in runs:
        n,k = r['name'],r['kind']
        lines.extend(['',f"## {n.title()} · "+('Saved sheet' if k=='saved' else 'Replacement sheet'),'',
            f"[Private viewer](http://127.0.0.1:5202/?person={n}&target={k}&build={METHODS[k]}-visibility&view=front) · "
            f"[Source votes]({n}/{k}-peers.json) · [Baseline and coupled groups]({n}/{k}-peer-scores.json) · "
            f"[Edge failures]({n}/{k}-edges.json) · [Rig and coverage]({n}/visibility/{k}.json) · "
            f"[Full scores]({n}/visibility/{k}-scores.json) · [Weighted groups]({n}/visibility/{k}-peer-scores.json)", '',
            f"![{n.title()} native support, {k}]({n}/{k}-peers.jpg)",'',
            'Only the calculations in this table use the supported subset. Four is the original four-camera '
            'variant before eye clearance. Hit, median, P95, local and fine describe the visibility fit. '
            'A missing tail means missed samples reached that quantile.'])
        rows = []
        for v in order(k):
            by = r['cases'][v]
            curr = by['visibility']
            data = rates(curr)
            labels = [r['four'],r['checked'],'coupled','visibility']
            rows.append([title(k,v),f"{data['valid']:,}",pct(data['valid']/r['raw'][v]['valid']),
                    *[pct(rates(by[a])['within']) for a in labels],pct(data['coverage']),num(data['median']),
                    num(data['p95']),pct(rates(curr,'local')['within']),pct(rates(curr,'fine')['within'])])
        table(lines,['Camera','Supported','Share %','Four %','Checked %','Coupled %','Weighted %',
                     'Hit %','Median','P95','Local %','Fine %'],rows)
        lines.append('All valid rays in the visibility fit, including opposed, mixed and undecided evidence, '
                     'with the largest near, far and missing patches in pixels.')
        rows = []
        for v in order(k):
            values = r['scores']['visibility'][v]
            data = values['depth']
            rows.append([title(k,v),f"{data['valid']:,}",pct(data['coverage']),num(data['median']),num(data['p95']),
                    *[pct(values[b]['within']) for b in BANDS],
                    *[f"{data[tag]['largest']:,}" for tag in ('near','far','holes')]])
        table(lines,['Camera','All valid','Hit %','Median','P95','Depth %','Local %','Fine %','Near','Far','Hole'],rows)
    lines += ['[Original checks](checks/peer-scores.txt) · [Boundary-only scores](checks/boundary-groups.txt) · '
              '[Orla support](checks/visibility-orla.txt) · [Arun support](checks/visibility-arun.txt) · '
              '[Motion and native score output](checks/visibility.txt) · [Profile measurements](checks/front-edges.txt)']


def main():
    lines = []
    runs = [load(n,k) for n in ('orla','arun') for k in METHODS]
    tables(runs)
    start(lines,runs)
    visibility(lines,runs)
    camera_tables(lines,runs)
    (HERE/'peers.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()

