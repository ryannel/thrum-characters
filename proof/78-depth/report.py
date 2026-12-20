"""Readable, machine-checkable ledgers derived from the native GLB comparisons."""
from collections import defaultdict
from functools import lru_cache
import csv
import json
from common import HERE, ROOT, CACHE, read, save, sha, np
from compare import score_file,check_export,scheduled,BANDS,CLASSES,MAIN
from experiment import SOURCES, FREEZE, CORE, CHECKED, verify, variants
from render import TITLES
from data import paths
from fields import native
from clay.score import certify
from clay.observations import DENSE


def num(x,prec=2):
    if x is None:
        return '—'
    return f'{x:.{prec}f}'


def pct(x):
    return num(x*100,1)


def title(target,key):
    if key=='front' and target not in ('direct','solo','wide','wide-repeat'):
        return 'Portrait'
    if key=='atlasFront':
        return 'Front'
    return TITLES[key]


def order(target):
    if target in ('direct','solo','wide','wide-repeat'):
        return ('front','left','rear','right','left45','left135','right135','right45','above','below')
    return ('atlasFront','left','rear','right','front','left45','left135','right135','right45','above','below')


def table(lines,cols,rows,ntext=1):
    lines.extend(['','| '+' | '.join(map(str,cols))+' |',
                  '| '+' | '.join(['---']*ntext+['---:']*(len(cols)-ntext))+' |'])
    for row in rows:
        if len(row)!=len(cols):
            raise ValueError([row,cols])
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')


def csv_file(path,columns,lines):
    with path.open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(columns)
        for data in lines:
            if len(data)!=len(columns):
                raise ValueError([columns,data])
            writer.writerow(data)


@lru_cache(maxsize=24)
def scores(name,target,method):
    if 'wide' in (target,method):
        root = HERE/name/'wide'
        file = root/f'{method}-on-{target}.json'
        expected = (read(root/'fit.json')['fit']['sha256'] if method=='wide' else
                    sha(check_export(name,method)))
    else:
        file = score_file(name,target,method)
        expected = sha(check_export(name,method))
    record = read(file)
    seal = read(HERE/name/(target+'-fields.json'))
    rows = record['views']
    if (expected!=record['glb'] or record['calibration']!=seal['calibration'] or
            record['evidence']!=sha(native(name,target)/'registration.json') or
            record['limits']!=read(HERE/'tolerances.json')['limits'] or
            record['acceptance']!=certify(rows) or record['published'] is not False):
        raise ValueError('Different comparisons '+str(file))
    assert set(order(target))==set(rows)
    for k,item in rows.items():
        raw = seal['views'][k]
        assert item['sourceMissing']==raw['depthUnavailable']
        assert raw['total']==raw['background']+raw['boundary']+raw['depthUnavailable']+raw['depthValid']
        for b in BANDS:
            r = item[b]
            assert raw['depthValid']==r['valid']==r['covered']+r['missing']
            assert r['agreeing']<=r['covered'] and r['within']==r['agreeing']/r['valid']
            assert r['passed']==(r['agreeing']==r['valid'])
    return rows


def pairs(name):
    for checked in [False,True]:
        for target,methods in scheduled(name,checked=checked).items():
            for method in methods:
                yield target,method
    if (HERE/name/'wide/fit.json').exists():
        for target in ('direct','saved','wide'):
            yield target,'wide'
        yield 'wide','direct'


def csvs(name):
    root = HERE/name
    cases = []
    patches = []
    regions = []
    support = []
    masks = {}
    local = ('valid','covered','missing','agreeing','coverage','within','median','p95',
             'coveredP95','signedMedianObserved','worstObserved','tolerance','passed')
    group = ('valid','coverage','within','median','p95','coveredP95')
    common = ['target','fit','view','band']
    for target,method in pairs(name):
        data = scores(name,target,method)
        raw = read(root/(target+'-fields.json'))['views']
        for k in order(target):
            item = data[k]
            normal = item['normalDegrees']
            corners = raw[k]
            for b in (*BANDS,'fullExport'):
                idx = [target,method,k,b]
                r = item[b]
                cases.append([*idx,*[r[f] for f in local],item['sourceMissing'],corners['boundary'],
                    corners['background'],corners['total'],r['agreeing']/corners['interiorPixels'],
                    *([normal['median'],normal['p95'],normal['coveredP95']] if b=='depth' else [None]*3),
                    item['uncroppedChange']])
                for sign in ('near','far','holes'):
                    c = r[sign]
                    patches.append([*idx,sign,c['count'],c['largest'],*(c['box'] or [None]*4)])
                if b=='fullExport':
                    continue
                for role,details in item['regions'].items():
                    if not details['interior']:
                        regions.append([*idx,role,0,None,*([None]*len(local)),None,None])
                        continue
                    mask = details['mask'],details['origin'],details['interior'],details['sourceMissing']
                    assert masks.setdefault((target,k,role),mask)==mask
                    r = details[b]
                    assert r['valid']==details['interior'] and r['missing']>=details['sourceMissing']
                    regions.append([*idx,role,details['interior'],details['sourceMissing'],
                                    *[r[f] for f in local],details['normalDegrees']['median'],details['normalDegrees']['p95']])
                for role,details in item.get('byEvidence',{}).get(b,{}).items():
                    support.append([*idx,role,*[details.get(f) for f in group]])
    csv_file(root/'views.csv',common+list(local)+['sourceMissing','boundary','background','total','allInteriorWithin',
        'normalMedianDeg','normalP95Deg','normalCoveredP95Deg','uncroppedChange'],cases)
    csv_file(root/'patches.csv',common+['sign','components','largestPx','x','y','width','height'],patches)
    csv_file(root/'regions.csv',common+['region','interior','sourceMissing',*local,'normalMedian','normalP95'],regions)
    csv_file(root/'support.csv',common+['evidence',*group],support)
    print(name,len(cases),'band checks',len(regions),'regions',len(patches),'patches',
          len(support),'evidence groups',len(masks),'common ROI masks',flush=True)


def within(item):
    return [pct(item[b]['within']) for b in BANDS]


def view_rows(data,target):
    for key in order(target):
        item = data[key]
        r = item['depth']
        yield [title(target,key),f"{r['valid']:,}",pct(r['coverage']),num(r['median']),num(r['p95']),
               num(r['coveredP95']),*within(item),num(item['normalDegrees']['median'],1)]


def audit_rows(data,target,raw):
    for key in order(target):
        item = data[key]
        d = item['depth']
        row = raw[key]
        yield [title(target,key),*[f"{row[k]:,}" for k in ('total','background','boundary','depthUnavailable')],
               f"{d['missing']:,}",f"{d['near']['largest']:,}",f"{d['far']['largest']:,}",
               f"{d['holes']['largest']:,}",pct(item['fullExport']['coverage']),pct(item['fullExport']['within'])]


def details(lines,name,target,method):
    data = scores(name,target,method)
    raw = read(HERE/name/(target+'-fields.json'))['views']
    table(lines,['Camera','Valid px','Hit %','Median','P95','Hit P95','Depth %','Local %','Fine %','Normal °'],
          view_rows(data,target))
    lines += ['Every source pixel belongs to background, the one-pixel rim, a depth omission or a valid ray. '
              'A miss is a valid ray with no GLB hit. The three patch columns give the largest eight-connected '
              'components in pixels, split by sign and missing hits. The last two columns render the entire dressed GLB without the head cut.']
    table(lines,['Camera','All px','Background','Rim','No map','Miss','Near','Far','Hole','Full hit %','Full in %'],
          audit_rows(data,target,raw))
    lines += ['The local tests retain the whole fixed region, including unavailable depth. '
              'A dash in a tail means missing samples reached that quantile. The raw counts and matching masks '
              'are in [regions.csv](regions.csv) and the score JSON.']
    regions = [('front','bridge'),('front','tip'),('front','wings'),('front','nostrils'),
               ('front','lidA'),('front','lidB'),('front','lips'),('front','cheeks'),('front','forehead'),
               ('left','earA'),('left','earB'),('right','earA'),('right','earB'),('left','jaw'),('right','jaw'),
               ('below','underside'),('above','crown'),('rear','nape')]
    refs = ('legacy','off','four','ten') if target=='saved' else ('solo','directOff','directFour','direct')
    if target=='saved':
        regions = [('atlasFront',k) for key,k in regions[:7]]+regions
    rows = []
    for key,roi in regions:
        segment = data[key]['regions'][roi]
        if not segment['interior'] and roi.startswith('ear'):
            continue
        def frac(label):
            r = scores(name,target,label)[key]['regions'][roi]
            return pct(r['depth']['within']) if r['interior'] else '—'
        r = segment.get('depth',{})
        rows.append([title(target,key),roi,f"{segment['interior']:,}",*[frac(label) for label in refs],
                    *(within(segment) if segment['interior'] else ('—','—','—')),
                    num(r.get('median')),num(r.get('p95'))])
    table(lines,['Camera','Region','Pixels',('75 %' if target=='saved' else 'Old %'),'Off %','Four %',
                 'Ten %','Checked %','Local %','Fine %','Median','P95'],rows,2)


def main_table(lines,name,target,controls):
    keys = order(target)[:4]
    lines += ['The first four percentages are independent depth tests. Each row uses exactly the same reference for each column. '
              'The last four columns show the corresponding local relief test.']
    rows = []
    for label in controls:
        d = scores(name,target,label)
        rows.append([f'[{label}](scores/{target}/{label}.json)',*[pct(d[k][b]['within']) for b in ('depth','local') for k in keys]])
    table(lines,['Candidate','Front','Left','Back','Right','Front L','Left L','Back L','Right L'],rows)


def attribution(lines,name):
    lines += ['## How supplementary views change agreement',
              '', 'Values are percentage points relative to four views, using the original unmodified exports. '
              'The first group adds only the obliques. The second adds only the high and low cameras. '
              'The last adds both. A negative value marks a regression. The close portrait is an extra frontal map, '
              'with the two frontal weights sharing one vote.']
    for target,base,alts in [('saved','four',['ring','poles','ten']),('direct','directFour',['direct'])]:
        header = ['Camera']
        for alt in alts:
            header.extend([alt+' D',alt+' L',alt+' F',alt+' hit'])
        ref = scores(name,target,base)
        lines += ['### '+('Saved observations' if target=='saved' else 'Replacement sheet')]
        rows = []
        for key in order(target):
            changes = []
            for alt in alts:
                test = scores(name,target,alt)[key]
                x = ref[key]
                values = [test[k]['within']-x[k]['within'] for k in BANDS]
                values.append(test['depth']['coverage']-x['depth']['coverage'])
                changes.extend([f'{v*100:+.2f}' for v in values])
            rows.append([title(target,key),*changes])
        table(lines,header,rows)
    lines += ['### Evidence behind the saved ten-view fit','',
              'Each item is the fraction within the absolute tolerance in that evidence class. '
              'Support comes from the source maps before fitting. Mixed rays have both corroborating and contradictory peers. '
              'All classes, including unclassified native pixels, remain in the main denominator.']
    rows = []
    for key,a in scores(name,'saved','ten').items():
        data = a['byEvidence']['depth']
        rows.append([title('saved',key),*[f"{pct(data[k]['within'])}% of {data[k]['valid']:,}" if data[k]['valid'] else '—'
                      for k in ('corroborated','oneView','contradiction','mixed','unclassified')]])
    table(lines,['Camera','Agrees','Unconfirmed','Contradicted','Mixed','Unclassified'],rows)

def sections(lines,name):
    root = HERE/name
    lines += ['## The transverse section','',
              'Width at half the relief above a straight chord, in model mm. Each column gives distance down from '
              'the pupil line. The 19 mm column uses the original ±21 mm chord. The others have their own fixed '
              'chords in [trace.py](../trace.py). A low tip section can change which ridge dominates. '
              'Read the whole profile alongside the region errors.']
    cols = ['Surface',5,12,'**19**',26,31,35,37]
    prior,off = [read(root/(k+'-trace.json'))['sections'] for k in ('legacy','disabled')]
    data = read(root/'section.json')['stages']
    rows = []
    def add(source,label=None):
        rows.append([label or source,*[num(row['width'],1) for row in prior[source]]])
    for key in ('portrait native','portrait packed','turnaround native','turnaround packed','template'):
        add(key)
    for k in ('onlyX','onlyY'):
        rows.append([k,*[num(x,1) for x in data[k]['widths']]])
    for k in ('landmarks','landmarks front','landmarks atlasFront','volume-0.66','volume-0.47',
              'volume-0.35','ears','tangent integration','margin cage','second subdivision',
              'detailSearch','profileSearch','lidSearch','lipSearch','projectionSearch','GLB'):
        add(k)
    for k in ('margin cage','GLB'):
        rows.append(['75 off · '+k,*[num(r['width'],1) for r in off[k]]])
    for key in ('off','four','ten','ten-checked','direct','direct-checked','wide'):
        if key=='wide':
            traces = {'GLB':read(root/'wide/fit.json')['section']}
        else:
            traces = read(root/'fits'/(key+'.json'))['sections']
        for k,r in traces.items():
            if k!='GLB' and key!='ten':
                continue
            rows.append([key+' · '+k,*[num(x['width'],1) for x in r]])
    table(lines,cols,rows)
    lines += ['[Native strip and coordinate ablations](section.json) · [Study 75 stages and losses](legacy-trace.json) · '
              '[Study 75 without depth](disabled-trace.json) · [New fit](fits/ten.json)','',
              '![Profiles and signed relief](section.jpg)','']


def intervention(lines,name):
    root = HERE/name/'intervention'
    lines += ['## Sensitivity to an edited depth field','',
              'Add and subtract prescribed smooth changes on separate forehead patches. Project each change into '
              'the measured depth fields without editing a colour, mask, landmark, normal, pose or depth coefficient. '
              'The two columns for each patch compare mean change in the core of the input and exported GLB, in mm. '
              'Gain is the least-squares coefficient of the entire measured change, with one meaning exact recovery. '
              'The remote P95 measures movement away from both features.']
    rows = []
    for method in ('legacy','disabled','off','four','ten'):
        item = read(root/(method+'.json'))
        for key in ('front','atlasFront'):
            r = item[key]
            row = [f'[{method}](intervention/{method}.json)',title('saved',key)]
            for k in ('raised','recessed'):
                row.extend([num(r[k][f],3) for f in ('sourceCoreMm','outputCoreMm','coefficient')])
            rows.append(row+[num(r['remoteP95Mm'],3),r['changedVisibility']])
    table(lines,['Fit','Test','Raised in','Out','Gain','Recess in','Out','Gain','Remote P95','Changed hits'],rows,2)


def exchange(lines,name):
    lines += ['## Swapping captures with the same solver','',
              'Every pair of rows uses the same fixed target cameras and depth gauge. The last column is the '
              'original close portrait evaluated in the saved frame. That map was withheld from solo, direct, '
              'directFour, directOff and wide. The original photograph still supplies identity landmarks. '
              'The portrait depth is a training observation for ten, alternative, same and repeat.']
    rows = []
    exchanges = [('saved','solo','direct'),('solo','solo','direct'),('direct','solo','direct'),
                 ('saved','ten','alternative'),('alternative','ten','alternative'),
                 ('direct','direct','wide'),('wide','direct','wide'),('saved','direct','wide')]
    if 'same' in SOURCES[name]:
        exchanges.extend([('saved','ten','same'),('same','ten','same'),
                          ('alternative','alternative','repeat'),('repeat','alternative','repeat')])
    for target,m,n in exchanges:
        for label in (m,n):
            data = scores(name,target,label)
            close = scores(name,'saved',label)['front']
            rows.append([target,label,*[pct(data[k]['depth']['within']) for k in order(target)[:4]],
                         pct(data['above']['depth']['within']),pct(data['below']['depth']['within']),
                         num(close['depth']['median']),pct(close['depth']['within'])])
    table(lines,['Target','Fit','Front %','Left %','Back %','Right %','High %','Low %','Portrait mm','Portrait %'],rows,2)
    lines += ['Reciprocal comparisons have different evidence on their two axes. Improving the fit on a newly '
              'generated map can mean that the map is easier to reproduce. The same-source rows, external portrait '
              'and spatial error maps are the checks on that interpretation.']


def clearance(lines,name):
    lines += ['## Read-back and eye clearance','',
              'These checks were added after seeing a visible piece of an eye below a lower lid. '
              'Each follow-up uses the original fit, calibrated landmarks and the same motion rig. '
              'Clearance is a lower bound over both analytic insert envelopes and every exterior skin triangle '
              'at rest, half and full excursion in five poses. Contact counts in this table are for the resting mesh. '
              'Islands are detached visible areas measured in the portrait frame. IoU compares the two visible openings '
              'to the two independently measured portrait polygons.']
    rows = []
    for label in variants(name):
        new = label+CHECKED
        i = read(HERE/name/'fits'/(new+'.json'))['fit']
        a,b = i['before'],i['after']
        bound = min(r['lowerBoundMm'] for pair in b['poses'].values() for r in pair)
        contact = lambda obj:sum(x['intersections'] for x in obj['poses']['Rest'])
        area = lambda obj:sum(x['satelliteMm2'] for x in obj['optical'])
        iou = lambda obj:' / '.join(num(r['iou'],3) for r in obj['optical'])
        assert b['clear'] and not contact(b) and not area(b)
        assert len(b['poses'])==len(i['rig']['poses'])==11 and not any(r['intersections'] for r in i['rig']['poses'].values())
        rows.append([f'[{label}](fits/{new}.json)',contact(a),contact(b),num(area(a)),num(area(b)),iou(a),iou(b),
                     num(bound,4),num(i['skin']['storageMaxMm'],6)])
    table(lines,['Parent','Before','After','Island mm²','After','IoU before','IoU after','Gap mm','Store mm'],rows)
    lines += ['The original and follow-up exports remain separate. The labels ending in -checked indicate '
              'verified eye clearance. These assets still fail the strict real-map tests.','','![Eye inserts before and after the clearance correction](eyes.jpg)','']


def report(name):
    lines = ['# '+name.title()+' in clay','',
             '[Study and method key](../README.md) · [Capture review](capture.md) · [Full views](views.csv) · '
             '[Patches](patches.csv) · [Local regions](regions.csv) · [Evidence groups](support.csv)','',
             'The first four rows of each detailed scorecard are independent tests. None passes in full. '
             'Depth, local and fine percentages are fractions within 2.896, 0.800 and 0.482 mm at the 62.5 mm pupil '
             'span. Median and P95 are absolute range errors in model mm over the original valid rays, with missing '
             'hits charged as infinite. Hit P95 uses only covered samples. The normal column is the median angular error. '
             'All figures come from the re-imported GLB. The four-view fits reserve all six additional cameras.',
             '', '![Original and oblique comparison](comparison.jpg)','',
             '## Saved evidence','',
             'Study 75 is the preserved original. The original depth-disabled control is disabled. '
             'The new ablation is off. Percentages use the same fixed rays on every row.']
    if read(HERE/name/'cameras.json')['outlineOnly']:
        lines += ['', '**The historic sheet is geometry-only.** All of its reference views use depth in place of colour. '
                  'Only the chosen portrait and separately reviewed replacement can supply colour.']
    main_table(lines,name,'saved',['legacy','disabled','off','four','poles','ring','ten','ten-checked'])
    for target,method in [('saved','ten-checked'),('direct','direct-checked')]:
        if target=='direct':
            lines += ['## One portrait and the replacement sheet','',
                      'The reference front here is the front cell. No extra close depth observation entered these fits.']
            main_table(lines,name,target,['solo','directOff','directFour','direct','direct-checked'])
        lines += ['### Detailed ten-view result after the clearance check','']
        details(lines,name,target,method)
        lines += [f'![Four clay views]({target}-clay.jpg)','',f'![Signed error and relief]({target}-range.jpg)','',
                  f'[Local enlargements]({target}-detail.jpg) · [Complete turnaround]({target}-orbit.jpg) · '
                  f'[Original fit](scores/{target}/{method.removesuffix(CHECKED)}.json) · '
                  f'[Checked export](scores/{target}/{method}.json)','']
    sections(lines,name)
    intervention(lines,name)
    attribution(lines,name)
    exchange(lines,name)
    clearance(lines,name)
    (HERE/name/'README.md').write_text('\n'.join(lines).strip()+'\n')


if __name__=='__main__':
    import sys
    verify()
    for name in sys.argv[1:] or SOURCES:
        csvs(name)
        report(name)

