"""Paired first-stage ablations against the existing ten-view recipe."""
from common import HERE,read,sha,np
from experiment import FREEZE
from report import order,table,num,title,csv_file
from stage import SWITCHES
from compare import score_file,BANDS
from clay.fit import validate_motion

STAGES = ['camera scaffold','landmark ranges','range cage','saved cage','subdivision','fine','GLB']
NAMES = dict(off='No depth',bypass='Skip first step',normals='Normals first',ranges='Depth first',
             early='Depth only early',ten='Full ten')


def tests(n):
    source = read(FREEZE)['design']['sources'][n]['saved']
    root = HERE/n
    data = {}
    for key in NAMES:
        if key in SWITCHES:
            path = root/'stage'/('saved-'+key+'.json')
            item = read(path)
            assert item['program']==sha(HERE/'stage.py')
            assert item['initial']['maxXYMm']==0
            assert tuple(item[m] for m in ('earlyRange','earlyNormals','lateRange'))==SWITCHES[key]
            assert item['baseline']==sha(FREEZE) and not item['published']
            assert item['native']==source['native']
            section = item['sections']
            validate_motion(item['rig'])
            assert len(item['rig']['poses'])==11
        else:
            path = score_file(n,'saved',key)
            item = read(path)
            full = read(root/'fits'/(key+'.json'))
            assert full['fit']['sha256']==item['glb']
            section = full['sections']
        assert item['calibration']==source['calibration']
        assert not item['acceptance']['depthAndRelief']
        assert set(item['views'])==set(order('saved'))
        data[key] = dict(path=str(path.relative_to(HERE)),views=item['views'],glb=item['glb'],
                         sections=section)
    for k,item in data.items():
        assert item['sections']['camera scaffold']==data['ten']['sections']['camera scaffold']
        for view,card in item['views'].items():
            for band in BANDS:
                assert all(card[band][r]==data['ten']['views'][view][band][r] for r in ('tolerance','valid'))
    assert data['normals']['sections']['landmark ranges']==data['off']['sections']['landmark ranges']
    assert data['early']['sections']['landmark ranges']==data['ten']['sections']['landmark ranges']
    return data


def make():
    lines = ['# How much of the correction comes from depth?','',
     '[Study](README.md) · [Test design](stage-protocol.md) · [Signed intervention](section-response.md) · '
     '[Numerical results](stage.csv) · [Reproduction](reproduction.md)','',
     'The narrow section alone overstates the contribution of the initial range update. On Orla, a ten-view fit '
     'with all depth removed finishes at 20.4 mm, only one ruler sample wider than the full fit. '
     'The height above the same chord changes from 21.00 to 23.42 mm. A width at half height cannot '
     'show this change. The two unaltered source heights are 25.51 and 23.27 mm in the frozen calibrations.','',
     'The [ablation](stage.py) keeps the saved inputs, the depth-blind scaffold and the frozen registration. '
     'The early stage consists of three frontal updates along camera rays. Both image coordinates stay '
     'exactly fixed. The later stages are the joint cage, the subdivided surface and the export adjustments. '
     'The following comparisons use raw GLBs before separate insert clearance, with the original rig checks. '
     'They do not change any experiment in the private viewer.','',
     '## Remove one input at the frontal update','',
     '“Skip” bypasses only the first stage. “Normals first” and “Depth first” isolate one term at that stage. '
     'All three then use both terms in the joint updates. “Depth only early” uses both for the first stage '
     'and suppresses range observations thereafter. “No depth” uses the normal terms in both stages. '
     'The normal maps also help camera recovery for every row, including the no-depth control.','']
    table_rows = []
    effects = []
    bundles = {}
    for person in ('orla','arun'):
        data = bundles[person] = tests(person)
        ref = read(HERE/person/'section.json')['stages']
        records = []
        for method in ('front','atlasFront'):
            b = ref[method]['section']
            records.append(['Portrait depth' if method=='front' else 'Sheet depth','—','—','—','—',
                            num(b['width'],1),num(b['height']),num(b['area'],1)])
        for k,r in data.items():
            label = f"[{NAMES[k]}]({r['path']})"
            s = r['sections']
            glb = s['GLB'][2]
            records.append([label,*[num(s[m][2]['width'],1) for m in ('landmark ranges','range cage',
                              'saved cage','fine','GLB')],num(glb['height']),num(glb['area'],1)])
            for cam in order('saved'):
                view = r['views'][cam]
                for b in BANDS:
                    t = view[b]
                    table_rows.append([person,k,cam,b,*[t[q] for q in (
                            'valid','covered','coverage','agreeing','within','tolerance','median','p95',
                            'coveredP95','worstObserved')],*[t[q]['largest'] for q in ('near','far','holes')],
                            view['sourceMissing'],view['normalDegrees']['median'],r['glb']])
        lines += [f"### {person.title()}",'',
                  'Widths and final height are model mm. Area is the integral of relief in square mm. '
                  'Source rows report the original measurements on the same axis. “First” gives the unchanged '
                  'scaffold for the bypass row.']
        table(lines,['Fit','First','Joint','Cage','Fine','Final width','Height','Area'],records)
        for channel in ('width','height','area'):
            a,b,c,d = [data[k]['sections']['GLB'][2][channel] for k in ('off','early','normals','ten')]
            effects.append([person.title(),channel,*[f'{x:+.2f}' for x in (b-a,d-c,c-a,d-b,d-b-c+a,d-a)]])
    lines += ['## How much remains after the joint fit?','',
      'With normal terms enabled, turn frontal ranges and later ranges on and off separately. The early effect '
      'is the change in the final export when the first update gains range values. The late effect does the same '
      'for subsequent stages. Interaction is the change in the early effect when later ranges are present. '
      'Total compares full ten with no depth. A negative width change is a narrowing.']
    table(lines,['Person','Measure','Early alone','Early with late','Late alone','Late with early',
                 'Interaction','Total'],effects,2)
    lines += ['All four versions share the same starting shape. The two switches affect the evolving geometry '
       'and the weights of subsequent observations. These are paired differences for this particular procedure. '
       'They do not decompose the initial improvement relative to study 75 into independent causes.','',
       '## Camera consequences','',
       'Absolute agreement on the four independent views and the extra close view. The last three columns '
       'give percentages on the sheet-front bridge. Every result below fails the full requirements. '
       'The linked records above include every view, the two relief bands, coverage, errors on the full dressed '
       'GLB and fixed windows.','']
    for n,data in bundles.items():
        records = []
        for k,r in data.items():
            cols = [num(100*r['views'][q]['depth']['within']) for q in order('saved')[:5]]
            feature = r['views']['atlasFront']['regions']['bridge']
            records.append([NAMES[k],*cols,*[num(100*feature[b]['within']) for b in BANDS]])
        lines += [f'### {n.title()} · percentages']
        table(lines,['Fit','Front','Left','Back','Right','Portrait','Bridge','Local','Fine'],records)
    lines += ['Relative to skipping the first step, the full recipe improves frontal depth by 1.40 and '
       '1.48 percentage points, and local relief at the frontal bridge by 5.99 and 4.14 points. '
       'Both left views decline by less than a third of a point. Compared with disabling depth throughout, '
       'the full recipe improves absolute bridge agreement from 65.89% to 92.64% for Orla and from 35.09% '
       'to 44.81% for Arun. The finest band loses 0.16 and 0.89 points there.','',
       'On both people the joint fit reproduces much of the first-stage change even if the first step is '
       'skipped. Keeping the early frontal update and removing the later ranges leaves particularly large '
       'profile errors. The location of the first failure and the contribution of the fix to the final '
       'shape are separate measurements.','',
       '[Orla fits](checks/stage-orla-saved.txt) · [Arun fits](checks/stage-arun-saved.txt) · '
       '[Orla renders](checks/stage-orla-saved-scores.txt) · [Arun renders](checks/stage-arun-saved-scores.txt)','']
    csv_file(HERE/'stage.csv',['person','method','camera','band','valid','covered','coverage','agreeing',
          'within','limitMm','medianMm','p95Mm','coveredP95Mm','worstMm','largestNear','largestFar',
          'largestHole','sourceMissing','normalMedianDegrees','glb'],table_rows)
    (HERE/'stages.md').write_text('\n'.join(lines))
    print(len(table_rows),'camera and frequency comparisons')
    for row in effects:
        print(*row)


if __name__=='__main__':
    make()
