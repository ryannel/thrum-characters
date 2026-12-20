"""Count gains and regressions at native pixels for each comparison."""
import csv
from common import HERE,read,sha
from report import order,title,table,num

LABELS = {'all':'Every measured ray','supported':'Corroborated only','opposed':'Opposed only',
          'uncertain':'Undecided','mixed':'Both'}


def records(name,kind):
    src = HERE/name/(kind+'-transitions.csv')
    meta = read(src.with_suffix('.json'))
    assert meta['program']==sha(HERE/'transitions.py') and meta['table']==sha(src)
    assert meta['groups']==sha(HERE/name/(kind+'-peers.json'))
    results = {}
    with src.open() as stream:
        for record in csv.DictReader(stream):
            key = tuple(record.pop(k) for k in ('from','to','camera','region','population','band'))
            a,b = key[:2]
            assert a in meta['assets'] and b in meta['assets'] and key not in results
            row = {k:int(v) for k,v in record.items() if v}
            assert row['newlyBad']==row['near']+row['far']+row['missing']
            assert row['valid']==sum(row[k] for k in ('newlyGood','newlyBad','unchangedGood','unchangedBad'))
            assert all(row['largest'+s.title()]<=row[s] for s in ('near','far','missing'))
            results[key] = row
    assert len(results)==meta['rows']
    return results


def pp(row):
    return 100*(row['newlyGood']-row['newlyBad'])/row['valid']


def areas(lines,runs):
    data = read(HERE/'orla/changes.json')
    assert data['program']==sha(HERE/'change_plate.py')
    rows = []
    witnesses = []
    for sample in data['examples']:
        k,cam,f = (sample[j] for j in ('sheet','view','region'))
        ledger = runs['orla',k]
        area = f.title()
        counts = ('near','far','gained','lost')
        for q,desc in LABELS.items():
            r = sample[q]
            if q in ('all','supported'):
                entry = ledger['reserve','hull',cam,f,q,'depth']
                assert r['valid']==entry['valid']
                assert all(r[j]['pixels']==entry[z] for j,z in zip(counts,('near','far','newlyGood','newlyBad'),strict=True))
                assert r['near']['largest']==entry['largestNear'] and r['far']['largest']==entry['largestFar']
            if q=='all':
                assert sample['omitted']==entry['sourceMissing']
                for x in ('supported','all'):
                    t = sample[x]['witness']
                    witnesses.append([area,LABELS[x],f"({t['x']}, {t['y']})",t['group'],
                        *[num(t[w],3) for w in ('source','reserve','hull')],num(t['hull']-t['source'],3)])
            rows.append([area,desc,f"{r['valid']:,}",*[f"{r[j]['pixels']:,}" for j in counts],
                          *[f"{r[j]['largest']:,}" for j in ('near','far')]])
    lines += ['## The profile change that cost a third of a region','',
      'The two examples below compare the [coverage correction](retention.md) with its immediate successor, '
      'the [opposing outlines fit](hull.md). They use the same cameras, cut, source depth and limits. '
      'Neither loses any measured intersection. The saved frontal tip falls from 94.98% to 59.56%. '
      'On the replacement sheet the rear crown falls from 63.26% to 29.68%. '
      'The second region includes 265 unavailable source estimates which count as failures in both percentages.','',
      '![Same source, clay before and after the outline constraint, gained and lost pixels](orla/changes.jpg)','',
      'A second camera can corroborate an interval or contradict it. A ray can also have both kinds of evidence '
      'or neither. The largest columns are eight-connected clusters of new failures in the indicated direction. '
      '“Gained” and “lost” refer to depth agreement throughout this page.']
    table(lines,['Region','Evidence','Measured','Too near','Too far','Gained','Lost','Largest near','Largest far'],rows,2)
    lines += ['Of 14,933 new failures at the tip, 537 have independent support and no conflict. '
      'The corresponding fraction at the crown is 158 of 144,094. The supported crown gains 265 and loses 158. '
      'Evaluating that subset alone would reverse the conclusion. Here are the worst new errors on the two '
      'populations, at native pixel centres with zero-based column and row. Values are model mm.']
    table(lines,['Region','Population','Pixel','Group','Source','Before','After','After − source'],witnesses,4)
    lines += ['[Exact values and component boxes](orla/changes.json) · [Native support rule](peers.md) · '
              '[Render output](checks/change-plate.txt)','']


def results(lines,runs):
    rows = []
    for name in ('orla','arun'):
        rec = runs[name,'saved']
        for cam in order('saved')[:5]:
            a,b = [rec['legacy','ten',cam,'whole',q,'depth'] for q in ('all','supported')]
            rows.append([name.title(),title('saved',cam),f"{a['valid']:,}",
                  *[f"{a[k]:,}" for k in ('newlyGood','newlyBad','missing','largestNear','largestFar')],
                  f"{pp(a):+.2f}",f"{b['newlyBad']:,}",f"{pp(b):+.2f}"])
    lines += ['## Where the original fit was already right','',
      'Compare the two unmodified exports on the original evidence. The checked inserts come later. '
      'A newly empty ray was previously within tolerance. The last two columns use only uncontradicted '
      'corroborated samples. All changes are in percentage points on that population.']
    table(lines,['Person','Camera','Measured','Gained','Lost','Now empty','Largest near','Largest far',
                 'All Δ','Supported loss','Supported Δ'],rows,2)
    lines += ['## What changes when extra cameras enter the solve?','',
      'Each pair gives gains and losses against the four-view export on that same sheet. For saved inputs, '
      'obliques alone and poles alone can be compared with the joint result. Replacement inputs have the '
      'four and ten comparison. Local and fine columns give percentage-point changes for the joint result.']
    rows = []
    for (name,k),rec in runs.items():
        before,after = ('four','ten') if k=='saved' else ('directFour','direct')
        for cam in order(k)[:4]:
            def pair(m):
                a = rec.get((before,m,cam,'whole','all','depth'))
                return '—' if not a else f"+{a['newlyGood']:,} / −{a['newlyBad']:,}"
            rows.append([name.title(),k,title(k,cam),*[pair(x) for x in ('ring','poles',after)],
                 *[f"{pp(rec[before,after,cam,'whole','all',band]):+.2f}" for band in ('depth','local','fine')]])
    table(lines,['Person','Sheet','View','Obliques','Poles','All six','Depth Δ','Local Δ','Fine Δ'],rows,3)
    lines += ['## Same withheld portrait, changed capture','',
      'The range observations for both solves come from the selected sheet alone. Test both against the '
      'same close depth in the saved camera. Neither solve uses this close depth.']
    rows = []
    for name in ('orla','arun'):
        rec = runs[name,'saved']
        for band in ('depth','local','fine'):
            a = rec['solo','direct','front','whole','all',band]
            rows.append([name.title(),band,f"{a['valid']:,}",f"{a['newlyGood']:,}",f"{a['newlyBad']:,}",
                f"{pp(a):+.2f}",f"{a['largestNear']:,}",f"{a['largestFar']:,}"])
    table(lines,['Person','Measure','Measured','Gained','Lost','Net Δ','Largest near','Largest far'],rows,2)


def main():
    runs = {(name,k):records(name,k) for name in ('orla','arun') for k in ('saved','direct')}
    lines = ['# Which pixels changed their verdict?','',
       '[Study](README.md) · [Profile experiment](hull.md) · [Visibility](peers.md) · [Commands](reproduction.md)','',
       'A single improvement can conceal two large changes in opposite directions. On Orla’s saved sheet, '
       'the ten-view solver brings 1,092,686 front pixels inside the frozen depth tolerance and pushes 184,176 '
       'previously accurate rays outside it. One newly failing cluster extends over 74,781 pixels. '
       'Both directions matter even when the fraction passing rises by more than 30 points.','']
    first = runs['orla','saved']['legacy','ten','atlasFront','whole','all','depth']
    assert (first['newlyGood'],first['newlyBad'],first['largestFar'])==(1092686,184176,74781)
    areas(lines,runs)
    results(lines,runs)
    lines += ['## Full ledgers','',
      'The [comparator](transitions.py) reads native signed errors or renders the same GLB again. '
      'It checks the exact counts against both original scorecards. Whole-camera records cover absolute depth '
      'and both relief bands. Regional records here cover absolute depth. The main scorecards retain all '
      'three bands at every visible feature. For local and fine residuals, a missing neighbour can invalidate '
      'the filtered measurement. Positive residuals are nearer than the reference and negative ones farther.','',
      'Each row partitions the measured rays into unchanged passes, unchanged failures, gains and losses. '
      'Each newly failing ray is counted once as near, far or missing. The all-ray rows separately list absent '
      'source estimates. Whole-frame statistics divide by measured samples. Fixed regional gates conservatively '
      'count unavailable source depths as additional failures. Supported rows exclude unavailable estimates by definition. '
      'Regions overlap, so their counts cannot be added.','']
    for (n,k),data in runs.items():
        file = f'{n}/{k}-transitions'
        lines += [f"* [{n.title()} · {k}]({file}.csv) has {len(data):,} rows. [Asset hashes]({file}.json)"]
    lines += ['','[Actual comparisons](checks/transitions.txt) · [Report checks](checks/change-report.txt)','']
    (HERE/'transitions.md').write_text('\n'.join(lines))
    print(sum(map(len,runs.values())),'rows, both directions, common denominators and evidence checked')


if __name__=='__main__':
    main()
