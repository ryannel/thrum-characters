"""Readable, same-ray accounting of input and actual GLB compatibility."""
from common import HERE,ROOT,read,sha,np
import json
from collections import Counter
from cells import meta,storage,MODES,GROUPS
from report import num,table,csv_file
from compare import check_export

PEOPLE=('orla','arun')
SETS=('saved','direct')
MAIN=('front','left','rear','right')
MAIN_TITLE={'front':'Front','left':'Left','rear':'Back','right':'Right'}
METHOD=dict(saved='ten-checked',direct='direct-checked')
CAMERAS=['valid','silhouetteAlone','rangeOnly','samplingWitness','uncertainFree','boundedRejected',
         'boundedUnknown','boundedWitness']


def ledgers():
    source,regional,checked,local=[],[],[],[]
    docs={}
    hull={}
    for n in PEOPLE:
        for kind in SETS:
            p=HERE/n/(kind+'-cells.json')
            d=read(p)
            defaults=json.loads(json.dumps(meta()))
            assert all(d[k]==v for k,v in defaults.items())
            joint=read(HERE/n/(kind+'-joint.json'))
            assert joint['program']==sha(HERE/'cells_export.py') and joint['rays']==sha(p)
            for m,code in joint['models'].items():
                assert code==sha(check_export(n,m))
            docs[n,kind]=d['views']
            hull[n,kind]=joint['views']
            for k,rec in d['views'].items():
                assert sha(storage(n,kind,k))==rec['archive']
                for tag,group in rec['groups'].items():
                    assert group['valid']==sum(group[q] for q in (
                        'silhouetteAlone','rangeOnly','boundedWitness','uncertainFree','boundedUnknown'))
                    assert not group['boundedUnknown'] and not group['uncertainFree']
                    source.append([n,kind,k,tag,rec['interior'],*[group[q] for q in CAMERAS],
                                   *[rec['measures'][mode+'-'+tag][q] for mode in MODES
                                        for q in ('hit','impossible','omitted','unresolved')]])
                    for area,r in rec['regions'].items():
                        regional.append([n,kind,k,area,tag,*[r[tag][key] for key in CAMERAS]])
                for m,r in joint['views'][k].items():
                    for area,g in [('whole',r['groups']),*r['regions'].items()]:
                        record = rec['groups']['all'] if area=='whole' else rec['regions'][area]['all']
                        assert record['valid']==sum(x['valid'] for x in g.values())
                        assert record['boundedWitness']==g['possible']['valid']
                        assert record['rangeOnly']==g['measuredConflict']['valid']
                        assert record['silhouetteAlone']==g['outlineConflict']['valid']
                        assert not g['outlineConflict']['joint'] and not g['measuredConflict']['joint']
                        assert all(0<=x['joint']<=x['depth']<=x['valid']-x['missing'] for x in g.values())
                        for who,t in g.items():
                            (local if area!='whole' else checked).append([n,kind,k,m,area,who,
                                *[t[q] for q in ('valid','missing','depth','joint')]])
    csv_file(HERE/'cells.csv',['person','sheet','view','group','interior',*CAMERAS,*[
        mode+'_'+q for mode in MODES for q in ('hit','impossible','omitted','unresolved')]],source)
    csv_file(HERE/'cells-regions.csv',['person','sheet','view','area','group',*CAMERAS],regional)
    labels=['person','sheet','view','method','area','stratum','valid','missing','depth','joint']
    csv_file(HERE/'joint.csv',labels,checked)
    csv_file(HERE/'joint-regions.csv',labels,local)
    print('Verified',len(source),'inputs',len(regional),'regions',len(checked)//4,
          'GLB views and',len(local)//4,'GLB regions')
    return docs,hull


def main():
    docs,hull=ledgers()
    totals=Counter()
    for views in docs.values():
        for q in views.values():
            totals.update(q['groups']['all'])
            totals['interior']+=q['interior']
            for d in q['measures'].values():
                assert d['unresolved']==0
    print(dict(totals))
    lines=['# Which intervals could fit every other outline?','',
      '[Study](README.md) · [Test design](cells-protocol.md) · [Original bound](bounds.md) · '
      '[Convex check](outline-test.md) · [New portrait](reproduction.md#a-new-portrait)','',
      'Every pixel in the two saved profile-tip windows admits a point inside the other outlines '
      'when given complete freedom in depth. Constrain just its own depth, and the same test rules '
      'out **25,781 of 31,293** on Orla and **13,945 of 13,945** on Arun. No other depth image '
      'enters this test. Most of those failures appear when the four oblique outlines enter.','',
      'This result and the [frontal range bound](bounds.md) ask different questions. The earlier '
      'bound uses the actual depth at the front. That test rules out every saved profile-tip '
      'pixel on both people. Here the witness cameras supply only silhouettes. All conclusions '
      'depend on the calibrated poses and complete common framing. A failed interval can be a '
      'range, pose, crop, segmentation or identity error.','',
      '![Orla profile intervals with four, eight and ten cameras](orla/cells.jpg)','',
      '## What the extra views tell us','',
      'Each row sums both profile windows. Counts show how many rays have an admissible position '
      'when free but none within their own measured interval. The last column also requires an '
      'admissible free position with only the sampling allowance.']
    rows=[]
    for (n,kind),views in docs.items():
        def count(g,what):
            return sum(views[k]['regions']['tip'][g][what] for k in ('left','right'))
        assert count('all','silhouetteAlone')==0
        rows.append([n.title(),f'[{kind}]({n}/{kind}-cells.json)',
              f"{count('all','valid'):,}",*[f"{count(g,'rangeOnly'):,}" for g in GROUPS],
              f"{count('all','samplingWitness'):,}"])
    table(lines,['Person','Sheet','Valid','Main','Level ring','All ten','Sampling only'],rows,2)
    lines += ['On the replacement Orla right profile, the poles add 6,290 rejected ranges. '
          'They add none in the other three pairs. This measures the ability to expose a '
          'contradiction. It does not show which observation is accurate.','',
          '![Arun profile intervals on both sheets](arun/cells.jpg)','',
          '## What survives export','',
          'The four input sets contain 120,874,358 interior centres across 42 cameras. '
          '157,625 have no source range. Of 120,716,733 measured rays, 4,407,623 cannot fit '
          'the outlines at any depth under the stated assumptions. On 15,233,304 more, '
          'a point exists only outside the measured interval. The remaining 101,075,806 '
          'admit at least one point in that interval. None of the interval searches stopped '
          'undecided. A separate compatible position for every ray would still not prove that '
          'one opaque surface could realise them all.','',
          'This table checks the **actual checked ten-view GLB**. Outline and range are the '
          'two disjoint failure fractions above. Possible is their complement. Depth counts '
          'ordinary first hits within the fixed tolerance. Joint counts the same hits that '
          'also project into every other enlarged silhouette. The last column counts depth hits '
          'lost under this extra test, including cases with a different possible depth. '
          'All percentages use the entire valid camera. Missing geometry fails both tests. '
          'These diagnostics leave the original scoring rules unchanged.']
    rows=[]
    for (n,kind),views in docs.items():
        for k in MAIN:
            info=views[k]['groups']['all']
            values=hull[n,kind][k][METHOD[kind]]['groups']
            depth,joint=[sum(r[key] for r in values.values()) for key in ('depth','joint')]
            sample=info['valid']
            counts=[info['silhouetteAlone'],info['rangeOnly'],info['boundedWitness'],depth,joint]
            rows.append([n.title(),kind,MAIN_TITLE[k],f'{sample:,}',*[num(100*v/sample) for v in counts],f'{depth-joint:,}'])
    table(lines,['Person','Sheet','View','Valid','Outline %','Range %','Possible %','Depth %','Joint %','Lost'],rows,3)
    lines += [
      'On Orla’s replacement front, 411,225 points meet their own depth but project outside '
      'at least one other witness. On Arun’s saved left only 8,054 depth hits fail the additional '
      'test. However just 64.3% of the recorded intervals there have a possible position and '
      'the checked mesh realises about 35% jointly. This separates camera disagreement from '
      'error remaining on individually feasible observations.','',
      'In this diagnostic, the four-view and depth-disabled fits are evaluated against the same ten directions. '
      'The original four-camera test stays independent in the main study. See the [camera '
      'counts](cells.csv), [input regions](cells-regions.csv), [116 GLB comparisons](joint.csv) '
      'and [exported regions](joint-regions.csv). In the input ledgers, sampling, free and bounded '
      'have separate hit, rejection, omission and unresolved counts. In the export ledgers, '
      'sum the disjoint strata of a given camera or region to obtain its original denominator. '
      'Do not sum overlapping anatomical windows.','',
      '## How a depth is admitted or ruled out','',
      'The [implementation](../../pipeline/depth/intervals.py) uses the rigid transformation between '
      'camera frames. Each destination pixel coordinate is affine in the source depth. Use the '
      'whole line for the free test. Clip to the measured range ±2.896 mm for the bounded test. '
      'Each witness admits original foreground cells plus a 1 + √2 pixel rim allowance and '
      'another 2.896 mm of room. Include half a cell diagonal when deciding which cells this '
      'touches. A separate sampling-only test omits the physical room. These are explicit '
      'diagnostic allowances. They do not erode the source support or change the depth scores.','',
      'For each interval, [project its midpoint](../../pipeline/depth/intervals.cpp). If it '
      'lands in occupied cells in every camera, retain that single 3D point. Otherwise '
      'enclose the projected segment by a rectangle in each witness. An empty rectangle '
      'rules out the interval. Split any remaining interval in half. Limits of 32 levels '
      'and 4,096 visits protect against degenerate cell ties. Exceeding a limit is undecided. '
      'A witness valid for more restrictive masks also supplies a constructive answer for '
      'the corresponding relaxed test. The [study code](cells.py) reloads the stored witness '
      'depths and checks each by direct world-space projection.','',
      'These tests assume complete silhouettes. Treat the neck with particular care. '
      '[Opening the convex bound downwards](outline-test.md) removes almost all convex '
      'contradictions on Arun. The unfilled-cell calculation instead retains the actual '
      'bottom edge and shows the cost of the different cuts.','',
      '## A two-pixel failure on known geometry','',
      'With known distances constrained to zero error, two of 1,282,840 head rays failed the '
      '[first check](control/cells-centres.json). Both are in the front obliques near the '
      'lower cut. The left sample (391, 509) lies on triangle 121833. It projects to '
      '(391.622, 509) in the front. The triangle crosses this cell but misses its centre. '
      'The nearest occupied centre is 2.806 pixels away.','',
      '![Same synthetic triangle in two detector grids](control/subpixel.jpg)','',
      'On a known mesh it is possible to [enumerate edge crossings](subpixel.py) as well '
      'as covered pixel centres. This tests coverage of the entire detector cell. Using '
      'that independent construction for the synthetic witness silhouettes recovers every '
      'original centre on the solid, head and full body, 2,794,772 rays, with no change to '
      'source depths or numerical tolerances. The extra triangles are unavailable on real '
      'images. Thin edges remain a limitation of any test on raster masks. The two '
      '[minimal cases](control/subpixel.json) and [original programme](revisions/cells_centres.py) '
      'are preserved.','',
      '## Reuse','',
      'The optional [command](reproduction.md#a-new-portrait) runs before sculpting. '
      'Its separate [implementation](../../pipeline/turnaround/ray_check.py) recomputes the '
      'free and bounded tests independently. Four witnesses use only the main silhouettes. '
      'Every native label and anatomical count was compared to the archived study results '
      'on the Orla replacement with four and ten witnesses and on Arun with an additional '
      'close portrait. The PNG identifies the five classes. In the numerical archive, '
      '−2 is outside the tested domain, −1 is undecided, 0 is impossible and 1 is a stored '
      'point. The possible depths are examples, never inputs to an ordinary fit.','',
      '[First control](checks/cells-centres.txt) · [Cell coverage](checks/cells-control.txt) · '
      '[Unit tests](checks/interval-tests.txt) · [All rays](checks/cells.txt) · '
      '[Export checks](checks/cells-export.txt) · [Ten-view command](checks/raytest-verified.txt) · '
      '[Four-view and close commands](checks/raytest-other.txt) · [Check summary](checks/cells-report.txt)','']
    assert [totals[k] for k in ('interior','valid','silhouetteAlone','rangeOnly','boundedWitness')]==[
              120874358,120716733,4407623,15233304,101075806]
    (HERE/'cells.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
