"""Paired range bounds and actual export outcomes, with fixed reference regions."""
from common import HERE,read,sha,np
from report import table,csv_file,num,title
from ray_bounds import OUTCOMES


def ordering(lines,cases):
    results = {(n,k):read(HERE/n/(k+'-order.json')) for n,k in cases}
    demo = results['orla','saved']['profiles']['left']['ring']['regions']['tip']['witness']
    first,second,raw = demo['frontPixel'],demo['profilePixel'],demo['maximumCode']
    assert raw==demo['profileCode']
    lines.extend(['## Could another depth scale fix the profile?','',
         'Give the profile an arbitrary nondecreasing function of the decoded pixel value. This includes any positive scale and offset. '
         'Keep the sheet front calibration and camera poses fixed. A third view contributes only its silhouette. '
         'The profile depth conversion from the fit no longer enters the test.','',
         f'For example, the saved Orla front pixel {tuple(first)} must have a surface at least as near in the left profile as the projection of that pixel. '
         f'The largest code in the profile strip is {raw:.6f}. '
         f'Even with both error allowances the converted depth at this code must reach **{demo["frontLowerMm"]:.2f} mm**. '
         f'The tip pixel {tuple(second)} has the same code. '
         f'The left rear oblique silhouette places this pixel at most {demo["profileCeilingMm"]:.2f} mm towards the viewer. '
         f'Adding the full depth allowance gives an upper limit of **{demo["upperMm"]:.2f} mm** on the converted value. '
         f'Another conversion cannot close the {demo["marginMm"]:.2f} mm gap. '
         f'There are {demo["lowerWitnesses"]:,} frontal rays that give an incompatible lower bound for this one tip pixel.','',
         'For the lower bound the [test](order_bound.py) projects the whole frontal interval into the profile, as above. '
         'For the upper bound it intersects the [epipolar strips](gauge.py) of the other silhouettes. '
         'Each strip includes two half pixel diagonals and an antialiasing pixel. It admits the empty space between disconnected pieces. '
         'Clipped strips, already impossible intersections and missing lower bounds are separate. A test ray is counted once even when many frontal rays conflict.','',
         'The inset test uses frontal and profile pixels farther than one physical tolerance from the valid border and above the same 1.7-span cut as calibration. '
         'The entire projected profile strip must also meet that restriction. The two middle columns compare constraints from the main front and rear outlines alone, '
         'then add the four horizontal obliques. The full column removes the inset and row cut. All ratios are conflicts over tested profile-tip rays. '
         'The last two columns describe the largest inset conflict after adding obliques.'])
    data,rows = [],[]
    for (name,kind),r in results.items():
        assert r['reference']==cases[name,kind]['evidence'] and r['calibration']==cases[name,kind]['calibration']
        for side,methods in r['profiles'].items():
            groups = {k:v['regions']['tip'] for k,v in methods.items()}
            p = groups['ring']['witness']
            def ratio(label):
                row = groups[label]
                return f"{row['conflicts']:,} / {row['tested']:,}"
            rows.append([name.title(),f'[{kind}]({name}/{kind}-order.json)',side,
                         *[ratio(k) for k in ('main','ring','full')],title(kind,p['limitingPeer']),num(p['marginMm'])])
            for mode,test in methods.items():
                for feature,item in {'all':test['all'],**test['regions']}.items():
                    assert item['valid']==sum(item[k] for k in ('tested','clipped','noLowerBound','empty'))
                    if item['conflicts']:
                        pair = item['witness']
                        assert pair['maximumCode']<=pair['profileCode']
                        assert pair['frontLowerMm']>pair['upperMm']
                        assert np.isclose(pair['marginMm'],pair['frontLowerMm']-pair['upperMm'])
                    data.append([name,kind,side,mode,feature,test['frontValid'],test['frontSelected'],
                                 test['frontWithCompleteStrip'],test['profileValid'],
                                 *[item.get(k) for k in ('valid','clipped','empty','noLowerBound','tested','conflicts','minMm','medianMm','maxMm')]])
    table(lines,['Person','Maps','Side','Main inset','Ring inset','Full ring','Limiting outline','Gap mm'],rows,3)
    csv_file(HERE/'order.csv',['name','maps','profile','set','region','frontValid','frontSelected','frontWithProfile',
             'profileValid','selected','clipped','empty','noLowerBound','tested','conflicts','minMm','medianMm','maxMm'],data)
    lines.extend(['These oblique silhouettes add information about a failure that the front and back outlines alone miss. '
                  'The [region ledger](order.csv) gives counts and exclusions for every window. The full test is particularly sensitive to neck termination. '
                  'An inconsistency can also result from a bad frontal depth, a pose error, a displaced outline or a change of identity. '
                  'The result rules out changing only the profile conversion under the stated assumptions. It gives no licence to omit a difficult pixel.','',
                  'On a [known ellipsoid](control/order.json) the method gives zero conflicts on the original depths and on an order-preserving nonlinear conversion. '
                  'Reversing the code order gives 30,037 conflicts on the left and 30,032 on the right. '
                  'The [replay](checks/order.txt) repeats all four comparisons and verifies their hashes.',''])


def run():
    lines = ['# Why the side and front depth maps disagree','',
             '[Study](README.md) · [Profiles](profiles.md) · [Native support](peers.md) · [All pairs and regions](bounds.csv)','',
             'The left profile puts the visible side of Orla’s nose well out over the cheek in the frontal camera. '
             'Even allowing both maps their full depth tolerance, the estimated point would have to be in front of the front surface. '
             'This is a test of the measured maps and frozen camera calibration. It makes no assumption that the fitted shape is accurate.','',
             '![Smallest positive gaps on the left and right of Orla’s original turnaround](orla/saved-bounds.jpg)','',
             '## A single ray','']
    cases = {(n,k):read(HERE/n/(k+'-bounds.json')) for n in ('orla','arun') for k in ('saved','direct')}
    case = cases['orla','saved']
    left = case['pairs']['left']['atlasFront']
    p = left['witness']['tip']
    j,i,r,b = p['peerRectInclusive']
    u,v = p['pixel']
    a,d = p['endpoints']
    limit = case['toleranceMm']
    lines.extend([f'Take **({u}, {v})** in the native left depth crop. Its calibrated depth is {p["z"]:.3f} mm. '
                  f'Move it ±{limit:.3f} mm along that ray. In the front image the segment runs from '
                  f'({a[0]:.2f}, {a[1]:.2f}) to ({d[0]:.2f}, {d[1]:.2f}). Its depth in the front camera is at least {p["lowestProjectionMm"]:.3f} mm. '
                  'Larger values are nearer.','',
                  f'The enclosing rectangle covers columns {j}–{r} and rows {i}–{b} including both ends. '
                  f'All {(r-j+1)*(b-i+1)} pixels have valid depth. The nearest of them measures {p["peakZ"]:.3f} mm. '
                  f'Even giving it another {limit:.3f} mm towards the viewer only reaches {p["highestOccluderMm"]:.3f} mm. '
                  f'The remaining gap is **{p["gapMm"]:.2f} mm**. This is the smallest positive gap in this window.','',
                  'The rectangle contains the four surrounding pixel centres for every position on the segment. '
                  'The argument assumes a resolved first surface between samples. A convex interpolation of the permitted depths satisfies it. '
                  'A hidden spike between pixel centres could evade it. The result also depends on the rigid poses and per-image affine range conversions. '
                  'It identifies a conflict under those assumptions. It cannot say which measurement or calibration is wrong.','',
                  '## Same test on both people','',
                  'The tip, bridge and wings use the same fixed visible windows as the scorecards. '
                  'They include some adjacent surface. A pixel with missing or cropped peer evidence stays unknown. '
                  'Counts in the table compare each side with the sheet front. The distances describe the positive gaps only.'])
    tips,others,overall,rows = [],[],[],[]
    design = read(HERE/'frozen.json')['design']['sources']
    for (name,kind),case in cases.items():
        ref = design[name][kind]
        assert case['calibration']==ref['calibration'] and case['evidence']==ref['native']
        f = 'atlasFront' if kind=='saved' else 'front'
        plate = f'[{kind}]({name}/{kind}-bounds.jpg)'
        raw = f'[{kind}]({name}/{kind}-bounds.json)'
        for source,pairs in case['pairs'].items():
            for peer,card in pairs.items():
                for feature,r in {'all':card['all'],**card['regions']}.items():
                    assert r['valid']==r['tested']+r['unknown'] and r['challenged']<=r['tested']
                    for model,data in r['models'].items():
                        assert sum(data.values())==r['challenged']
                        rows.append([name,kind,source,peer,feature,r['valid'],r['tested'],r['unknown'],r['challenged'],
                                     r.get('patches',{}).get('largest',0),*[r.get(k) for k in ('minMm','medianMm','maxMm')],
                                     model,*[data[k] for k in OUTCOMES]])
                if source in ('left','right') and peer==f:
                    regions = card['regions']
                    tip = regions['tip']
                    def ratio(key):
                        r = regions[key]
                        return f"{r['challenged']:,} / {r['valid']:,}"
                    tips.append([name.title(),plate,title(kind,source),ratio('tip'),tip['unknown'],
                                 f"{tip['patches']['largest']:,}",num(tip['minMm']),num(tip['medianMm'])])
                    others.append([name.title(),raw,title(kind,source),*[ratio(k) for k in ('bridge','wings','nostrils','lips')]])
        for m in case['models']:
            def total(key):
                return sum(c['all']['models'][m][key] for views in case['pairs'].values() for c in views.values())
            totals = [total(k) for k in OUTCOMES]
            overall.append([name.title(),kind,m,f'{sum(totals):,}',*[f'{x:,}' for x in totals]])
    table(lines,['Person','Maps','Profile','Tip conflicts / valid','Unknown','Largest patch','Min mm','Median mm'],tips,3)
    table(lines,['Person','Data','Profile','Bridge','Wings','Nostrils','Lips'],others,3)
    lines.extend(['Against the extra close portrait on the saved sets, all 31,293 Orla and 13,945 Arun profile-tip samples also give a positive gap. '
                  'The grouped counts below span all tested directions and features, including the back. '
                  'No evidence is removed, adjusted or rescaled for scoring.','',
                  '![Smallest positive gaps on Arun’s new approved maps](arun/direct-bounds.jpg)','',
                  '## Check against the mesh','',
                  'For each positive gap, check the exported depth on that source ray. If it passes, project the actual hit into the other camera and test its four surrounding pixels. '
                  'Count a missed hit first, then an out-of-tolerance hit. Joint success would be a counterexample on the sampled grid. '
                  'These are **directed pairs**, so the same source may appear against multiple targets. '
                  'The close portrait contributes four additional directed comparisons where available. Overlapping feature windows do not enter these totals.'])
    table(lines,['Person','Maps','GLB','Conflicts','Source miss','Source error','Peer miss','Peer error','Both pass'],overall,3)
    lines.extend(['The two models are the checked ten-view result and its [directional refinement](directional.md). '
                  'Every challenged tip pixel on the sheet comparison is a covered source error on both exports. '
                  'The other view can be behind an observed surface without contradicting it. Zero or negative gaps therefore remain inconclusive.','',
                  '## Calculation','',
                  'The [implementation](ray_bounds.py) converts a row vector of two pixel coordinates and one calibrated depth to the other camera using the stored matrix and offset. '
                  'If the projection at the source estimate is (u, v, q) and changing the depth by one unit adds (a, b, c), the integer search radii about the rounded centre are '
                  'ceil(T |a| + 1.5) and ceil(T |b| + 1.5). The margin includes half a pixel of rounding and one pixel for the bracketing neighbours. '
                  'The conservative gap is q − T |c| − max(peer depth) − T. A positive result is required. '
                  'The [full replay](try_bounds.py) verifies both renders, masks and affine transforms. '
                  'The [log](checks/bounds.txt) reports the tested, challenged and unknown counts in that order, then joint success for each export. '
                  'The [tests](../../tests/test_depth_study.py) include a rotated interval where a valid occluder is found only at the opposite end of the segment.',''])
    csv_file(HERE/'bounds.csv',['person','source_set','view','peer','region','valid','tested','unknown','challenged',
             'largest','min_mm','median_mm','max_mm','export',*OUTCOMES],rows)
    ordering(lines,cases)
    (HERE/'bounds.md').write_text('\n'.join(lines))
    print(len(cases),'sets',len(rows),'paired records',len(tips),'profile windows')


if __name__=='__main__':
    run()
