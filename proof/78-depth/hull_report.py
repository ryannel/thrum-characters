"""Paired outline trial, its controls and the matched parent comparisons."""
from common import HERE,read,sha,np
from chord_report import cases,csvs,transfer
from report import num,title,table
from hull_fit import SEAL

TRIALS = ('All outside','Graded plus restraint','All plus restraint','Paired outside',
          'Paired plus restraint','Coupled','Coupled after correction',
          'Shorter prior, graded','Shorter prior, graded, votes')


def pilots(lines):
    avg = read(HERE/'correlation.json')
    trial = read(HERE/'orla/hull-trials.json')
    assert trial['policy']==sha(SEAL)
    assert avg['tolerances']==sha(HERE/'tolerances.json')
    assert read(SEAL)['design']['repeat']==sha(HERE/'correlation.json')
    rows = []
    for i,desc in enumerate(TRIALS):
        row = trial['models'][str(i)]
        assert not any(row['history'][-1]['lost'].values())
        v = row['views']
        rows.append([i,desc,num(row['section'][2],1),
                     *[num(v[k]['line19']) for k in ('left','right')],
                     *[f"{v[k]['depth']:+.3f}" for k in ('atlasFront','left','rear','right','front')]])
    lines += ['## How two outlines constrain a displacement','',
      'The [paired constraint](../../pipeline/depth/silhouette.py) uses the four main source masks. '
      'Pair reciprocal nearest opposite axes more than 90° apart. For each vertex, measure the exterior distance '
      'to the eroded silhouette in each camera. Allow for the erosion and pixel footprint before testing a gap. '
      'Only request motion if both gaps exceed the original absolute depth tolerance. '
      'Both image gradients enter a single 3D solve, weighted by area, input confidence and pixel pitch. '
      'A cropped field supplies no evidence outside its frame. Neither the tip nor the measured row enters this calculation.','',
      'For the spatial prior, measure changes in the difference between the two [repeated depths](correlation.json) '
      'at horizontal and vertical separations in each camera. Sample centres about one hundredth of a pupil span '
      'apart and keep native spacing for neighbours. Take the first sampled distance where the median absolute '
      'change reaches the median absolute deviation of the difference field. '
      f"{avg['crossings']} of ten views cross within one span. The underside is right-censored. Both middle "
      f"ranks are known, giving {avg['lengthMm']:.3f} mm, or {avg['lengthMm']/avg['span']:.4f} spans. "
      'This estimates a length for smoothing the broad displacement. It does not change any score tolerance.','',
      '### Pilot choices on Orla’s saved sheet','',
      'All changes below are in percentage points relative to the checked ten-view export. Width and offsets are '
      'model mm at the original 19 mm section and two fixed profile rows. Positive offsets extend too far forward. '
      'The pilots use restored full-resolution skin positions and the parent eye surfaces. '
      'Only trial 6 was carried through export and transferred. Its stored skin positions match its pilot exactly.']
    table(lines,['Trial','Constraint','Width','Left mm','Right mm','Front Δ','Left Δ','Back Δ','Right Δ','Portrait Δ'],rows,2)
    lines += ['Trials 0 and 2 use any exterior excess. Trial 0 permits up to six steps with backtracking. '
      'Trial 1 requests a graded change for a single violation above tolerance. Trials 3 and 4 require the pair. '
      'Trials 1, 2 and 4 also restrain motion near accurate source depths. Trials 5–8 include the full coupled '
      'range, relief and normal equations with a soft reserve on earlier inliers. Trials 0–5 start on the checked '
      'surface. Trials 6–8 start on the [coverage correction](retention.md). For trials 7–8 the distance prior is '
      f"{avg['lengthMm']/trial['half']:.2f} mm, from the planar half-correlation calculation. They grade the "
      'excess by 1 − (tolerance / smaller gap)². Trial 8 also uses the [native votes](peers.md).','',
      'I selected trial 6 for its reduction in forward projection while retaining the smaller frontal width and '
      'improving both profiles and the back on depth. The sheet front and separate close-camera score '
      'on that same supplemented fit fell. Trial 0 pushed the profile farther back at a much larger cost to rear depth. '
      'This is an exploratory choice. Both identities had already been studied.','',
      '[Distance log](checks/correlation.txt) · [First pilots](checks/hull-pilots.txt) · '
      '[Replayed pilots](checks/hull-trials.txt) · [Measurements](orla/hull-trials.json) · [Design](hull-design.json)','']


def clean(lines,validated):
    test = read(HERE/'control/hull.json')
    assert test['precision']==sha(HERE/'control/hull-precision.json')
    assert test['policy']==sha(SEAL) and test['sha256'] in validated
    assert test['correctFirstMotion']==test['unchanged']==0
    assert not any(test['coverage'][-1]['lost'].values())
    rows = []
    for k,item in test['exported'].items():
        out = item['depth']
        assert out['valid']==out['agreeing']
        rows.append([k,test['first'].get(k,{}).get('active','held'),
                     *[f"{a[k]['depth']['agreeing']:,}" for a in (test['start'],test['afterOne'])],
                     f"{out['agreeing']:,}",f"{out['valid']:,}",num(out['worstObserved'],7),num(out['tolerance'],7)])
    lines += ['## Can the same outline equations displace a correct surface?','',
      'On the [500-control problem](control/hull.json) a single deliberately cropped mask contributes no paired '
      'constraints to the true geometry. The inflated start violates both pairs. The first update includes the '
      'broad prior. Bounded iterations then use the coupled equations and the current iterate as the inlier '
      'reference. They retain the paired constraint, release the broad prior and use only the four main cameras. '
      'The final comparison reloads the actual exported GLB against [premeasured precision](control/hull-precision.json).']
    table(lines,['Camera','Active sites','Initial pass','One step','Export pass','Measured','Worst mm','Limit mm'],rows)
    lines += [f"The raw linear system returned {test['tangentRoundoffMm']:.3g} mm on the correct input from "
      f"tangent roundoff. Even after storage a coordinate near zero changed by {test['storedRoundoffMm']:.3g} mm. "
      'The bounded solver rejected the change. The true shape moved by exactly zero in both stages. '
      'The real photographs use one linear proposal with the coverage and contact checks. They do not receive '
      'the clean problem’s iterative recovery or its known deformation basis.','',
      '[Initial assertion](checks/hull-control-float.txt) · [After storage](checks/hull-control-stored.txt) · '
      '[Bounded result](checks/hull-control.txt) · [Control program](hull_control.py)','']


def edits(lines,runs,validated):
    rows = []
    additional = 0
    for run in runs:
        n,k = run['name'],run['kind']
        path = HERE/n/'intervention'
        before = path/(k+'-reserve.json')
        a = read(before)
        b = read(path/(k+'-hull.json'))
        test = read(HERE/n/'hull'/(k+'.json'))
        assert b['edit']==a['edit'] and b['source']==sha(before)
        assert b['program']==sha(HERE/'hull_response.py') and b['policy']==sha(SEAL)
        assert b['measurement']['base']==test['glb'] and a['measurement']['base']==test['intermediate']
        assert all(r['measurement'][z] in validated for r in (a,b) for z in ('base','edited'))
        assert all(row['lost']==0 for row in test['additional'].values())
        additional += sum(row['gained'] for row in test['additional'].values())
        for key in ('front','atlasFront') if k=='saved' else ('front',):
            x,y = [r['measurement'][key] for r in (a,b)]
            rows.append([f'[{n.title()}]({n}/intervention/{k}-hull.json)',k,title(k,key),
                *[num(r[j]['coefficient'],3) for j in ('raised','recessed') for r in (x,y)],
                *[num(y[j]['outputCoreMm'],3) for j in ('raised','recessed')]])
    lines += ['## Controlled feature recovery','',
      'The [same depth-only edits](response.md) pass through both fits. A coefficient of one reproduces the '
      'specified variation. The last two columns give the resulting median change in the core after the extra '
      'outline step. The portrait is an input on the saved fits and held out on the replacement fits.']
    table(lines,['Person','Sheet','View','Raised before','Raised after','Recess before','Recess after',
                 'Raised mm','Recess mm'],rows,3)
    lines += [f'The outline step restores {additional:,} more measured intersections than the coverage correction '
      'without dropping a previously covered pixel. The response remains partial. '
      'A retained intersection can still give the wrong range.','',
      '[Orla edit output](checks/hull-edits-orla.txt) · [Arun edit output](checks/hull-edits-arun.txt) · '
      '[Validation](checks/revalidation.txt)','']


def main():
    validated = set(read(HERE/'checks/validated-exports.json').values())
    runs = list(cases('hull'))
    csvs(runs,'hull','hull')
    lines = ['# Constraining the shape with opposing outlines','',
      '[Study](README.md) · [All cameras](hull.csv) · [Regions](hull-regions.csv) · [Gains and losses](transitions.md) · [Replay](reproduction.md)','',
      'The saved Orla fit still projects too far forward even when its frontal section narrows. '
      'A broad correction using both silhouettes cuts the two offsets from 5.08 and 4.84 mm to 2.70 and 2.57 mm. '
      'The width stays 20.2 mm. The resulting tip is too far back for many frontal depths. '
      'The replacement sheet also loses 4.80 percentage points across the back relative to its checked parent. '
      'This experiment stays separate from the ordinary command.','',
      '![Matched profiles through the opposing-outline experiment](orla/saved-opposed.jpg)','',
      '[Orla replacement](orla/direct-opposed.jpg) · [Arun saved](arun/saved-opposed.jpg) · '
      '[Arun replacement](arun/direct-opposed.jpg) · [View in 3D](http://127.0.0.1:5202/?person=orla&build=ten-hull&view=left)','']
    pilots(lines)
    clean(lines,validated)
    edits(lines,runs,validated)
    transfer(lines,runs,'hull')
    lines += ['## Reading the result','',
      'The checked parent in the transfer tables is the original ten-view fit after fixing the eye inserts. '
      'The [change maps](transitions.md) isolate the final step from its immediate precursor, the coverage '
      'correction. The original, separately calibrated portrait is used for testing the replacement inputs. '
      'It is also part of the supplemented saved inputs. All real versions fail the independent camera tests.','',
      '[Fit log](checks/hull.txt) · [Peer groups](checks/hull-groups.txt) · [Rig and camera replay](checks/rendered.txt)','']
    (HERE/'hull.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
