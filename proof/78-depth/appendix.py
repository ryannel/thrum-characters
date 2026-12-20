"""Paired experiments after the primary evaluation. Recreate tables from the original observations."""
from common import HERE,ROOT,CACHE,read,sha,np
from report import table,csv_file,scores,num,title
from experiment import SOURCES,FREEZE,verify
from clay.observations import DENSE
from clay.score import certify
from compare import check_export

MAIN = ('front','left','rear','right')


def percent(v):
    return num(v*100,2)


def assignment(name,tag,text):
    return '['+text+']('+name+'/'+tag+'.json)'


def measures(q):
    return [num(q['depth']['median']),num(q['depth']['p95']),
            *[percent(q[p]['within']) for p in ('depth','local','fine')],
            percent(q['depth']['coverage']),num(q['normalDegrees']['median'])]


def normal(lines):
    lines.extend(['## Which improvements come from the normal prompt?','',
      'The first experiment changed the sheet and both maps together. The [paired follow-up](normal-protocol.md) held the colour and depth images, axes, cameras, signs, calibration scaffold and solver fixed. One earlier-prompt normal map per approved replacement sheet isolates the change after registration. Both plates passed the colour review. The experiment retains all eligible grid locations common to the two tests, including any unresolved in either one. A patch must pass forward and reverse correlation and a 2 px cycle check before its offset counts.',
      '',
      'Within 1 and within 2 count measured offsets in native pixels. The three columns on the right are medians of cell statistics for normal silhouette IoU, symmetric rim P95 and normal error against the depth slope at 0.4 mm.'])
    rows,frames,checks = [],[],[]
    for name in SOURCES:
        root = HERE/name/'normal-control'
        study = read(root/'paired.json')
        assert study['protocol']==sha(HERE/'normal-protocol.md')
        assert study['source']==sha(root.parent/'direct-fields.json') and study['control']==sha(root/'fields.json')
        q = study['views']
        for field in ('colourNormal','depthNormal'):
            for tag,path in [('earlier',root/'fields.json'),('current',root.parent/'direct-fields.json')]:
                source = read(path)['views']
                get = lambda key:sum(v[field][tag][key] for v in q.values())
                med = lambda fn:float(np.median([fn(v) for v in source.values()]))
                link = assignment(name,'normal-control/paired',name)
                rows.append([link,'RGB–N' if field=='colourNormal' else 'Z–N',tag,
                    sum(v[field]['tiles'] for v in q.values()),get('resolved'),get('within1'),get('within2'),
                    num(med(lambda r:r['rim']['normal']['iou'])*100),num(med(lambda r:r['rim']['normal']['pixels']['p95'])),
                    num(med(lambda r:r['slope'][0]['degrees']['median']))])
                for k,r in source.items():
                    a = q[k][field]
                    rr = a[tag]
                    frames.append([name,tag,k,field,a['tiles'],rr['resolved'],rr['within1'],rr['within2'],a['paired'],
                        rr['pairedPx']['median'],rr['pairedPx']['p95'],r['normalLength']['median'],
                        r['slope'][0]['degrees']['median'],r['slope'][1]['degrees']['median'],
                        r['rim']['normal']['iou'],r['rim']['normal']['pixels']['p95'],q[k]['bothNormals']['median'],
                        q[k]['bothNormals']['p95']])
        for target in ('direct','saved'):
            keys = MAIN if target=='direct' else ('front',)
            control = read(root/('control-on-'+target+'.json'))
            model = CACHE/name/'normal-control/fit/clay.glb'
            assert control['glb']==sha(model)==read(root/'fit.json')['fit']['sha256']
            assert control['acceptance']==certify(control['views']) and not control['published']
            current = scores(name,target,'direct')
            for k in keys:
                view = title(target,k)
                a = control['views'][k]
                b = current[k]
                assert a['depth']['valid']==b['depth']['valid']
                checks.extend([[name,view,assignment(name,'normal-control/control-on-'+target,'earlier'),*measures(a)],
                               [name,view,assignment(name,'scores/'+target+'/direct','current'),*measures(b)]])
    csv_file(HERE/'normal-pairs.csv',['subject','prompt','key','fields','tiles','resolved','within1','within2',
        'both','pairedMedianPx','pairedP95Px','length','slope04','slope16','IoU','rimP95','normalDifference','normalP95'],frames)
    table(lines,['Person','Pair','Prompt','Tested','Resolved','Within 1','Within 2','IoU %','Rim P95','Slope °'],rows,3)
    lines.extend(['The revised prompt increases small-offset RGB–normal matches on both approved sheets. Range-to-normal evidence is mixed. A higher resolved count can also result from copying texture into the normal field. Read [the per-view counts](normal-pairs.csv) with the angle tests and inspect the shape separately.',
        '','These GLBs use their own normal observations in the fit. Scoring uses the same direct maps for both solutions. The final rows for each person use the separate source portrait depth and normals withheld from both range fits. Front landmarks and the jaw prior still come from the portrait. The common camera scaffold used the current normal map, a potential advantage for that variant.'])
    table(lines,['Person','Camera','Normal','Median','P95','Depth %','Local %','Fine %','Hit %','Angle °'],checks,3)
    lines.extend(['The current normal instructions stay in the ordinary command for their measurable interior alignment. These two pairs provide no basis for claiming that the generator has solved likeness or that correspondence on the face generalises to hidden anatomy.',''])


def interval(lines):
    lines.extend(['## What a repeat can rule out','',
        'Orla’s independent second depth measurement uses the identical submitted image and prompt. Neither the camera nor any source pixel is moved. The two positive affine calibrations are estimated separately on the same scaffold. If the measured values at a pixel differ by more than twice the frozen limit, no one rendered depth can pass both. This is a joint impossibility result. It does not say which observation is right.',
        '','![Two disjoint depth intervals at the same profile position](orla/intervals.jpg)','',
        'A stronger test keeps the first conversion fixed and lets each distinct palette value of the second output map to any one distance. For a group of pixels sharing a repeated code, the original values compatible with that distance must fit in an interval of width four tolerances. The number of pixels outside the most populated such interval is an unavoidable loss. Sum those losses across codes. This lower bound covers every global affine correction to the repeat. It assumes neither monotonicity nor a shape prior. No alternative conversion is used for scoring.'])
    rows,detail = [],[]
    for case,label in [('repeat','Ordinary repeat'),('same','Prompt change on the saved sheet'),('wide-repeat','Expanded repeat')]:
        p = 'orla/'+case+'-intervals.json'
        a = read(HERE/p)
        assert a['comparison']==sha(HERE/'orla'/(case+'-conflicts.json'))
        r = a['totals']
        rows.append(['['+label+']('+p+')',f"{r['total']:,}",f"{r['disjoint']:,}",percent(r['disjoint']/r['total']),
                     f"{r['atLeast']:,}",percent(r['atLeast']/r['total'])])
        for view,item in a['views'].items():
            for region,z in item['regions'].items():
                detail.append([case,view,region,z['count'],z['disjoint'],z['medianMm'],z['signedMm'],z['mask']])
    table(lines,['Comparison','Common','Disjoint','%','Unavoidable','%'],rows)
    csv_file(HERE/'repeated-regions.csv',['comparison','camera','region','common','disjoint','medianDifferenceMm',
                                         'signedSecondMinusFirstMm','mask'],detail)
    lines.extend(['The old-sheet row changes the depth wording as well as the random draw. The other two rows repeat an identical request. A number in [the region ledger](repeated-regions.csv) is an observation statistic on the common support of the two depth maps. The independent sculpt tests use each original valid domain.',
         '','## Could another affine depth scale rescue the silhouettes?','',
         'This [separate diagnostic](gauge.py) projects each measured ray through the two perpendicular main cameras. The pixel moves along an epipolar line as depth changes. In that line’s frame, take the earliest and latest possible overlap with the whole peer silhouette. Allow the intervening empty space too. Include two half pixel diagonals and an antialias pixel. Omit potential neck truncation at a touched frame border. The analysis assumes the complete target lies inside each tested peer strip. Label errors, pose drift or a different neck termination can break that assumption.',
         '',
         'An empty intersection means the two silhouette intervals cannot accommodate that ray at any depth. Remove those rays for the isolated scale experiment. On the remainder solve the smallest possible worst excess over all non-negative slopes and free offsets. A maximum of three active input rays and their dual weights certify a positive bound. A zero result can include the degenerate flat map and is inconclusive. The last column repeats the test inside the depth tolerance’s physical inset and above the same 1.7-span calibration cut. It gives the largest possible slope relative to the original, given the frozen tolerance. No camera, score or mask changes in the main study.'])
    results = []
    for name in SOURCES:
        for target in ('saved','direct','wide'):
            file = target+'-gauge'
            q = read(HERE/name/(file+'.json'))
            for key,row in q['results'].items():
                assert row['total']==row['touchCropped']+row['emptyIntersection']+row['interior']['pixels']
                end = row['upper']['feasibleSlope']
                results.append([name,assignment(name,file,target),title(target,key),row['total'],row['touchCropped'],
                       row['emptyIntersection'],num(row['interior']['radiusMm']),num(row['inset']['radiusMm']),
                       num(row['upper']['radiusMm']),num(end[1]) if end else 'none'])
    table(lines,['Person','Set','View','Rays','At crop','Empty','All mm','Inset mm','Upper mm','Max slope'],results,3)
    lines.extend(['The 17.62 mm inset bound on Orla’s saved left view uses a crown sample and a low neck sample with the same depth code. It disappears when the neck is withheld. The 3.85 mm gap on her profile bridge in the repeat image is a separate, fixed-camera inconsistency. [Clean control, bad label and three-ray example](control/gauge.json).',''])


def palette(lines):
    lines.extend(['## More levels in the depth image','',
        'The [expanded range test](range-protocol.md) keeps the submitted colour sheet, solver, normals, decoder and rigid cameras fixed. Only the depth request and its whole-view conversion change. The display scale expands around a yellow central plane to separate nearby surfaces. Each spacing is the pixel-weighted median of half the distance between a decoded level’s neighbours. A small step does not measure optical resolution. Slope is the median angle between supplied normals and the slopes of the depth field at 0.4 mm.'])
    rows,portrait = [],[]
    for name in SOURCES:
        for target in ('direct','wide'):
            p = target+'-palette'
            fields = read(HERE/name/(target+'-fields.json'))['views']
            data = read(HERE/name/(p+'.json'))['views']
            rows.append([name,assignment(name,p,target),*[num(data[k]['localStepMm'][1],3) for k in MAIN],
                *[num(fields[k]['slope'][0]['degrees']['median'],1) for k in MAIN]])
            q = scores(name,'saved',target)['front']
            portrait.append([name,target,*measures(q)])
    table(lines,['Person','Range','Front mm','Left mm','Back mm','Right mm','Front °','Left °','Back °','Right °'],rows,2)
    lines.extend(['All eight main-camera step sizes and all eight slope discrepancies decrease. The repeat and cross-camera differences go in different directions. The original absolute, local and fine tolerances stay in force throughout. The alternative noise estimates are diagnostic only.'])
    rows = []
    for p,label in [('tolerances','ordinary'),('range-noise','expanded')]:
        q = read(HERE/(p+'.json'))['limits']
        rows.append(['['+label+']('+p+'.json)',*[num(q[k][f],3) for f in ('repeatMedianMm','crossMedianMm')
                                              for k in ('depth','local','fine')]])
    table(lines,['Range','Repeat mm','Local','Fine','Cross mm','Local','Fine'],rows)
    lines.extend(['The two export pairs below are both scored on the same independent portrait camera. Neither fit used the depth or normal measurements of that portrait. Complete reciprocal tests are in the individual result tables.'])
    table(lines,['Person','Range','Median','P95','Depth %','Local %','Fine %','Hit %','Angle °'],portrait,2)
    lines.extend(['The ordinary range remains the default. The expanded mode is available with `--expanded`. Its absolute repeatability is worse and the portrait gains do not transfer. The narrow ridge down the centre of Orla’s forehead is particularly clear in the expanded fit.',
        '','![Orla palette and regularisation follow-up](orla/palette.jpg)','',
        '![Arun palette follow-up](arun/palette.jpg)','',
        '### Why stronger normal constraints were left out','',
        'An additional Orla test derives the normal length in the moment equations from √2 times the single-map range scale divided by the tangent of the median angle between depth slopes and measured normals. The radius is 1.6 mm on the cage and 0.4 mm on the detail grid. This reduces the forehead ridge but sacrifices profile depth. A better-looking forehead alone cannot qualify a replacement. No variant in this table changes the regularisation of the primary comparison.'])
    rows = []
    for target,label in [('saved','ten-checked'),('wide','wide')]:
        base = HERE/'orla'
        stronger = read(base/'strength'/(target+'-scores.json'))
        assert stronger['glb']==read(base/'strength'/(target+'.json'))['checked']['sha256']
        for run,view in [('original',scores('orla',target,label)),
                         (assignment('orla','strength/'+target+'-scores','stronger'),stronger['views'])]:
            keys = ('atlasFront' if target=='saved' else 'front','left','rear','right')
            rows.append([target,run,*[percent(view[k][f]['within']) for f in ('depth','local') for k in keys]])
    table(lines,['Target','Slopes','Front','Left','Back','Right','Front L','Left L','Back L','Right L'],rows,2)
    lines.append('Checked exports are used for both stronger fits and the original saved fit. The original expanded row uses its pre-clearance export. The palette score comparisons above use the pre-clearance versions of both candidates.')


def frontier(lines):
    lines.extend(['','## Regaining a projected surface','',
        'Visibility changes on every iteration. The fixed anatomical prior in the sealed solver has zero support outside the initial projected mesh. Some initially missing triangles grow into view. Their newly visible pixels can influence silhouette constraints but retain zero weight in the dense equations. Other zero weights correspond to real exclusions, such as the lower neck cut. All valid rays remain in the evaluation.',
        '',
        'The columns count native pixels. No prior refers only to zero prior outside the starting projection. Recovered is its subset covered by the final checked GLB. Wrong counts recovered rays beyond the absolute tolerance. The last column counts all missing GLB hits regardless of prior.'])
    rows,detail = [],[]
    for name in SOURCES:
        for kind in ('saved','direct'):
            r = read(HERE/name/(kind+'-frontier.json'))['views']
            keys = ['nativeValid','noWeightOutside','noWeightInitiallyOutsideNowCovered',
                    'noWeightInitiallyOutsideNowWrong','allMissing']
            rows.append([name,assignment(name,kind+'-frontier',kind),
                      *[f"{sum(v[key] for v in r.values()):,}" for key in keys]])
        a = read(HERE/name/'continued/saved.json')
        assert a['extension']==sha(ROOT/'pipeline/depth/frontier.py')
        assert a['parent']==sha(check_export(name,'ten-checked'))
        b = read(HERE/name/'continued/saved-scores.json')
        assert b['glb']==a['checked']['sha256']
        old = scores(name,'saved','ten-checked')
        for k,r in b['views'].items():
            dif = [r['depth']['coverage']-old[k]['depth']['coverage']]
            for field in ('depth','local','fine'):
                assert r[field]['valid']==old[k][field]['valid']
                dif.append(r[field]['within']-old[k][field]['within'])
            detail.append([assignment(name,'continued/saved-scores',name),title('saved',k),a['changed'][k],
                          *[num(d*100,4) for d in dif]])
    table(lines,['Person','Set','Valid','No prior','Recovered','Wrong','All missing'],rows,2)
    lines.extend(['The follow-up extends just the model prior from the nearest boundary before the fit. Depth, normal, mask, calibration, every existing weight on the model and all scoring rules remain identical. The projected pixels gain authority only after a triangle arrives. A [regression test](../../tests/test_depth_fusion.py) exercises a growing patch and a deliberate exclusion. The following differences in percentage points are between checked exports on the original saved data.'])
    table(lines,['Person','View','Restored grid sites','Δ hit','Δ depth','Δ local','Δ fine'],detail,2)
    lines.extend(['The changes have both signs. Restoring newly visible samples alone leaves large residuals and does not consistently improve the four main views. The original comparison retains the frozen prior.',''])


def bands(lines):
    from band_views import MODELS,records
    from trace import profile
    rows = []
    summary = []
    changes = []
    for name in SOURCES:
        for target,method in MODELS.items():
            path,current,_,_ = records(name,method,'bands')
            parent = scores(name,target,method+'-checked')
            root = HERE/name/'bands'
            verified = read(root/(method+'-verified.json'))
            assert current['glb']==verified['glb']==sha(path)
            assert not current['acceptance']['complete']
            gain = sum(x['gained'] for x in verified['coverage'].values())
            lost = sum(x['lost'] for x in verified['coverage'].values())
            assert not lost
            summary.append([assignment(name,'bands/'+method+'-verified',name),target,
                            num(profile(verified['section'])[2],1),gain,lost,
                            sum(o['intersections'] for o in verified['before']['poses']['Rest']),
                            sum(o['intersections'] for o in verified['after']['poses']['Rest']),
                            num(min(o['lowerBoundMm'] for r in verified['after']['poses'].values() for o in r),5)])
            for key,stats in current['views'].items():
                if key not in (*MAIN,'atlasFront','above','below'):
                    continue
                old = parent[key]
                delta = [100*(stats[k]['within']-old[k]['within']) for k in ('depth','local','fine')]
                if key in (('atlasFront' if target=='saved' else 'front'),*MAIN[1:]):
                    changes.append(delta)
                rows.append([assignment(name,'bands/'+method+'-verified-scores',name),target,title(target,key),
                             *[num(v,3) for v in delta],num(stats['depth']['median'],3),num(stats['depth']['p95'],3)])
    changes = np.asarray(changes)
    assert changes.shape==(16,3) and np.all(changes[:,1:]>0)
    lines.extend(['## Correcting relief while preserving coverage','',
        'The [follow-up](bands-design.json) keeps the original scores and exports. The [range correction](../../pipeline/depth/bands.py) differentiates each filtered residual through its normalised Gaussian, including near irregular boundaries. Each contributing neighbour receives its share of the derivative. The three precisions set the relative weights. A separate normal term and the existing rig limits remain. Only the Orla saved case informed development. The [driver](refine.py) and settings were recorded before checking the other three cases.',
        '',
        'Use the packed observations for five small steps. Then test every native camera after float32 rounding. If any formerly covered source sample no longer sees the skin, restore the supporting triangle from the parent and test again. Reject a step with unresolved losses. Verify the complete bust including eyes again after read-back. The counts cover all fitted cameras. Bridge and minimum gap are in model mm. Eye contacts count exterior triangles in the resting pose.'])
    table(lines,['Subject','Set','Bridge','Gained rays','Lost rays','Contacts before','After','Min gap'],summary,2)
    lines.extend(['The [first Arun replacement export](checks/bands-arun-direct.txt) failed exterior eye clearance. The [second check](bands_check.py) moves any penetrating insert back to the existing clearance surface, keeping every skin vertex and rig weight fixed. The two affected inserts receded by 0.077 and 0.085 mm. All four [verified files](checks/glb-bands.txt) passed five swept motion arcs. The viewer calls these candidates **Relief test**.',
        '',
        'The changes below are in percentage points relative to each checked ten-view parent. The last two columns give the resulting absolute errors in mm.'])
    table(lines,['Subject','Set','Camera','Δ depth','Δ local','Δ fine','Median','P95'],rows,3)
    down = int(np.sum(changes[:,0]<0))
    lines.extend([f'Local and fine agreement increased in all 16 main comparisons. The smallest local gain was {changes[:,1].min():.3f} points and the largest was {changes[:,1].max():.3f}. Absolute agreement regressed in {down} of 16, by up to {-changes[:,0].min():.3f} points. The clay differences are small. This remains an experiment. The ordinary command keeps the original checked solution.',''])


def main():
    verify()
    doc = ['# Capture and fitting experiments','',
           '[Study](README.md) · [Orla](orla/README.md) · [Arun](arun/README.md) · [Reproduction](reproduction.md)','',
           'All tables use the original scoring domains and precision. No follow-up result selects a different reference for a candidate. Depth errors are absolute model mm. A missing P95 means more than 5% of the reference samples are missing at that quantile. Percentages retain missing samples as failures.','']
    interval(doc)
    normal(doc)
    palette(doc)
    frontier(doc)
    bands(doc)
    (HERE/'experiments.md').write_text('\n'.join(doc)+'\n')
    print('tables',sum(x.startswith('| ---') for x in doc),'lines',len(doc))


if __name__=='__main__':
    main()

