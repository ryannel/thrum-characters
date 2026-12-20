"""One interval, one known occlusion and two real-input comparisons."""
from collections import Counter
from common import np,HERE,ROOT,CACHE,read,sha
from report import num,table,csv_file,scores,order,title
from compare import check_export
from clay.score import certify
from isolated import location

KEYS=('front','left','rear','right','held')
BANDS=('depth','local','fine')
MEASURE=('valid','agreeing','missing','within','median','p95','coveredP95','coverage')
MODES={'crossings':'Slope filter','fractional':'Fractional edge'}


def controls(lines):
    values=[]
    base=read(HERE/'control/scanline.json')
    assert base['identical'] and base['program']==sha(HERE/'subpixel_transfer.py')
    assert base['module']==sha(ROOT/'pipeline/depth/scanline.py')
    record=[('Range only','bounded'),('Interior point, whole pixel','crossings-old-control'),
          ('Also suppress continuous slopes','crossings'),('Interior point, fraction','crossings-interior-control'),
          ('Projected edge, whole pixel','crossings-integer-control'),
          ('Projected edge, fraction','scanline')]
    for name,file in record:
        row=read(HERE/'control'/(file+'.json'))
        assert row['unchanged']==0. and row['precision']==base['precision'] and row['start']==base['start']
        stats=[]
        for k in KEYS:
            d=row['exported'][k]['depth']
            assert d['valid']==base['start'][k]['depth']['valid']
            assert d['tolerance']==base['start'][k]['depth']['tolerance']
            stats.append(d['valid']-d['agreeing'])
        values.append([f'[{name}](control/{file}.json)',*stats])
    lines.extend(['## A clean failure with two folds in one pixel','',
          'Use the [2,756-control MakeHuman head](controls.md) with the original free-cage basis and the same bounded range solver. '
          'The calibrated range-only test already passes. Now add the internal visibility equations used by the photographic fit. '
          'Start each trial from the same unaltered control mesh. The fifth camera remains withheld. The numbers below count failures after GLB export.'])
    table(lines,['Lateral equation','Front','Left','Back','Right','Held'],values)
    lines.extend(['','All six fixed-point checks return exactly zero movement. '
        'Every variant that changes the equation for a genuine edge passes 527,697 main and 132,366 withheld samples. '
        'Changing either the distance or the vertices is sufficient on this input. The first silhouette alone cannot be credited for the recovery. '
        'The [shared calculation](../../pipeline/depth/scanline.py) and the [separate projected-edge calculation](subpixel_steps.py) '
        'give identical GLB bytes. Tests use the same [measured precision](control/free-precision.json).','',
        '![The first-hit triangle changes between two nearby folds](control/scan-witness.jpg)','',
        'The largest error in the slope-filtered, whole-pixel trial occurs at front pixel (132, 280). '
        'The two scans see a first fold 0.004064 and 0.016887 pixel away. In the fitted image the next fold is also short of the target. '
        'A thin exposed triangle lies between them. The known image sees that triangle at +6.40473 mm. The trial sees the deeper sheet at −6.30389 mm. '
        'The corrected export sees the original triangle at +6.40448 mm. '
        'The plotted interval is measured independently by intersecting the segment with every projected triangle and resolving all depth-order changes. '
        'In the correct surface the first fold still lies just to the right of the centre. It is the exposed interval between folds that covers the pixel.','',
        'The [small case](control/scan-witness.json) stores at most 74 faces per mesh, the camera, three-by-three first hits and all visible intervals. '
        'The [regression](../../tests/test_depth_crossings.py) rerenders the pixels from those triangles alone and checks the edge derivative, two size scales, real occluders and a steep slope.','',
        '[Original failure](checks/crossing-integer.txt) · [Separate factors](checks/subpixel-ablation.txt) · [Prototype](checks/subpixel-control.txt) · [Shared replay](checks/subpixel-transfer.txt) · [Nine pixels](checks/subpixel-witness.txt) · [Tests](checks/crossing-tests.txt)',''])


def sources(lines):
    d=read(HERE/'orla/saved-crossings.json')
    assert d['walk']==sha(HERE/'crossings.py') and d['code']==sha(HERE/'crossing_terms.py')
    assert d['unchangedExport']==sha(check_export('orla','ten'))
    counts=Counter()
    for step in d['steps']:
        for view in step['active'].values():
            counts.update(view)
    segments=read(HERE/'orla/segments.json')
    assert segments['source']==sha(HERE/'orla/saved-crossings.json')
    assert all(x['shared'] and x['maxJump']<1.e-8 for x in segments['samples'])
    delta=[x['sites']['temple']['difference'] for x in d['steps'] if 'sites' in x]
    peak=max(abs(r[2]-.5*(r[0]+r[4])) for r in delta)
    lines.extend(['## How many photo constraints were on continuous slopes?','',
      f"On Orla’s saved sheet, {counts['continuous']:,} of {sum(counts.values()):,} positive-weight internal rows during the original nine updates follow a continuous sheet. "
      f"{counts['turn']:,} encounter a fold and one reaches a different visible sheet. "
      'The [trace](orla/saved-crossings.json) uses the source grid for each update, including the packed contour grid during fine fitting. '
      f"Removing the continuous rows from both sides of each original linear system changes the predicted temple height by at most {peak:.5f} mm in any step. "
      'The [independent segment envelopes](orla/segments.json) check the most influential rejected row for each of the three probes on six updates. '
      'All 18 walks have connected first hits, including repeated examples. '
      'For example, one proposed eight-pixel switch in the sheet front goes from (151, 265) to (150, 265) along three touching triangles. '
      'Its 4.43 mm depth change across one detector interval contains no discontinuity.','',
      'The complete fit removing continuous rows changes the height from 2.3894 to 2.3883 mm. The fractional-edge trial leaves 2.3877 mm. '
      'The [force breakdown](leverage.md) shows that the external silhouette and direct range terms dominate there. '
      'The original scan traces and the second calculation now reproduce the same GLB and the same contribution for each view.','',
      '[Intercepted blocks](checks/crossings-orla.txt) · [Independent envelopes](checks/segments.txt) · [Probe data](orla/saved-leverage.json)',''])


def photos(lines):
    points,regions,hold,files=[],[],[],[]
    lines.extend(['## Transfer to the four real inputs','',
      'The slope filter suppresses only continuous paths. The fractional update uses the projected edge and its minimum detector movement. '
      'Each trial starts at the same registration as the checked ten-view baseline. The rest of the original recipe is held constant. '
      'Coverage counts cover all 42 input cameras. The close portrait on replacement sheets remains held out. '
      'Changes are percentage points relative to the original checked ten-view fit on the same input.'])
    for variant,caption in MODES.items():
        total=Counter()
        changes=[]
        losses=[]
        for n in ('orla','arun'):
            for kind,parent in (('saved','ten-checked'),('direct','direct-checked')):
                name=n.title()+(' saved' if kind=='saved' else ' replacement')
                path=HERE/n/variant/(kind+'.json')
                row=read(path)
                baseline=scores(n,kind,parent)
                data=read(path.with_name(kind+'-scores.json'))
                assert data['fit']==sha(path) and data['parent']==row['parent']==sha(check_export(n,parent))
                assert data['glb']==row['checked']['sha256']==sha(location(n,kind,variant).with_name('checked')/'clay.glb')
                assert row['sweep']['passed'] and row['sweep']['glb']==data['glb']
                assert data['acceptance']==certify(data['views'])
                assert not data['published'] and not data['acceptance']['complete']
                ref=read(HERE/n/'fits'/(parent+'.json'))['sections']['GLB']
                assert [z for z in ref if z['below']==19][0]['width']==[z for z in row['sections'] if z['below']==19][0]['width']
                profile='connected' if variant=='crossings' else variant
                first=read(HERE/n/(kind+'-outlines.json'))['methods'][parent]['views']
                second=data['outline']['methods'][profile]['views']
                for side in ('left','right'):
                    assert first[side]['profile']['line19']['forwardMm']==second[side]['profile']['line19']['forwardMm']
                prefix=n+'/'+variant+'/'+kind
                files.append([caption,name,'[Fit and motion]('+prefix+'.json)','[Views and patches]('+prefix+'-scores.json)'])
                if kind=='direct':
                    prior=scores(n,'saved',parent)['front']
                    after=data['held']['front']
                    hold.append([caption,name,*[num(100*(after[z]['within']-prior[z]['within']),4) for z in BANDS]])
                for i,key in enumerate(order(kind)):
                    a,b=baseline[key],data['views'][key]
                    delta=data['changes'][key]
                    assert delta['gained']-delta['lost']==a['depth']['missing']-b['depth']['missing']
                    total.update({k:delta[k] for k in ('lost','gained')})
                    if i<4:
                        total.update({k:int(delta[k]>0) for k in BANDS})
                        changes.append([name,title(kind,key),*[f'{delta[k]*100:+.3f}' for k in BANDS],delta['lost'],delta['gained']])
                    for band in BANDS:
                        assert a[band]['valid']==b[band]['valid'] and a[band]['tolerance']==b[band]['tolerance']
                        assert np.isclose(b[band]['within']-a[band]['within'],delta[band],rtol=0.,atol=1.e-13)
                        points.append([n,kind,variant,key,band,delta['lost'],delta['gained'],
                                  *[q[band][r] for q in (a,b) for r in MEASURE]])
                        for region,old in a['regions'].items():
                            new=b['regions'][region]
                            assert old['interior']==new['interior']
                            if not old['interior']:
                                continue
                            assert old['mask']==new['mask'] and old['sourceMissing']==new['sourceMissing']
                            assert old[band]['valid']==new[band]['valid']
                            diff=new[band]['within']-old[band]['within']
                            regions.append([n,kind,variant,key,band,region,new['sourceMissing'],
                                       *[q[band][r] for q in (old,new) for r in MEASURE]])
                            if i<4:
                                losses.append((diff,name,title(kind,key),region,band,new[band]['valid']))
        lines.extend(['','### '+caption,'',
              f"Depth improves in {total['depth']} of 16 main views, local relief in {total['local']} and fine relief in {total['fine']}. "
              f"The exports gain {total['gained']:,} measured hits and lose {total['lost']:,}."])
        table(lines,['Set','View','Depth','Local','Fine','Lost','Gained'],changes,2)
        lines.append('Largest regional regressions across the three bands and four main cameras, with denominators including missing source samples.')
        table(lines,['Input','View','Region','Band','Pixels','Change, pp'],
            [[label,key,region,band,f'{value:,}',num(100*change,3)] for change,label,key,region,band,value in sorted(losses)[:4]],4)
    lines.extend(['','### Change on the unused close portrait',''])
    table(lines,['Trial','Input','Depth','Local','Fine'],hold,2)
    lines.extend(['','### Geometry and measurements','',
        'Neither change alters a bridge width at the original 0.2 mm sampling interval or a forward profile offset at the original 19 mm row on any of the four sets. '
        'The whole-camera and regional numbers differ. The projected-edge calculation is available in the shared core for calibrated inputs. The ordinary photographic fit retains its original settings.'])
    table(lines,['Trial','Set','Geometry','Measurement'],files,4)
    header=['person','observations','variant','camera','band']
    both=[p+k for p in ('before_','after_') for k in MEASURE]
    csv_file(HERE/'crossings.csv',header+['lost','gained']+both,points)
    csv_file(HERE/'crossings-regions.csv',header+['region','sourceMissing']+both,regions)
    print('Checks',len(points),'bands',len(regions),'regions with bands',len(files),'real fits')


def main():
    lines=['# Measuring an occlusion between pixel centres','',
         '[Study](README.md) · [Initial plan](crossings-protocol.md) · [Original update](leverage.md) · [Full views](crossings.csv) · [All regions](crossings-regions.csv)','',
         'In a clean scene, adding the original lateral visibility term makes 395 main-camera pixels fail the measured precision. '
         'Using the actual projected edge and its fractional motion restores every pixel. The same change has mixed results on the real inputs.','',
         'The [new calculation](../../pipeline/depth/scanline.py) starts at the nearer sample. It walks projected triangles in order to the adjacent detector centre. '
         'A continuous path ending on the observed face needs only the ordinary depth term. At a fold or open boundary, solve for screen motion of the two vertices of the last forward edge. '
         'For a boundary 0.4 pixels between samples, extending it to the next centre takes 0.6 pixels, while retracting to the previous one takes 0.4. '
         'The original method applies a whole step to the triangle at the nearer sample. Ambiguous paths and vertex ties get no extra equation in the new method. '
         'In all cases the original source depths and all acceptance denominators remain intact.','']
    controls(lines)
    sources(lines)
    photos(lines)
    lines.extend(['','[Slope filter on Orla](checks/crossing-fit-orla.txt) · [Transfer](checks/crossing-transfer.txt) · [Fractional fit on Orla](checks/fractional-orla.txt) · [Transfer](checks/fractional-transfer.txt) · [Validation](checks/glb-scanline.txt) · [Native checks](checks/rendered-edges.txt)',''])
    (HERE/'crossings.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
