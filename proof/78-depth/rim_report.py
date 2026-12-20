"""One source-fixed strip test, the original gates and four isolated proposals."""
from collections import Counter
from common import np,HERE,ROOT,read,sha
from report import num,table,csv_file,scores,order,title
from compare import check_export
from clay.score import certify
from isolated import location
from depth.chords import height

BANDS=('depth','local','fine')
MEASURE=('valid','agreeing','missing','within','median','p95','coveredP95','coverage')
AXES=('horizontal','vertical')
MASK=('sourceValid','depthLine','incidenceLine','flatDepth','flatBoth','mask','radius','step')


def measures(d):
    return [d[x] for x in MEASURE]


def read_all():
    changes=[]
    widths=[]
    totals=Counter()
    points=[]
    rods=[]
    regions=[]
    files=[]
    regrets=[]
    held=[]
    for n in ('orla','arun'):
        for kind,method in [('saved','ten-checked'),('direct','direct-checked')]:
            file=HERE/n/'membrane'/(kind+'.json')
            fit=read(file)
            data=read(file.with_stem(kind+'-scores'))
            flat=read(file.with_stem(kind+'-lines'))
            base=scores(n,kind,method)
            label=n.title()+(' saved' if kind=='saved' else ' replacement')
            assert fit['program']==sha(HERE/'isolated.py') and not fit['published']
            assert fit['protocol']==flat['protocol']==sha(HERE/'rim-protocol.md')
            assert all(sha(ROOT/q)==digest for q,digest in fit['dependencies'].items())
            assert data['fit']==sha(file) and data['acceptance']==certify(data['views'])
            assert data['parent']==fit['parent']==sha(check_export(n,method))
            assert data['glb']==sha(location(n,kind,'membrane').with_name('checked')/'clay.glb')
            assert data['glb']==fit['checked']['sha256']==fit['sweep']['glb']==flat['models']['membrane']
            assert fit['sweep']['passed'] and not data['acceptance']['complete']
            assert flat['program']==sha(HERE/'flat_lines.py') and flat['score']==sha(file.with_stem(kind+'-scores'))
            assert flat['evidence']==data['evidence'] and flat['parent']==method
            assert len(fit['steps'])==2
            for stage in fit['steps']:
                assert all(r['energy']==0. for r in stage['iterations'][0].values())
            prior=read(HERE/n/'fits'/(method+'.json'))['sections']['GLB']
            def width(row):
                return next(x['width'] for x in row if x['below']==19)
            view=read(HERE/n/(kind+'-outlines.json'))['methods'][method]['views']
            compare=data['outline']['methods']['membrane']['views']
            widths.append([label,num(width(prior),1),num(width(fit['sections']),1),
                *[num(o[k]['profile']['line19']['forwardMm']) for k in ('left','right') for o in (view,compare)]])
            if kind=='direct':
                first=scores(n,'saved',method)['front']
                after=data['held']['front']
                held.append([label,*[num(100*(after[z]['within']-first[z]['within']),3) for z in BANDS]])
            stem=n+'/membrane/'+kind
            files.append([label,'[Fit and motion]('+stem+'.json)','[Rays]('+stem+'-scores.json)',
                          '[Strips]('+stem+'-lines.json)'])
            for index,key in enumerate(order(kind)):
                a,b=base[key],data['views'][key]
                d=data['changes'][key]
                counts=flat['views'][key]
                assert d['gained']-d['lost']==a['depth']['missing']-b['depth']['missing']
                totals.update({x:d[x] for x in ('gained','lost')})
                for band in BANDS:
                    assert a[band]['valid']==b[band]['valid'] and a[band]['tolerance']==b[band]['tolerance']
                    assert np.isclose(b[band]['within']-a[band]['within'],d[band],rtol=0.,atol=1.e-13)
                    points.append([n,kind,key,band,d['lost'],d['gained'],*measures(a[band]),*measures(b[band])])
                    for region,old in a['regions'].items():
                        new=b['regions'][region]
                        assert old['interior']==new['interior']
                        if not new['interior']:
                            continue
                        assert old['mask']==new['mask'] and old['sourceMissing']==new['sourceMissing']
                        assert old[band]['valid']==new[band]['valid']
                        change=new[band]['within']-old[band]['within']
                        regions.append([n,kind,key,band,region,new['sourceMissing'],*measures(old[band]),*measures(new[band])])
                        if index<4:
                            regrets.append((change,label,title(kind,key),region,band,new[band]['valid']))
                for axis in AXES:
                    summary=counts[axis]
                    fixed=[summary[x] for x in MASK]
                    assert fixed[0]==a['depth']['valid'] and fixed[:5]==sorted(fixed[:5],reverse=True)
                    totals['chords']+=summary['flatBoth']
                    stats=summary['byModel']
                    for m,val in stats.items():
                        assert val['valid']==summary['flatBoth'] and val['tolerance']==a['local']['tolerance']
                        assert val['gained']-val['lost']==val['agreeing']-stats[method]['agreeing']
                        worst=val['worst']
                        assert np.isclose(worst['signed'],-height(np.array(worst['five'],float)))
                        rods.append([n,kind,key,axis,m,*fixed,*measures(val),val['lost'],val['gained'],
                            *[val[p]['largest'] for p in ('near','far','holes')],worst['x'],worst['y'],worst['signed']])
                    d[axis]=stats['membrane']['within']-stats[method]['within']
                if index<4:
                    terms=(*BANDS,*AXES)
                    totals.update({x:int(d[x]>0) for x in terms})
                    changes.append([label,title(kind,key),*[f'{d[x]*100:+.2f}' for x in terms],d['lost'],d['gained']])
    common=['person','observations','camera']
    both=[p+k for p in ('before_','after_') for k in MEASURE]
    csv_file(HERE/'rim.csv',common+['band','lost','gained']+both,points)
    csv_file(HERE/'rim-regions.csv',common+['band','region','sourceMissing']+both,regions)
    csv_file(HERE/'rim-lines.csv',common+['axis','method',*MASK,*MEASURE,'lostFromParent','gainedFromParent',
        'positivePatch','negativePatch','holePatch','worstX','worstY','worstSignedMm'],rods)
    print(len(changes),'main views',len(points),'bands',len(regions),'regions with bands',len(rods),'line measurements',totals)
    return totals,changes,widths,held,sorted(regrets),files


def restoration(lines):
    path=HERE/'orla/membrane/restore.json'
    row=read(path)
    assert row['study']==sha(HERE/'rim_probe.py') and row['support']==sha(HERE/'rim_obstacle.py')
    assert row['source']==sha(check_export('orla','ten-checked')) and row['band']==sha(HERE/'rim_scale.py')
    assert row['target']==sha(location('orla','saved','membrane').with_name('checked')/'clay.glb')
    table_data=[]
    for case,label in [('local-lock','6 mm, locks only'),('local-normal','6 mm, one-sided'),
                       ('full-normal','12 mm, one-sided'),('reserve-normal','6 mm, from reserve')]:
        obs=row['trials'][case]
        assert obs['safety']['ok'] and not any(obs['loss'][-1]['lost'].values())
        misses=sum(obs['loss'][0]['lost'].values())
        initial=sum(x['lost'] for x in obs['obstacle']['obstacles'].values()) if 'obstacle' in obs else misses
        after=num(obs['proposed']['height'],3) if 'proposed' in obs else '—'
        table_data.append([label,num(obs['start']['height'],3),num(obs['filtered']['height'],3),after,
            f'{initial:,}',f'{misses:,}',num(obs['final']['height'],3),num(obs['section'][2],1),
            *[num(obs['changes'][k]['depth'],2) for k in ('atlasFront','left','rear','right','front')]])
    lines.extend(['','## Can the same coverage be kept?','',
        'These four Orla diagnostics use the starting mesh’s eye inserts. They do not claim new certified exports. '
        'The membrane trial changes both the crease and the surrounding surface. Split the displacement from the starting mesh into two scales using the [surface heat equation](rim_scale.py). '
        'Use 6 mm (chord radius) or 12 mm (chord length) as the smoothing sigma and retain only the high-frequency part. '
        'The last row starts from the [coverage experiment](retention.md) and protects all its existing hits. The other three start from the checked ten-view model.','',
        'For a lost ray, the original method returns the three supporting vertices to their old positions and extends that correction smoothly across the surface. '
        'The [one-sided proposal](rim_obstacle.py) restricts only their displacement along the projected exterior normal. '
        'A screened bending energy spreads this correction in world coordinates. The dual solve stops after at most 160 iterations. '
        'The [numerical records](orla/membrane/restore.json) report any unresolved displacement. Then re-render at storage precision and apply the exact locks to all remaining lost rays until no prior hit is missing.','',
        'Heights and widths are in model mm. The two counts show newly missing rays before and after the one-sided proposal, before exact locks. All four finish at zero. '
        'Depth changes are percentage points from the same original checked ten-view GLB, including for the reserve trial.'])
    table(lines,['Trial','Start','Filtered','Proposed','Lost first','Lost next','Final','Width','Front','Left','Back','Right','Portrait'],table_data)
    lines.extend(['','On the 6 mm trial the one-sided proposal recovers 71,783 of 73,099 lost hits before exact locks. '
        'After the locks the height falls from 2.125 to 1.223 mm. At 12 mm the height reaches 0.736 mm with no lost coverage, '
        'but all four depth scores fall. A single section inside tolerance is insufficient to adopt the change.','',
        '[Original fit](checks/rim-orla.txt) · [Transfer fits](checks/rim-transfer.txt) · [Saved Orla lines](checks/rim-lines-orla.txt) · '
        '[Saved Arun lines](checks/rim-lines-arun.txt) · [Replacement lines](checks/rim-lines-direct.txt) · [Restoration](checks/rim-restore.txt) · '
        '[Tests](checks/rim-tests.txt) · [GLB validation](checks/glb-membrane.txt)',''])


def main():
    total,changes,widths,held,regrets,files=read_all()
    lines=['# What an outline costs the adjoining surface','',
        '[Study](README.md) · [Protocol](rim-protocol.md) · [Original pressure](leverage.md) · [All rays](rim.csv) · [Regions](rim-regions.csv) · [Individual strip tests](rim-lines.csv)','',
        'At the marked row above Orla’s ear, the original fit projects 2.389 mm above a chord where the source puts it 0.141 mm below. '
        'A directional stiffness near the frontal outline reduces the projection to 0.344 mm. The peak recedes only 0.19 mm, from 69.71 to 69.52 mm '
        'against a measured 63.16 mm. The surrounding surface comes forward, increasing the error on some neighbouring rays. '
        'Absolute agreement on the right drops 5.64 percentage points. The smoothed model stays experimental.','',
        '![The same section in four projections before and after the rim constraint](orla/membrane/saved-relief.jpg)','',
        '## What changes during the solve','',
        'Use the [original registration and recipe](frozen.json). At the start of each of the two shape resolutions, compute a [surface gradient](rim_strain.py) of the displacement field. '
        'For each measured primary rim, take its world-space unit image normal g and the viewing ray r. Penalise the square of the change in g-directed displacement along the projection of r onto the triangle. '
        'A uniform translation and motion along the contour cost zero. A narrow outward ridge costs more than a gradual movement of the same size.','',
        'Integrate using the surface area of each triangle, multiplied by (g · n)² for triangle normal n. Weight the measurement by a Gaussian of projected distance to the source outline with sigma equal to the frozen absolute tolerance. '
        'At the 62.5 mm span the length multiplying the gradient is 6 × 2.89625 / 0.79995 = 21.723 mm. The two frontal observations share a vote. '
        'The [fit](rim_fit.py) leaves all depth, normal, mask and contour forces intact. It uses no anatomical labels or strip measurements.','',
        '## Independent checks on gently curved strips','',
        'The [test](flat_lines.py) examines every horizontal and vertical centre on the original sensor grid. Round a 3 mm step to the nearest pixel and take five equidistant samples. '
        'Require valid source depth and a calibrated normal with z at least 0.5 at every pixel between the endpoints. '
        'Both central height by depth and height by Simpson integration of the normals must be within the original local tolerance of flat. '
        'Thus selection uses only the source. It is the same on every GLB. A miss anywhere on the line fails the whole sample.','',
        f"The four inputs yield {total['chords']:,} qualifying centres counting both orientations. These overlapping strips are correlated. "
        'The CSV preserves the counts after each condition, the mask hash, the covered and full P95, the largest signed patches, and the worst location per direction. '
        'The JSON records include its five heights. Some large values measure a jump to another visible surface, especially at the open neck. '
        'The original all-pixel tests still include regions outside these strips.','',
        f"Across 16 main cameras the horizontal test improves in {total['horizontal']}, the vertical in {total['vertical']}. "
        f"Whole-image depth improves in {total['depth']}, local relief in {total['local']}, fine relief in {total['fine']}. "
        f"Across 42 cameras the exports gain {total['gained']:,} hits and lose {total['lost']:,}. Changes are percentage points. The last two columns count rays."]
    table(lines,['Set','View','Depth','Local','Fine','Horizontal','Vertical','Lost','Gained'],changes,2)
    lines.append('The largest individual drops include missing source measurements in the fixed regional denominators.')
    table(lines,['Set','View','Region','Band','Pixels','Change, pp'],
        [[lab,k,region,band,f'{v:,}',num(d*100)] for d,lab,k,region,band,v in regrets[:5]],4)
    lines.extend(['','## Shape at the original 19 mm section','',
        'Widths are sampled on the original 0.2 mm grid. Positive profile offsets extend beyond the reference, in model mm.'])
    table(lines,['Set','Width before','After','Left before','After','Right before','After'],widths)
    lines.append('The unused close portrait on the replacement inputs is scored separately. Changes are percentage points.')
    table(lines,['Set','Depth','Local','Fine'],held)
    table(lines,['Set','Geometry','Measurement','Source-fixed strips'],files,4)
    restoration(lines)
    (HERE/'rim.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
