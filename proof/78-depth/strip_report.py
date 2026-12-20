"""Paired section-response diagnostics, verified against GLBs and source files."""
from common import HERE,ROOT,read,sha,np
from clay.fit import validate_motion
from clay.verify import Rig
from compare import check_export
from strip_response import METHODS,FRONTS,SIGNS,file,strip,delta,ROWS,intent
from failure import depths
from strip_plate import data,signal,PEOPLE
from trace import GRID
from render import Source
from report import table,num,csv_file
from strip_finish import cleared

TITLES = dict(front='Portrait depth',atlasFront='Sheet depth',legacy='Study 75',
              disabled='75 off',ten='Ten',four='Four',off='New off')
DISPLAY = ('legacy','disabled','off','four','ten')


def gain(neg,pos,intended):
    d = .5*(np.asarray(pos['depth'])-np.asarray(neg['depth']))
    return float(d@intended/(intended@intended))


def check_strip(sample,path):
    rerender = strip(depths(*Rig(path).parts['Skin']))
    np.testing.assert_allclose(rerender['depth'],sample['depth'],rtol=0.,atol=.000001)
    assert rerender['section']==sample['section']


def results(n,validated):
    s = Source(n,'saved')
    doc,curves = data(n)
    _,_,check = intent(s)
    root = HERE/n/'section-response'
    assert doc['evidence']==check['evidence'] and doc['calibration']==check['calibration']
    d = np.asarray(doc['intendedMm'])
    np.testing.assert_array_equal(d,delta(GRID[:,:,0],GRID[:,:,1],s.fixture.span)[ROWS].mean(0))
    for k in FRONTS:
        for role in ('native','packed'):
            a = doc['inputs'][k][role]
            b = check['inputs'][k][role]
            for field in ('digest','changed','gain','differenceMm'):
                assert a[field]==b[field]
            for u in ('baseline','positive','negative'):
                np.testing.assert_array_equal(a[u]['depth'],b[u]['depth'])
    stages = []
    for m in DISPLAY:
        record = read(root/(m+'.json'))
        assert record['inputs']==sha(root/'inputs.json')
        assert record['base']==sha(check_export(n,m))
        item = curves[m]
        check_strip(item['baseline'],check_export(n,m))
        for i,k in enumerate(SIGNS):
            part = record[k]
            validate_motion(dict(poses=part['poses']))
            path = file(s,m,k)
            assert sha(path)==part['sha256']==validated[str(path.relative_to(ROOT))]
            check_strip(item[('negative','positive')[i]],path)
            assert len(part['poses'])==11
        if m in ('disabled','off'):
            assert record['base']==record['minus']['sha256']==record['plus']['sha256']
            assert item['gain']==0.
        assert abs(gain(item['negative'],item['positive'],d)-item['gain'])<.000001
        for k,r in record['minus']['trace'].items():
            b = record['plus']['trace'][k]
            x,y = r['section'],b['section']
            stages.append([n,m,k,gain(r,b,d),x['width'],y['width'],y['width']-x['width'],x['height'],y['height']])
        print(n,m,'gain',round(item['gain'],6),'width swing',round(item['differenceMm'],2),
              'nonlinearity',round(item['nonlinearRms'],4),flush=True)
    return curves,stages


def main():
    validated = read(HERE/'checks/validated-exports.json')
    lines = ['# How strongly does the measured section respond?','',
      '[Study](README.md) · [Initial update](stages.md) · [Test design](stage-protocol.md) · '
      '[Every step](section-response.csv) · [Replay](reproduction.md)','',
      'Change the depth under the two flanks of the original ruler in opposite directions on separate runs. '
      'Use the same two frontal fields on both people. Leave all other depths, normals '
      'and colour observations unchanged. This tests how much the frontal signals can move a '
      'constrained surface. A response of one is possible for an unconstrained copy. It would also ignore '
      'conflicting information from other directions.','',
      '![Original relief and response against the intended change](section-change.jpg)','',
      'The two bumps have σ = 3 mm and peak displacement ±2.896 mm per experiment. Their centres are 10.5 mm '
      'either side of the midpoint of the ±21 mm chord. They are added to the decoded depths in memory '
      'on the original packed and native grids. The solver receives no new geometry, landmarks or named regions. '
      'The previous solver still performs its own internal re-estimation.','',
      '## What emerges from the exported GLBs','',
      'For each of 209 columns, average the same ten 0.2 mm rows. Take half the difference between raised and '
      'recessed runs. Project this change onto the requested displacement with no intercept. Gain is the '
      'resulting coefficient. RMS gives the root mean square error against the requested displacement. '
      'Even RMS measures the shift of the average of both runs from the unmodified baseline. A linear '
      'response would give zero even RMS. Width uses the original half-height above a smoothed chord. '
      'Distances are model mm. Every pair uses the unadjusted GLB before the separate insert correction.']
    stages = []
    heights = []
    summary = []
    for n in PEOPLE:
        curves,mid = results(n,validated)
        stages.extend(mid)
        rows = []
        for m in (*FRONTS,*DISPLAY):
            r = curves[m]
            w = [r[f]['section'] for f in ('negative','baseline','positive')]
            target = ('inputs' if m in FRONTS else m)+'.json'
            a = f"[{TITLES[m]}]({n}/section-response/{target})"
            rows.append([a,*[num(u['width'],1) for u in w],num(r['differenceMm'],1),num(r['gain'],4),
                         num(r['residualRms'],4),num(r['nonlinearRms'],4)])
            heights.append([n.title(),TITLES[m],*[num(u['height'],3) for u in w],
                            *[num(u['area'],1) for u in w]])
        lines += ['### '+n.title()]
        table(lines,['Evidence or fit','Recessed','Original','Raised','Width swing','Gain','RMS','Even RMS'],rows)
        a,b,c = [curves[m]['gain'] for m in ('legacy','four','ten')]
        summary.append(f"{n.title()} moves from {a:.3f} in study 75 to {b:.3f} with four directions and {c:.3f} with ten.")
    lines += [' '.join(summary)+' Both depth-disabled methods produced byte-identical GLBs for the two edits '
      'and the unmodified inputs. The two measured fronts have different starting profiles and are sampled '
      'at different scales. This is why their width changes differ for almost identical depth gains.','',
      '![Original portrait and signed ten-view outputs after insert clearance](section-clay.jpg)','',
      '### Does seating the eyes change the answer?','',
      'The [raw plate](section-raw.jpg) shows part of an insert through the skin below Arun’s lower lid. '
      'The plate above uses the separate [clearance procedure](inserts.py) on the baseline and both edited '
      'exports. Each corrected rig passes the 11 sampled poses and five swept arcs. The last column gives the '
      'largest change across all 209 averaged column depths, checking the original and both signs.']
    checks = []
    for n in PEOPLE:
        s = Source(n,'saved')
        root = HERE/n/'section-response'
        for m in ('four','ten'):
            r = read(root/(m+'-checked.json'))
            ref = read(root/(m+'.json'))
            assert r['inputs']==sha(root/(m+'.json')) and r['base']==sha(check_export(n,m+'-checked'))
            delta = [r['baseChangeMm']]
            for label in SIGNS:
                status = r[label]
                glb = cleared(s,m,label)
                assert validated[str(glb.relative_to(ROOT))]==status['fit']['sha256']==sha(glb)
                assert status['fit']['after']['clear'] and status['sweep']['passed']
                assert status['sweep']['glb']==sha(glb)
                delta.append(status['stripChangeMm'])
            checks.append([n.title(),f"[{TITLES[m]}]({n}/section-response/{m}-checked.json)",
                 num(ref['effect']['gain'],5),num(r['effect']['gain'],5),num(max(delta),6)])
    table(lines,['Person','Views','Original gain','Checked gain','Max change mm'],checks,2)
    lines += ['[Clearance and motion log](checks/section-clearance.txt)','',
      '## Which stage responds?','',
      'The table shows how much of the signed input is present at the end of each update. Study 75 uses '
      'the XY landmark fit, final volume iteration, margin cage and final projection for the first four '
      'columns. The new fits use the frontal update, joint cage, subdivided skin and fine surface. '
      'The [long table](section-response.csv) identifies all actual phases, including aperture and profile '
      'steps for the earlier solver.']
    rows = []
    for n in PEOPLE:
        for m in DISPLAY:
            pick = {r[2]:r[3] for r in stages if r[0]==n and r[1]==m}
            names = (('landmarks','volume-0.35','margin cage','projectionSearch') if m in ('legacy','disabled')
                     else ('landmark ranges','range cage','subdivision','fine'))
            rows.append([n.title(),TITLES[m],*[num(pick[key],4) for key in (*names,'GLB')]])
    table(lines,['Person','Method','First','Joint','Before detail','After detail','Read back'],rows,2)
    lines += ['The [first update analysis](sensitivity.md) separates the effect of residual weighting '
      'from the effect of surface constraints and the available control points.','',
      '## How much height is changing?','',
      'Height above the chord in model mm and integrated area in square mm. Each group is ordered recessed, '
      'original and raised. A change to the flanks mainly alters the area. A change in the centre or either '
      'end of the measured chord can also change the height.']
    table(lines,['Person','Source','Height −','Height','Height +','Area −','Area','Area +'],heights,2)
    lines += ['These are deliberately inconsistent edits. Compare the [forehead intervention](response.md), '
      'which uses a single perturbed reference surface to change all viewing directions together. '
      'The controls address different questions. Neither establishes that the identity is correct.','',
      '[Orla output](checks/section-response-orla.txt) · [Arun output](checks/section-response-arun.txt) · '
      '[Verification](checks/section-report.txt) · [Validator](checks/glb-section.txt)','']
    csv_file(HERE/'section-response.csv',['person','method','stage','depthGain','recessedWidthMm',
           'raisedWidthMm','widthSwingMm','recessedHeightMm','raisedHeightMm'],stages)
    (HERE/'section-response.md').write_text('\n'.join(lines))
    print(len(stages),'paired stages checked')


if __name__=='__main__':
    main()
