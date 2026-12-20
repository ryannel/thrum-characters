"""Readable, additive audit of each measured update, including nonlinear errors."""
from collections import Counter
from common import np,HERE,read,sha
from leverage import summary
from report import num,table,csv_file

GROUPS=('depth','normal','prior','outline','jump','nonlinear','strainCorrection')
PROBES={'front':'Portrait section','atlasFront':'Sheet section','temple':'Temple'}
STAGES={'registration':'Registration','cage':'Cage','fine':'Fine'}


def main():
    source=HERE/'orla/saved-leverage.json'
    r=read(source)
    walk=read(HERE/'orla/saved-crossings.json')
    assert walk['matchedLoads']==sha(source)
    assert r['program']==sha(HERE/'leverage.py') and r['unchangedExport']==walk['unchangedExport']
    assert read(HERE/'orla/fits/ten-checked.json')['fit']['sha256']==r['checkedFile']
    rows=[]
    detail=[]
    by_term=[]
    for site,name in PROBES.items():
        for label,title in STAGES.items():
            steps=[u for u in r['steps'] if u['stage']==label]
            terms=Counter()
            forces=Counter()
            for u in steps:
                k=u['order']
                v=u['sites'][site]
                raw={**v['loads'],**{a:v[a] for a in ('nonlinear','strainCorrection')}}
                change=np.array(v['after']['z'])-v['before']['z']
                np.testing.assert_allclose(change,sum(map(np.array,raw.values())),atol=1.e-9)
                if label!='registration':
                    assert set(u['sites'][site]['loads'])>={'outline/'+k for k in ('front','atlasFront','left','right','rear')}
                    actual=walk['steps'][k]['sites'][site]
                    for view in ('front','atlasFront','left','right','rear'):
                        value=sum((np.array(d) for item,d in actual['loads'].items() if item.startswith(view+'/')),np.zeros(5))
                        np.testing.assert_allclose(raw.get('jump/'+view,np.zeros(5)),value,atol=1.e-10)
                for term,d in raw.items():
                    kind,_,camera=term.partition('/')
                    terms[kind]+=summary(d)['height']
                    forces[term]+=summary(d)['height']
                    detail.append([site,label,k,kind,camera,*d,*summary(d).values()])
            for term,value in forces.items():
                by_term.append([site,label,term,value])
            first=summary(steps[0]['sites'][site]['before']['z'])['height']
            last=summary(steps[-1]['sites'][site]['after']['z'])['height']
            assert abs(sum(terms.values())+first-last)<1.e-8
            rows.append([name,title,num(first,3),*[num(terms[f],4) for f in GROUPS],num(last,3)])
    csv_file(HERE/'leverage.csv',['probe','stage','order','source','camera','left','leftMid','middle',
             'rightMid','right','centre','height','flanks'],detail)
    csv_file(HERE/'leverage-sums.csv',['probe','stage','term','heightMm'],by_term)
    lines=['# Which observations move the measured surface?','',
      '[Study](README.md) · [Plan](crossings-protocol.md) · [Step record](orla/saved-leverage.json) · [Every term](leverage.csv) · [Sums](leverage-sums.csv) · [Detector test](crossings.md)','',
      'The first frontal update increases the height of Orla’s bridge by 4.48 mm over the chord. The two depth fields supply most of the movement. '
      'At the visible temple ridge, pressure from the front outline and the right depth field combine to create relief that neither field directly measures. '
      'Removing false internal occlusion steps changes the final ridge height by about a thousandth of a millimetre.','',
      '![What the measurements say at the temple](orla/ridge.jpg)','',
      '## Reading the five rays','',
      'Keep the same native samples throughout. At the bridge, project x = −21, −10.5, 0, 10.5, 21 mm and y = −19 mm into each frontal camera. '
      'Use the nearest pixel without the row average or smoothing of the width ruler. At the temple use columns 1052, 1081, 1110, 1139, 1168 on row 906 of the right camera. '
      'That location was identified after viewing the clay. The probes only read the results.','',
      'Height is the middle sample minus the mean of the ends. Positive is toward the camera. The two intermediate values in the CSV measure the flanks relative to half relief. '
      'The source heights in model mm are '+', '.join(PROBES[k].lower()+' '+num(r['probes'][k]['metrics']['height'],3) for k in PROBES)+'. '
      'This diagnostic measures height separately from width.','',
      '## Height change in model mm','',
      'Within each stage, sum the seven change columns and the initial height to get the final height, up to rounding. '
      'The small differences between the end of the cage fit and the start of the fine fit include contact handling, margin relaxation and the second subdivision. '
      'Jump is the interior visibility term. Projection is the difference between the linear proposal and the actual new first hits before limiting strain.']
    table(lines,['Probe','Stage','Before','Depth','Normals','Prior','Outline','Jump','Projection','Strain','After'],rows,2)
    lines.extend(['','The height at the portrait section reaches 23.714 mm after the fine solve. The left and right profile outlines together oppose further forward projection by 0.917 mm over the cage and fine updates. '
      'The original width test still reads 20.2 mm. These two observations can both be true because the chord endpoints can also move.','',
      'At the temple, the right range alone contributes −2.59 mm to the centre’s position across the cage and fine steps. '
      'It pulls the endpoints inward even more. Its resulting contribution to height is +2.92 mm. The sheet-front silhouette contributes +2.51 mm at the centre, or +1.12 mm to height. '
      'The prior and normals oppose the ridge. After the second subdivision the first fine step alone raises the height from 1.37 to 2.26 mm. '
      'Both the raw and checked exports measure 2.389 mm. The angular and range observations on the isolated chord put it between −0.14 and +0.16 mm.','',
      '## What counts as a contribution','',
      'The [instrumented replay](leverage.py) uses the frozen trajectory. For the actual normal equations A x = b and the five projected depth derivatives J, solve Aᵀ Y = Jᵀ. '
      'The contribution of one right-hand side bᵢ is 0.87 Yᵀ bᵢ. The constant is the original step fraction. '
      'Sum contributions before strain limiting to recover the linear proposal. The largest numerical discrepancy is '
      +f"{max(q['reconstructionMm'] for q in r['steps']):.3g} mm. "
      'The inverse includes all other observations, bending, damping and strain energy. The prior column is only the force from displacing the starting surface. '
      'Removing an observation from the solve changes its stiffness, visibility and future weights. These conditional contributions cannot predict that intervention on their own.','',
      'An [initial independent check](checks/crossings-rows-first.txt) detected that the first diagnostic labelled several outline rows as depth jumps. '
      'The corrected replay reads the active contour log by name. A [second implementation](crossing_terms.py) accumulates each jump block individually. '
      'The two now agree per camera and per sample. Both reproduce the frozen GLB byte for byte.','',
      '[Actual solve](checks/leverage-orla.txt) · [Separate jump check](checks/crossings-orla.txt) · [One-step interventions](orla/saved-crossings.json)',''])
    (HERE/'leverage.md').write_text('\n'.join(lines))
    print(len(detail),'five-pixel terms',len(rows),'groups. All additions, separate jumps and exports checked.')


if __name__=='__main__':
    main()
