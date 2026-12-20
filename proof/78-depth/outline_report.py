"""Verify the supporting planes directly from the archived silhouette vertices."""
from common import HERE, read, sha, np
from outline_check import header, CUT,GROUPS,MARGIN
from report import table, num, csv_file
from depth.camera import Camera
import json


def proof(p,src,rows):
    if p is None:
        return
    a=Camera(**src['camera'])
    point=a.unproject(np.array([*p['pixel'],0.]))
    assert np.linalg.norm(point-p['zero'])<1.e-9
    assert len(p['constraints']) in (1,2)
    normal,limit,total=np.zeros(3),0.,0.
    for q in p['constraints']:
        item=rows[q['view']]
        b=Camera(**item['camera'])
        pixels=np.array(item['vertices'])
        vertices=b.unproject(np.column_stack((pixels,np.zeros(len(pixels)))))
        v=np.asarray(q['normal'])
        assert abs(b.R[2]@v)<1.e-9 and abs(np.linalg.norm(v)-1.)<1.e-9
        assert abs(max(vertices@v)-q['support'])<1.e-8 and q['padding']==MARGIN/b.scale
        w=q['weight']
        assert 0.<=w<=1.
        normal+=v*w
        limit+=w*(q['support']+q['padding'])
        total+=w
    assert abs(total-1.)<1.e-9 and abs(a.R[2]@normal)<1.e-9
    assert abs(point@normal-limit-p['gap'])<1.e-8
    assert abs(p['gap']-p['independentLP'])<1.e-6


def main():
    clean = read(HERE/'control/outline.json')
    config=json.loads(json.dumps(header()))
    assert all(clean[k]==v for k,v in config.items())
    records=[]
    rows=[]
    for n in ('orla','arun'):
        for kind in ('saved','direct'):
            name=n+'/'+kind+'-outline-test.json'
            doc=read(HERE/name)
            assert all(doc[k]==v for k,v in config.items())
            views=doc['views']
            for k,v in views.items():
                for opening in CUT:
                    for group,item in v['groups'][opening].items():
                        p=item['proof']
                        proof(p,v,views)
                        for i,q in enumerate(item['levels']):
                            assert i*doc['tolerance']==q['margin']
                            assert q['validFailed']<=q['failed']<=v['interior']
                            assert q['failed']<=v['groups']['frame'][group]['levels'][i]['failed']
                            assert (q['failed']>0)==(p is not None and p['required']>q['margin'])
                            records.append([n,kind,k,opening,group,i,v['interior'],v['valid'],
                                     q['failed'],q['validFailed'],q['extra'],q['validExtra'],
                                     p['gap'] if p else None,p['simultaneous'] if p else None])
            def total(c,g,i):
                return f"{sum(o['groups'][c][g]['levels'][i]['failed'] for o in views.values()):,}"
            peak=max((o['groups']['open']['all']['proof']['gap'],k) for k,o in views.items())
            rows.append([n.title(),f'[{kind}]({name})',total('frame','all',1),
                    total('open','main',1),total('open','ring',1),total('open','all',1),
                    total('open','all',2),peak[1],num(peak[0])])
    csv_file(HERE/'outline-test.csv',['person','set','source','opening','group','multiplesOfT',
           'interior','valid','impossible','validImpossible','additional','additionalValid',
           'largestSignedGapMm','lowerBoundWithSourceFreedomMm'],records)
    lines = ['# Can the outlines alone rule out a point?','',
      '[Study](README.md) · [Test design](outline-protocol.md) · [Every camera](outline-test.csv) · '
      '[Native unfilled masks](cells.md) · [Implementation](../../pipeline/depth/visual_hull.py)','',
      'The apparent contradictions depend heavily on the bottom cut. On Arun’s saved sheets, '
      '1,719,136 rays fail at the chosen allowance when the visible bottom edge is part of the '
      'shape. Permitting an unlimited extension downwards removes every failure on these convex '
      'outlines. The complete native masks and the depth intervals provide a stronger test.','',
      'Start with every interior source centre. Let its depth vary over the whole real line. '
      'Enclose each witness silhouette in its convex hull. Every outer edge gives a supporting '
      'line. Projected back into 3D that line gives a plane parallel to the witness rays. '
      'Expand it by 1 + √2 pixels. Drop any support facing out of a touched image edge. '
      'For the open version also drop every plane that would prevent a continuation down in '
      'world space. A failed ray cannot fit even this enlarged volume. A possible ray can '
      'still land in a concavity or be hidden by another surface.','',
      '## Sensitivity to the neck cut','',
      'Sum over all ten source panels. No masks from the supplementary portrait enter the test. '
      'Each group uses the indicated witness cameras, excluding the source. T is 2.896 mm per '
      'witness, a diagnostic allowance in the detector plane. Frame uses all ten directions. '
      'The remaining columns use the open version. The final two columns identify the largest '
      'violation after the pixel allowance, before adding T.']
    table(lines,['Person','Sheet','Frame T','Main T','Ring T','All T','All 2T','Largest gap at','Gap mm'],rows,2)
    lines += ['Every failure at 2T survives allowing a T-sized displacement of the source '
         'point as well as T on all witness edges. Each unit normal can change its projection '
         'by at most the length of this displacement. The table counts the entire source '
         'interior. The [ledger](outline-test.csv) also gives the subset with source depth.','',
         '## A certificate without a depth value','',
         'On a given source ray, a plane either supplies a lower bound, an upper bound or a '
         'condition independent of depth. Combine a lower and upper plane with positive weights '
         'summing to one so their coefficients of ray depth cancel. A positive residual is then '
         'a violation at every depth. One parallel plane can already suffice. The maximum over '
         'the source region occurs at some vertex of its image hull because these combined '
         'residuals are affine. Each saved result includes the source pixel, both cameras, '
         'outward normals, weights, contact pixels, padding and an independent linear programme.','',
         'In [Orla’s saved high view](orla/saved-outline-test.json) pixel (150, 2542) is '
         'near the lower edge. The below and right 45° masks supply contacts at (168, 2543) '
         'and (191, 2543). Weights 0.90780 and 0.09220 cancel the unknown depth. The required '
         'common outward slack is 34.21 mm, or at least 17.21 mm if the source can move by '
         'the same allowance. This example reflects a framing problem near the base. It '
         'gives no evidence of a 34 mm skull error.','',
         '## Clean and misplaced cameras','',
         'The [known control](control/outline.json) renders four main, four diagonal and two '
         'pole cameras per object. Shift the front camera by 17 pixels to check sensitivity. '
         'No masks, source depths or geometry change.']
    fixtures=[]
    for shape,item in clean['cases'].items():
        views=item['views']
        fixtures.append([shape.title(),f"{sum(v['valid'] for v in views.values()):,}",
            *[sum(v[tag]['failed'] for v in views.values()) for tag in CUT],
            f"{views['front']['shifted']['failed']:,}"])
    table(lines,['Shape','Interior','Frame failed','Open failed','Shifted front failed'],fixtures)
    lines += ['An [independent small control](../../tests/test_depth_visual_hull.py) intersects '
         'the one-dimensional intervals at every pixel. A second compares each extremum to a '
         'linear programme. Two oblique outlines can reject a box that either alone permits.','',
         '[Unit checks](checks/visual-hull-tests.txt) · [Known scenes](checks/outline-control.txt) · '
         '[All cameras](checks/outline-observed.txt) · [Verification](checks/outline-report.txt)','']
    (HERE/'outline-test.md').write_text('\n'.join(lines))
    print(len(records),'source, cut, witness and margin conditions verified')


if __name__=='__main__':
    main()
