"""Paired colour and structure results, including the controls for spatial scale."""
from common import HERE,BASE,ROOT,read,sha,np
from coverage import sources
from report import num,table,csv_file
from render import page,export,label,Image,ImageDraw,TITLES,DIM,MINT,GOLD,TEXT
from clay.observations import DENSE
from turnaround.capture import plate
from turnaround.albedo import audit_pixels

BANDS = ('broad','mid','fine')
VERSIONS = dict(early='Early',diffuse='Unlit',orbit='Orbit',balanced='Unlit, metered')
RING = DENSE[:8]


def cases():
    for name in ('orla','arun'):
        root = HERE/name
        data = read(root/'detail.json')
        review = read(root/'coverage.json')
        assert data['coverage']==sha(root/'coverage.json') and data['surface']==sha(BASE/name/'clay.glb')
        assert data['portrait']==sha(ROOT/'sources'/name/'front.png') and data['sourceCode']==sha(HERE/'detail.py')
        allowed = set()
        for code,folder in sources(name):
            obs = data['attempts'][code]
            rec = review['attempts'][code]
            if rec.get('colourBlocked',True) or (folder/'geometry-only.json').exists():
                assert obs==dict(excluded='colour review')
                continue
            assert obs['source']==rec['sha256']==sha(plate(folder))
            assert rec['review']==sha(folder/'review.json')
            allowed.add(code)
            for row in obs['pairs']:
                assert row['area']<=row['facing']+1.e-6 and row['facing']<=row['mutual']+1.e-6
                for values in row['channels'].values():
                    if values['paired'] is not None:
                        assert abs(values['same']-1.)<1.e-9
            assert len(obs['pairs'])==50
            yield name,code,folder,obs['pairs']
        assert allowed=={k for k,v in data['attempts'].items() if 'pairs' in v}


def median(records,band,metric='paired'):
    samples = [v for r in records if (v:=r['channels'][band][metric]) is not None]
    return np.median(samples) if samples else None


def plate_rows(runs):
    w = 1890
    im = page(w,1610,'Approved pigment    /    common surface samples',
         'Does fine detail hold through the turn?',
         'Each photograph is compared with the next. The last oblique returns to the sheet front. Numbers are area-weighted correlations at the same 3D sites.')
    draw = ImageDraw.Draw(im)
    keys = ('portrait',*RING)
    step = 201
    for i,k in enumerate(keys):
        x = 33+step*i
        label(im,(x+97,173),'Original' if not i else TITLES[k],size=23,style='bold',anchor='ma',ink=MINT)
    stops = [MINT,GOLD,(158,202,251)]
    for j,(name,code,folder,pairs) in enumerate(runs):
        top = 215+326*j
        cells = read(folder/'review.json')
        group = [r for r in pairs if r['region']=='head'][:9]
        assert [r['first'] for r in group]==list(keys)
        assert [r['second'] for r in group]==list(RING)+['front']
        draw.line((33,top,w-57,top),fill=(59,74,79),width=1)
        title = name.title()+'    /    '+VERSIONS[code]
        label(im,(35,top+9),title,21,TEXT,'bold')
        summary = 'RING MEDIAN      '+'     '.join(num(median(group[1:],b),3) for b in BANDS)
        label(im,(w-58,top+10),summary,19,DIM,'mono','ra')
        with Image.open(plate(folder)) as atlas:
            assert not audit_pixels(atlas,cells)['flags']
            for i,r in enumerate(group):
                x = 33+i*step
                if i==0:
                    with Image.open(ROOT/'sources'/name/'front.png') as im0:
                        tile = im0.convert('RGB')
                else:
                    tile = atlas.crop(cells['cells'][i-1]['crop']).convert('RGB')
                tile.thumbnail((193,230),Image.Resampling.LANCZOS)
                im.paste(tile,(x+(193-tile.width)//2,top+48+(228-tile.height)//2))
                for p,b in enumerate(BANDS):
                    v = r['channels'][b]['paired']
                    label(im,(x+31+65*p,top+282),num(v,2),18,stops[p],'mono','ma')
    for i,desc in enumerate(('Broad    ·    1.5 mm blur','Mid    ·    0.4 to 1.5 mm','Fine    ·    0.15 to 0.4 mm')):
        label(im,(35+i*416,1530),desc,21,stops[i],'bold')
    label(im,(35,1566),'All scales are Gaussian σ in model mm. A low value can reflect a misplaced feature, a different appearance, an inaccurate camera or an inaccurate surface.',20,DIM)
    export(im,HERE/'detail.jpg')


def main():
    runs = list(cases())
    plate_rows(runs)
    data = []
    summary = []
    control = []
    for name,k,_,pairs in runs:
        for r in pairs:
            for band,stats in r['channels'].items():
                data.append([name,k,r['first'],r['second'],r['region'],band,r['samples'],r['mutual'],
                             r['facing'],r['area'],*[stats[x] for x in ('paired','same','selfX','selfY')]])
        for region in ('head','crown'):
            rows = [r for r in pairs if r['region']==region]
            ring = rows[1:9]
            source = rows[0]
            text = f'[{name.title()}]({name}/detail.json)'
            summary.append([text,VERSIONS[k],region,num(min(r['area'] for r in ring),0),
                            *[num(source['channels'][b]['paired'],3) for b in BANDS],
                            *[num(median(ring,b),3) for b in BANDS]])
            if region=='head':
                for b in BANDS:
                    control.append([text,VERSIONS[k],b,*[num(median(ring,b,col),3)
                                    for col in ('same','selfX','selfY','paired')]])
    csv_file(HERE/'detail.csv',['person','attempt','from','to','region','band','samples','mutualMm2',
          'mutualFacingMm2','measuredMm2','registered','sameImage','selfOffsetX','selfOffsetY'],data)
    lines = ['# Detail at the same surface sites','',
        '[Study](README.md) · [All pairs](detail.csv) · [Orla](orla/capture.md) · [Arun](arun/capture.md) '
        '· [Measurements](checks/pigment-detail.txt)','',
        'The approved sheets have fine contrast in individual cells. Very little of it lines up at fixed '
        'surface sites in adjacent views. On the new Orla sheet the median correlation across the ring falls '
        'from 0.574 for broad brightness to 0.092 at the middle scale and 0.010 at the finest. '
        'On Arun’s approved unlit sheet it falls from 0.697 to 0.070 and 0.022. The observations cannot '
        'establish that individual freckles, pores or other fine marks persist around the head.','',
        '![Approved sheets in order with adjacent correlations](detail.jpg)','',
        '## How to read the comparison','',
        'Use the [original colour-only poses](coverage.py) and the study 75 mesh for every attempt by the same person. '
        'Use the original pupil line and span for the portrait camera. For each triangle sample three points '
        'and give each one third of the triangle area. Require first-hit visibility and an incidence cosine '
        'of at least 0.5 in both cameras. Keep sites farther than 4.9 mm from the colour rim so even the '
        'sensitivity check has three broad Gaussian radii of context. The CSV includes mutually visible area, '
        'the part meeting incidence, and the final measured area. The registration receives no local adjustment.','',
        'At native resolution convert sRGB to linear luminance. Blur at σ = 0.15, 0.4 and 1.5 model mm. '
        'Broad is the log of the last signal. Mid and fine subtract neighbouring log signals. Measure '
        'area-weighted Pearson correlation. The first three coefficients compare the portrait with the '
        'sheet front. The last three are the medians of eight adjacent comparisons around the head. '
        'Minimum area in mm² is the smallest of the eight common measured areas. Very small areas and '
        'low contrast make correlations unstable. Dashes indicate no usable comparison.']
    table(lines,['Person','Sheet','Region','Min area','Portrait broad','Mid','Fine','Ring broad','Mid','Fine'],summary,3)
    lines += ['The [per-pair records](detail.csv) also include the crown and underside against each ring '
              'camera. Every colour rejection is excluded before this measurement. In particular there is '
              'no colour comparison to Arun’s geometry-only sheet.','',
              '## Why the fine test is sensitive','',
              'Keep the first image and the set of sites fixed. Comparing the same pixels returns one. '
              'Sampling that image again just 0.4 mm away horizontally or vertically lowers the correlation '
              'even when nothing about the person or light has changed. These controls do not select a shift '
              'for the paired result. Here are the ring medians.']
    table(lines,['Person','Sheet','Band','Same','Horizontal','Vertical','Actual pair'],control,3)
    lines += ['The high-frequency result measures the combination of capture, pose, surface error and resampling. '
              'The upper face, eyelids, ears, lips and beard all affect the whole-head measurements. The crown '
              'is separately reported to show what happens away from high-contrast facial landmarks. '
              'These are appearance checks. They do not identify a person or establish a cause for any individual mismatch.','']
    (HERE/'detail.md').write_text('\n'.join(lines))
    print(len(runs),'approved sheets',len(data),'band comparisons')


if __name__=='__main__':
    main()
