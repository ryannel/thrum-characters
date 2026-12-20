"""Audit every returned sheet and compare paired seeds on the same measurement basis."""
from itertools import combinations
import csv
from trial import HERE,BANK,PEOPLE,SEEDS,PROMPT,PRIOR,read,sha,save,ROOT,capture
from common import np
from clay.observations import DENSE
from render import label,Image
from PIL import ImageDraw

METHODS={'fixed':'','hybrid':'hybrid/'}
def key(method,name,seed):
    return METHODS[method]+name+'/'+str(seed)


def csvfile(file,rows):
    with (HERE/file).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit():
    prior=read(PRIOR)
    entries=[]
    shots={}
    keys=['pilot/orla/137']+[key(m,n,s) for m in METHODS for n in PEOPLE for s in SEEDS]
    assert set(keys)=={str(q.parent.relative_to(BANK)) for q in BANK.rglob('sheet-submission.json')}
    for k in keys:
        d=HERE/k
        name,seed=k.split('/')[-2:]
        doc=read(d/'receipt.json')
        method=k.split('/')[0] if k.count('/')==2 else 'fixed'
        script={'pilot':HERE/'pilot.txt','fixed':PROMPT,'hybrid':PROMPT.with_name('head-turntable-hybrid.txt')}[method]
        src=doc['request']
        out=doc['outcome']
        assert doc['priorLedger']==sha(PRIOR) and not doc['billingChanged']
        assert sha(script)==doc['promptFile'] and src['prompt']==script.read_text().strip()
        assert src['inputs']=={'front.png':sha(ROOT/'sources'/name/'front.png')}
        assert src['config']==dict(read(HERE/'orla/137/receipt.json')['request']['config'],seed=int(seed))
        assert src==read(BANK/k/'sheet-submission.json') and out==read(BANK/k/'sheet-outcome.json')
        rec=read(d/'review.json')
        r=read(d/'metrics.json')
        assert r['sha256']==out['sha256']==rec['sha256'] and r['review']==sha(d/'review.json')
        assert out['status']=='received' and out['outputs']==1
        assert out['source']==rec['portrait']==src['inputs']['front.png']
        assert r['sha256']==sha(capture.plate(BANK/k))
        assert not rec['blocked'] or r['colourBlocked']
        assert len(rec['cells'])==len(r['views'])==10
        shots[k]=r,rec
        entries.append(dict(run=k,model=src['model'],seed=src['config']['seed'],source=out['source'],
                            promptFile=sha(script),output=r['sha256'],status=out['status'],
                            estimate=doc['estimatedUSD'],colourBlocked=r['colourBlocked']))
    assert len(set(e['output'] for e in entries))==len(keys)
    total=round(sum(e['estimate'] for e in entries),6)
    save(HERE/'ledger.json',dict(attempts=entries,prior=prior['estimatedUSD'],new=total,
         estimatedUSD=round(prior['estimatedUSD']+total,6),billingChanged=False,allowance=prior['allowance']))
    return shots

def tables(shots):
    rows=[]
    for k,(r,review) in shots.items():
        for i,v in enumerate(DENSE):
            q=r['views'][v]
            diag=review['poseDiagnostics']['cells'][i]
            cell=review['cells'][i]
            w=q['width']
            pose=q['pose']
            target=((85,-80) if k.startswith('pilot/') else (90,-90))[i-8] if i>=8 else 0
            roi=r['coverage']['crown' if i==8 else 'underside'] if i>=8 else None
            pole=roi['byView'][v] if roi else {}
            rows.append(dict(run=k,view=v,angleTarget=i*45 if i<8 else target,
                angleFit=r['ring']['azimuth'][i] if i<8 else pose[4],
                error=-r['ring']['error'][i] if i<8 else pose[4]-target,
                turnStep=r['ring']['steps'][i] if i<8 else None,
                pitch=pose[4],roll=pose[5] if len(pose)>5 else 0,
                detector=diag.get('detectorRelativeDeg',[None,None])[int(i>=8)],
                template=diag.get('templateRelativeDeg',[None,None])[int(i>=8)],
                contourMedianMm=q['contourMedian'],contourP95Mm=q['contourP95'],
                transferMedianMm=q.get('checkLandmarks',{}).get('medianMm'),
                transferP95Mm=q.get('checkLandmarks',{}).get('p95Mm'),
                detailFine=q['detail']['fineP75'],detailMedium=q['detail']['mediumP75'],
                fittedPxPerMm=q['scaleNative'],widthMm=w['extentsMm'][0],heightMm=w['extentsMm'][1],
                edges=' '.join(s for s,a in zip(['top','bottom','left','right'],w['edgeContact']) if a),
                colourFlags=' '.join(cell['light']['flags']),poseFlags=' '.join(q['registration'].get('flags',[])),
                areaMm2=roi['areaMm2'] if roi else None,extraMm2=pole.get('newOverRingMm2'),
                blindMm2=roi['blindMm2'] if roi else None,pxPerMm2=pole.get('pxPerMm2')))
    csvfile('views.csv',rows)
    pairs=[]
    for m in METHODS:
        for name in PEOPLE:
            for a,b in combinations(SEEDS,2):
                first,second=(shots[key(m,name,s)][0] for s in (a,b))
                for i,v in enumerate(DENSE):
                    one,two=(r['views'][v] for r in (first,second))
                    p,q=[np.array(d['width']['rowsMm'],float) for d in (one,two)]
                    delta=np.abs(p-q)
                    seen=np.isfinite(delta)
                    x,y=(d['pose'][3 if i<8 else 4] for d in (one,two))
                    pairs.append(dict(method=m,name=name,a=a,b=b,view=v,angleChange=abs((x-y+180)%360-180),
                                      valid=int(seen.sum()),missing=int((~seen).sum()),
                                      medianMm=np.nanmedian(delta),p95Mm=np.nanpercentile(delta,95),
                                      maxMm=np.nanmax(delta)))
    csvfile('pairs.csv',pairs)
    return rows,pairs


def summary(shots):
    pre=['# Turntable measurements','','[Protocol](protocol.md) · [Per view](views.csv) · [Per pair](pairs.csv) · [Costs](ledger.json)','',
         'Each run name links to the complete sheet. A blocked sheet is included only for diagnosing capture failures. The first row per method and person checks the prompt. The three following rows test repeatability. All angles are estimates on the same frozen mesh per person. The front is fixed at zero. The first and last diagonals give the angle away from front in each direction. The remaining columns show the largest absolute yaw error anywhere on the ring, the shortest and longest turn between neighbours, and estimated camera elevation for the two end views.','',
         '| Run | Colour | Front ID median / P95 mm | Left / right diagonals | Max miss | Steps | Above | Below |',
         '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for k,(r,review) in shots.items():
        a=r['ring']['azimuth']
        miss=max(abs(np.array(r['ring']['error'])))
        step=r['ring']['steps']
        ID=r['identity']
        top,bottom=[r['views'][z]['pose'][4] for z in ('above','below')]
        state="blocked" if r['colourBlocked'] else "clear"
        thumb=k.replace('/','-')+'-sheet.jpg'
        (HERE/thumb).write_bytes((BANK/k/'preview.jpg').read_bytes())
        pre.append(f"| [{k}]({thumb}) · [data]({k}/metrics.json) · [receipt]({k}/receipt.json) | {state} | {ID['medianMm']:.2f} / {ID['p95Mm']:.2f} | {a[1]:.1f}° / {360-a[-1]:.1f}° | {miss:.1f}° | {min(step):.1f}°–{max(step):.1f}° | {top:.1f}° | {bottom:.1f}° |")
    pre+=['','## Fresh seeds','','The next table excludes the first run. Error is the mean absolute yaw error across the seven non-front stops and three fresh seeds. Spread is the standard deviation at each stop across seeds, reported as the median and maximum. The diagonal means use both estimates of the angle away from front. The width columns pool the absolute differences for every pair of fresh seeds over 188 rows at each of the eight level stops. A different pitch or scale can change this number.','',
          '| Person | Method | Error | Spread median / max | Diagonal mean | Width median / P95 mm | Missing row pairs |',
          '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for name in PEOPLE:
        for m in METHODS:
            runs=[shots[key(m,name,s)][0] for s in SEEDS[1:]]
            err=np.array([r['ring']['error'][1:] for r in runs])
            spread=err.std(axis=0)
            diag=np.column_stack([45-err[:,0],45+err[:,-1]])
            a=np.array([[r['views'][v]['width']['rowsMm'] for v in DENSE[:8]] for r in runs],float)
            d=np.abs(np.array([x-y for x,y in combinations(a,2)]))
            w,t=np.nanpercentile(d,[50,95])
            pre.append(f"| {name} | {m} | {abs(err).mean():.2f}° | {np.median(spread):.2f}° / {max(spread):.2f}° | {diag.mean():.1f}° | {w:.2f} / {t:.2f} | {np.isnan(d).sum()} / {d.size} |")
    return pre


def surface_summary(shots,rows):
    lines=['','## Pole coverage and detail','',
           'Mean over fresh seeds. Gain counts new area over the eight level views on the fixed comparison head. Blind area is what remains after both steep views. Counts are potential line of sight at incidence cosine at least 0.5. They do not verify skin, beard or depth. A wide uninformative mask can score well. The last column is median high frequency contrast inside the original cells, which includes noise and hair.','',
           '| Person | Method | Region | Pitch range | Extra mm² | Still blind mm² | Projected px/mm² | Fine contrast |',
           '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for name in PEOPLE:
        for m in METHODS:
            selected=[key(m,name,s) for s in SEEDS[1:]]
            for v in ('above','below'):
                block=[q for q in rows if q['run'] in selected and q['view']==v]
                def mean(k):
                    return np.mean([b[k] for b in block])
                pitch=[b['pitch'] for b in block]
                lines.append(f"| {name} | {m} | {v} | {min(pitch):.1f}° to {max(pitch):.1f}° | {mean('extraMm2'):.0f} | {mean('blindMm2'):.0f} | {mean('pxPerMm2'):.1f} | {np.median([b['detailFine'] for b in block])*100:.2f}% |")
    lines+=['','## Earlier orbit comparison','','One earlier portrait-only request per person, without matched seeds. This gives context for magnitude only.','',
            '| Person | Diagonals | Left / right profiles | Above | Below | Lighting |',
            '| --- | ---: | ---: | ---: | ---: | --- |']
    for name in PEOPLE:
        prior=read(HERE.parent/'78-depth'/name/'coverage.json')['attempts']['orbit']
        assert prior['inputs']==shots[key('fixed',name,137)][0]['inputs']
        a=prior['ring']['azimuth']
        top,bottom=[prior['views'][z]['pose'][4] for z in ('above','below')]
        state="blocked" if prior['colourBlocked'] else "clear"
        lines.append(f"| [{name}](../78-depth/{name}/coverage.json) | {a[1]:.1f}° / {360-a[-1]:.1f}° | {a[2]:.1f}° / {360-a[6]:.1f}° | {top:.1f}° | {bottom:.1f}° | {state} |")
    return lines


def plate(shots,name,method):
    # No image is enhanced or warped. Each contact sheet cell fits its own tile.
    bg=(20,28,33)
    ink=(240,240,235)
    mint=(151,220,207)
    gold=(247,186,126)
    cells=(0,1,2,8,9)
    cols=['Front','Diagonal','Profile','Crown','Underside']
    width=370
    height=423
    pic=Image.new('RGB',(width*5+62,147+height*4),bg)
    title='Fixed camera' if method=='fixed' else 'Turntable with vertical cameras'
    label(pic,(24,19),name.capitalize()+'   /   '+title,36,ink,'bold')
    label(pic,(24,67),'Same portrait across four independent calls. Angles are estimated from the images.',21,mint)
    for i,c in enumerate(cols):
        label(pic,(26+i*width,112),c,20,ink,'bold')
    for j,s in enumerate(SEEDS):
        k=key(method,name,s)
        row,rec=shots[k]
        top=146+j*height
        with Image.open(BANK/k/'preview.jpg') as im:
            ratio=im.width/rec['size'][0]
            text='Colour blocked' if row['colourBlocked'] else 'Colour clear'
            for i,c in enumerate(cells):
                x=24+i*width
                x0,y0,x1,y1=rec['cells'][c]['crop']
                image=im.crop(tuple(round(a*ratio) for a in (x0,y0,x1,y1)))
                image.thumbnail((width-8,height-54),Image.Resampling.LANCZOS)
                ImageDraw.Draw(pic).rectangle((x,top,x+width-9,top+height-55),fill='white')
                pic.paste(image,(x+(width-8-image.width)//2,top+(height-54-image.height)//2))
                pose=row['views'][DENSE[c]]['pose']
                deg=pose[4] if c>=8 else -pose[3]
                txt=f'Seed {s}    {text}' if i==0 else f'{deg:.1f}°'
                if row['views'][DENSE[c]]['registration'].get('flags'):
                    txt+='   Uncertain'
                label(pic,(x,top+height-45),txt,19,gold if i==0 and row['colourBlocked'] else mint,'bold')
    pic.save(HERE/(name+'-'+method+'.jpg'),quality=94,subsampling=0)


def eye_check(shots):
    eyes=[]
    for m in METHODS:
        for name in PEOPLE:
            for seed in SEEDS:
                k=key(m,name,seed)
                e=read(HERE/k/'spacing.json')
                assert e['sha256']==shots[k][0]['sha256']
                for v in ('left45','right45'):
                    r=e['views'][v]
                    eyes.append(dict(method=m,name=name,seed=seed,view=v,**r['ratio'],
                                     yawIfRigid=r['angle']['centres']))
    csvfile('spacing.csv',eyes)
    text=['','## Direct eye spacing check','','Measure the distance between the two eye centres, each the midpoint of the two lid corners. Divide the diagonal spacing by front spacing from the same sheet. For level orthographic cameras, one magnification and an eye line parallel to the front image, the ratio at 45° would be cos(45°) or 70.7%. The calculation needs no mesh. A wider ratio could result from a shallower turn, local facial distortion or a larger head in the second cell. Landmark detection also has error. [Individual ratios and alternate landmarks](spacing.csv).','',
        '| Person | Method | Mean across all eight diagonals | Range |','| --- | --- | ---: | ---: |']
    for name in PEOPLE:
        for m in METHODS:
            z=[e['centres'] for e in eyes if e['name']==name and e['method']==m]
            text.append(f"| {name} | {m} | {100*np.mean(z):.1f}% | {100*min(z):.1f}–{100*max(z):.1f}% |")
    return text


def diagram(shots):
    # Display original pixels at one magnification within each row.
    from turnaround.capture import plate as source
    bg=(18,26,32)
    ink=(240,240,235)
    mint=(130,231,211)
    gold=(254,192,103)
    w,h=560,465
    pic=Image.new('RGB',(3*w+88,2*h+246),bg)
    title='Why the diagonals look too frontal'
    label(pic,(24,18),title,38,ink,'bold')
    label(pic,(24,75),'Hybrid cameras, seed 137. Eye spacing should fall to 70.7% at 45° if the head is rigid and the scale stays fixed.',24,ink)
    labels=['Front','Requested left 45°','Requested right 45°']
    draw=ImageDraw.Draw(pic)
    for i,c in enumerate(labels):
        label(pic,(24+i*(w+20),139),c,25,ink,'bold')
    for j,name in enumerate(PEOPLE):
        k=key('hybrid',name,137)
        e=read(HERE/k/'spacing.json')
        rec=shots[k][1]
        with Image.open(source(BANK/k)) as sheet:
            pitch=e['widths']['front']['centres']
            for i,v in enumerate(('front','left45','right45')):
                x=24+i*(w+20)
                y=188+j*(h+20)
                idx=DENSE.index(v)
                im=sheet.crop(rec['cells'][idx]['crop'])
                p=np.array(e['centres'][v])
                width=e['widths'][v]['centres']
                sc=272/pitch
                mid=p.mean(0)
                ht=h-63
                bounds=np.rint(np.r_[mid-np.array([w/2,ht*.42])/sc,mid+np.array([w/2,ht*.58])/sc]).astype(int)
                assert bounds.min()>=0 and bounds[2]<=im.width and bounds[3]<=im.height
                crop=im.crop(tuple(bounds)).resize((w,ht),Image.Resampling.LANCZOS)
                pic.paste(crop,(x,y))
                X=x+w//2
                Y=y+42
                for a,b in (p-mid)*sc:
                    draw.line((X+a,Y+6,X+a,y+ht*.42+b-20),fill=bg,width=3)
                for yy,length,col in [(Y,width*sc,mint),(Y+25,272/np.sqrt(2),gold)]:
                    if i==0 and col==gold:
                        continue
                    draw.rounded_rectangle((X-length/2-3,yy-5,X+length/2+3,yy+5),radius=4,fill=bg)
                    draw.line((X-length/2,yy,X+length/2,yy),fill=col,width=5)
                label(pic,(x,y+ht+12),f'{name.capitalize()}     {100*width/pitch:.1f}% of front',23,mint,'bold')
    label(pic,(24,pic.height-50),'Green shows measured spacing.',23,mint,'bold')
    label(pic,(476,pic.height-50),'Gold shows expected spacing at 45°.',23,gold,'bold')
    pic.save(HERE/'eye-spacing.jpg',quality=95,subsampling=0)


if __name__=='__main__':
    shots=audit()
    rows,pairs=tables(shots)
    lines=summary(shots)+eye_check(shots)+surface_summary(shots,rows)
    (HERE/'measurements.md').write_text('\n'.join(lines)+'\n')
    for method in METHODS:
        for name in PEOPLE:
            plate(shots,name,method)
    diagram(shots)
    print('Verified',len(shots),'receipts,',len(rows),'views,',len(pairs),'pairs')

