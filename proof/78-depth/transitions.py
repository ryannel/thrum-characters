"""Count both directions of change, even where an unchanged net masks cancellation."""
import sys
import csv
from common import HERE,read,sha,np,save
from depth import evaluate
from clay import score
from compare import BANDS,check_export,surfaces
from render import Source,SUFFIX
from native_peers import codes,policy
from additional import records
from turnaround.fields import measurement
from report import order

COLUMNS = ['camera','from','to','band','region','population','valid','unchangedGood','unchangedBad',
           'newlyGood','newlyBad','near','far','missing','largestNear','largestFar','largestMissing',
           'sourceMissing']


def compare(a,b,mask,limit):
    before,after = abs(a)<=limit,abs(b)<=limit
    gained = mask & ~before & after
    lost = mask & before & ~after
    near = lost & (b>limit)
    far = lost & (b< -limit)
    missing = lost & ~np.isfinite(b)
    assert np.array_equal(near|far|missing,lost)
    return gained,lost,near,far,missing


def rows(cam,model,method,band,ref,trial,obs,groups,a,b,*,areas):
    limit = ref[band]['tolerance']
    assert limit==trial[band]['tolerance']
    gain,lost,near,far,missing = compare(a,b,obs.valid,limit)
    changed = (gain,lost,near,far,missing)
    before = abs(a)<=limit
    if model=='reserve' or method=='reserve':
        assert not missing.any()
    slices = {'whole':((0,0),np.s_[:,:],obs.valid)}
    if band=='depth':
        slices.update({k:v for k,v in areas.items() if v is not None})
    for region,(origin,crop,selection) in slices.items():
        prev,new = [r[band] if region=='whole' else r['regions'][region][band] for r in (ref,trial)]
        # Regional cards include source omissions as failures. A transition
        # requires a measurement. Reconcile both denominators explicitly.
        omissions = int((selection&~obs.valid[crop]).sum())
        if region!='whole':
            assert omissions==ref['regions'][region]['sourceMissing']==trial['regions'][region]['sourceMissing']
        for label in ('all','supported'):
            choose = selection & (obs.valid[crop] if label=='all' else groups[crop]==1)
            n = int(choose.sum())
            if not n:
                continue
            g,l,r,f,m = [c[crop]&choose for c in changed]
            pre = int((before[crop]&choose).sum())
            post = int(((abs(b[crop])<=limit)&choose).sum())
            up,down = int(g.sum()),int(l.sum())
            assert post-pre==up-down and r.sum()+f.sum()+m.sum()==down
            if label=='all':
                assert n+omissions==prev['valid']==new['valid'],(cam,model,method,region,band)
                assert prev['agreeing']==pre and new['agreeing']==post,(cam,model,method,region,band)
            big = [evaluate.patches(v)['largest'] if v.any() else 0 for v in (r,f,m)]
            yield [cam,model,method,band,region,label,n,pre-down,n-pre-up,up,down,
                   int(r.sum()),int(f.sum()),int(m.sum()),*big,
                   (ref['sourceMissing'] if region=='whole' else omissions) if label=='all' else '']


def raw_fields(s,k,label,obs,geometries,limits):
    record = s.report(label,k)
    if 'archive' not in record:
        if label not in geometries:
            geometries[label] = s.fixture.geometry(check_export(s.name,label))[0]
        h,_,z = obs.render(*geometries[label])
        stats,fields = evaluate.evaluate(obs,h,z,record['depth']['tolerance'],
            bands=score.band_spec(limits,s.fixture.span))
        assert all(stats[b]==record[b] for b in BANDS)
        return record,fields
    path = surfaces(s.name,s.target,label,k)
    assert sha(path)==record['archive']['sha256']
    with np.load(path,allow_pickle=False) as rec:
        return record,{b:rec[SUFFIX[b]] for b in BANDS}


def run(name,kind):
    s = Source(name,kind)
    reference = HERE/name/(kind+'-peers.json')
    evidence = read(reference)
    assert evidence['settings']==policy(name,kind)
    raw = 'ten' if kind=='saved' else 'direct'
    if kind=='saved':
        pairs = [('disabled','legacy'),('legacy',raw),('off','four'),('off',raw),
                 ('four','ring'),('four','poles'),('four',raw),('ring',raw),('poles',raw)]
    else:
        pairs = [('directOff','directFour'),('directOff',raw),('directFour',raw)]
    pairs.append(('solo','direct'))
    extra = {}
    paths = {m:sha(check_export(name,m)) for m in sorted({m for p in pairs for m in p}|{raw+'-checked'})}
    meshes = {}
    limits = read(HERE/'tolerances.json')['limits']
    for method in ('reserve','hull'):
        file,report,_,_ = records(name,kind,method)
        assert report['evidence']==sha(s.native/'registration.json')
        extra[method] = s.fixture.geometry(file)[0],report
        paths[method] = sha(file)
    results = HERE/name/(kind+'-transitions.csv')
    total = 0
    with results.open('w',newline='') as dest:
        writer = csv.writer(dest,lineterminator='\n')
        writer.writerow(COLUMNS)
        for k in order(kind):
            obs = measurement(s.native,k,s.raw)
            areas = score.windows(obs,s.fixture,s.domain(k)[0])
            group = codes(name,kind,k,evidence)
            assert np.array_equal(obs.valid,group!=255)

            def stream():
                needed = [p for p in pairs if kind=='direct' or p!=('solo','direct') or k=='front']
                pending = sum((list(p) for p in needed),[])+[raw,raw+'-checked']
                cache = {}
                def resolve(m):
                    if m not in cache:
                        cache[m] = raw_fields(s,k,m,obs,meshes,limits)
                    pending.remove(m)
                    return cache[m] if m in pending else cache.pop(m)
                for x,y in needed:
                    yield x,y,resolve(x),resolve(y)
                label = raw+'-checked'
                a = resolve(label)
                yield raw,label,resolve(raw),a
                assert not pending and not cache
                for m,(geo,report) in extra.items():
                    h,_,z = obs.render(*geo)
                    card = report['views'][k]
                    stats,fields = evaluate.evaluate(obs,h,z,card['depth']['tolerance'],
                        bands=score.band_spec(report['limits'],s.fixture.span))
                    assert all(stats[b]==card[b] for b in BANDS)
                    yield label,m,a,(card,fields)
                    label,a = m,(card,fields)
            for x,y,(first,prev),(last,now) in stream():
                for band in BANDS:
                    for data in rows(k,x,y,band,first,last,obs,group,prev[band],now[band],areas=areas):
                        writer.writerow(data)
                        total += 1
            print(name,kind,k,total,'rows',flush=True)
    save(HERE/name/(kind+'-transitions.json'),dict(assets=paths,program=sha(HERE/'transitions.py'),
           groups=sha(reference),table=sha(results),rows=total))


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
