"""One offline replay from the signed local files to the two shared viewers.

No prompt construction, model downloads, GPU credentials or provider clients.
--candidate leaves a proposed index in the private work area. Only a
reviewed, committed index can be restored by the default command.
"""
import argparse
import json
import os
import time
from statistics import mean

import h3_body
import h3_choice
import h3_closure
import h3_conflict
import h3_hold
import h3_local
import h3_material
import h3_publish
import h3_regions
import h3_replay
import h3_sensors
import h3_sequence
import h3_verify
from h3_publish import bank, INDEX
from h3_sequence import HERE, HOME, OUTPUT, RAW, digest, read, encode, atomic, key

CONTRACT = HERE / 'orla-study.json'
PIN = HERE / 'orbit-report.json'
RUN = OUTPUT / "orbit"
STUDY = "orbitSelected"
URL = "http://127.0.0.1:5204/references/?orbit="


def validate(cfg):
    order = cfg['order']
    n = cfg['selected']
    if (cfg["schema"]!=1 or cfg["subject"]!="orla-orbit.json" or
            len(order)!=10 or len(set(order))!=10 or order[0]!="front" or
            len(cfg['alternative'])!=10 or sorted(order)!=sorted(cfg["alternative"]) or
            cfg["alternative"][0]!="front" or not 4<=n<10 or
            set(order[:n])!=set(cfg["alternative"][:n])):
        raise ValueError("Check the two capture orders and the comparison prefix")
    if len(cfg["checks"])!=4 or len(set(cfg["checks"]))!=4:
        raise ValueError("Provide four different unused images")
    if not set(cfg["native"])>={STUDY,"orbitAudit"}:
        raise ValueError("Both original and unused views must be inspectable")
    return n


def sources(cfg,book):
    """Fingerprint every raw channel and each supplementary prediction."""
    subject = read(HERE/cfg['subject'])
    pins = book['files']
    trial = h3_sequence.run(subject,pins,cfg['profile'],order=cfg['order'],held=cfg['checks'],dry=True)
    jobs = trial["order"]+cfg["checks"]
    for job in jobs:
        h3_body.describe(job,pins)
    supplements = read(HERE/'h3-sensors.json')
    planned = h3_sensors.plan(RAW,trial['order'],pins)
    for job,plan in planned.items():
        if h3_sensors.check(RAW/job,plan)!=supplements[job]:
            raise ValueError("Changed detail prediction for "+job)
    assets = {j:{f:pins[j][f] for f in h3_body.PINS} for j in jobs}
    return key(dict(contract=cfg,subject=subject,sources=assets,
                    tiles={j:supplements[j] for j in planned}))


def originals(cfg,book,restore):
    """A missing gallery is recoverable from the saved private inputs."""
    pins = {k:book['published'][k] for k in cfg['native']}
    try:
        h3_replay.verify(pins)
    except (OSError,ValueError):
        if not restore:
            raise
        groups = [k for k in pins if k in book["groups"]]
        h3_publish.publish(book,only=groups)
        for name in pins:
            if name in book["nativeWindows"]:
                h3_local.windows(name,None)
        h3_replay.verify(pins)
    return pins


def build_order(cfg,book,label):
    order = cfg[label]
    subject = read(HERE/cfg['subject'])
    reference = h3_sequence.reference_for(subject,book,order)
    if reference!=book["published"][STUDY]:
        raise ValueError("Wrong pinned camera bank")
    series = h3_sequence.run(subject,book['files'],cfg['profile'],order=order,
                             held=cfg['checks'],reference=reference)
    atomic(RUN/(label+'.json'),encode(series))
    return series


def ids(series):
    return [series["builds"][stage["log"]["view"]] for stage in series["stages"]]


def close(series,settings,counts,label):
    closed = h3_closure.build(series,counts,settings)
    atomic(RUN/(label+'.json'),encode(closed))
    return {i:closed["stages"][str(i)]["build"] for i in counts}


def metric(row):
    return [round(v,6) for v in (row['iou'],row['depth']['within'],row['angle']['within'])]


def score(token):
    r = h3_closure.read_build(HOME,token)
    checks = h3_hold.common(r)['frames']
    stats = r['stats']
    scores = [metric(stats['views'][f['name']]) for f in checks]
    item = dict(build=token,checks=scores,average=[round(mean(col),6) for col in zip(*scores)],
                front=metric(stats["views"]["Front"]),components=stats["topology"]["components"],
                triangles=stats["topology"]["triangles"])
    if 'closure' in r:
        d = r['diagnostic']
        item.update(lost=d['changed']['Front']['lost'],medianMm=round(d['changed']['Front']['medianMm'],3),
                    euler=d['audit']['euler'],supplied=stats['supplied'])
    else:
        stage = r['diagnostic']['stage']
        view = stage['view']
        item.update(incoming=metric(stats["views"][view]),view=view,added=stage['after'].get('gained',0))
    return item


def flags(frame,native):
    """Review triggers, never a technical pass or proof of a pigment imprint."""
    def delta(a,b):
        return abs((a-b+180)%360-180)
    reasons=[]
    if delta(frame['angle'][0],frame['target'][0])>5:
        reasons.append('Yaw differs by over 5°')
    if abs(native['rangeAxes']['pitch']-frame['angle'][1])>5:
        reasons.append('Range pitch differs by over 5°')
    if native['turnCheck']['status']!='Consistent spans':
        reasons.append('Head and body rotation')
    if native.get('light',{}).get('flag'):
        reasons.append('Light imbalance')
    if not native.get('edge'):
        reasons.append('Missing edge samples')
    elif any(x['ratio']>1.25 for x in native["edge"]):
        reasons.append('Check blue boundary')
    return reasons


def cameras(token,bank_id):
    all_frames = h3_closure.read_build(HOME,token)["frames"]
    live = read(bank.REVIEW/(bank_id+'.json'))["frames"]
    result=[]
    for f in all_frames:
        if not f['used']:
            continue
        row = live[f['name']]
        job = f['job']
        if job!=row['job'] or row['source']!=digest(RAW/job/'image.png'):
            raise ValueError("Wrong native capture "+job)
        def elapsed(file):
            return sum(read(RAW/job/file)['seconds'].values())
        result.append(dict(name=f['name'],job=job,angle=f['angle'],target=f['target'],size=row['size'],
            seconds=[round(v,3) for v in (row['seconds'],elapsed('fields.json'),elapsed('tiles.json'))],
            edge=row['edge'],pitch=row['rangeAxes']['pitch'],warnings=flags(f,row)))
    return result


def studies(series,ref,build):
    # Reuse the same selected mesh for all 1024 visibility tests.
    choice,images = h3_choice.inspect(series,build,paint=True)
    links = {"orbitSubset":h3_choice.publish("orbitSubset",ref,series,choice,images)}
    conflicts,layers = h3_conflict.compare(series)
    links["orbitConflicts"] = h3_conflict.publish("orbitConflicts",ref,conflicts,layers)
    for name,pairs,label,source in (
        ("orbitSamples",[("Front","L 45"),("Rear","R 135")],"Original photos",STUDY),
        ("orbitChecks",[("Front","Check 1 · L 45"),("Rear","Check 4 · L 135")],"Unused obliques","orbitAudit"),
    ):
        links[name] = h3_material.ordered(name,build,pairs,label+" · skin",source)
    return links


def restore_aliases(primary,alternative,n):
    trials = {"Obliques first":alternative[str(n)]["build"],
              "Profiles first":primary[str(n)]["build"]}
    return h3_hold.compare(trials)


def verify_surface(data):
    ordered = [v['build'] for v in data['locked']]
    proof = h3_verify.audit(ordered)
    first = proof['retained']['Front@1']
    if (data["locked"][0]['front'][0]!=1 or not first['count'] or not first['empty'] or
            data["locked"][0]["components"]!=1):
        raise ValueError('Hollow front is incomplete or empty')
    print("Verified",proof["rays"],"rays across",proof["stages"],"stages",flush=True)
    for entries in (data['closed'],data['detail']):
        for item in entries.values():
            h3_verify.closure(item['build'],ordered,proof)
    return dict(rays=proof["rays"],occupied=first["count"],empty=first["empty"],
                double=proof["retained"]["Front@2"]["count"],digest=key(proof))


def assemble(cfg,book,source,native):
    n = validate(cfg)
    records = {}
    for branch in ("order","alternative"):
        series = build_order(cfg,book,branch)
        coarse = close(series,cfg['coarse'],list(range(4,11)),branch+'-closed')
        detailed = close(series,cfg['local'],[n,10] if branch=='order' else [n],branch+'-detail')
        output = records[branch] = dict(locked=[score(i) for i in ids(series)],
            closed={str(k):score(v) for k,v in coarse.items()},detail={str(k):score(v) for k,v in detailed.items()})
        output['verified'] = verify_surface(output)
        if branch=='order':
            native.update(studies(series,native[STUDY],detailed[n]))
            capture = cameras(ids(series)[-1],native[STUDY])
            regions = h3_regions.report({'coarse':coarse[n],'six':detailed[n],'ten':detailed[10]})
    aliases = restore_aliases(records["order"]["detail"],records["alternative"]["detail"],n)
    return dict(schema=1,subject="orla",status="development",source=source,contract=cfg,
                studies=native,regions=regions,aliases=aliases,cameras=capture,**records)


def check_run(report,cfg,source):
    if (report['schema']!=1 or report['source']!=source or report['contract']!=cfg
            or report['subject']!='orla' or report['status']!='development'):
        raise ValueError("Wrong pinned orbit evidence")
    h3_replay.verify(report['studies'])
    for branch in ("order","alternative"):
        result = report[branch]
        if result['verified']!=verify_surface(result):
            raise ValueError("Changed locks in "+branch)
        for group in (result['locked'],result['closed'].values(),result['detail'].values()):
            for row in group:
                if score(row["build"])!=row:
                    raise ValueError("Stale camera scores")
        frames = h3_closure.read_build(HOME,result["locked"][-1]["build"])["frames"]
        if ([f['job'] for f in frames[10:]]!=cfg['checks'] or
                [f['job'] for f in frames[:10]]!=[r['job'] for r in h3_sequence.inputs(
                    read(HERE/cfg['subject']),read(INDEX)['files'],cfg[branch])]):
            raise ValueError("Incompatible check photos or ordering")
    n = str(cfg["selected"])
    for label,branch in (("Obliques first","alternative"),("Profiles first","order")):
        row = h3_closure.read_build(HOME,report['aliases'][label])
        trial = report[branch]["detail"][n]["build"]
        parent = h3_closure.read_build(HOME,trial)
        if row["trial"]!=trial or row['frames']!=h3_hold.common(parent)['frames'] or row['glb']!=parent['glb']:
            raise ValueError("Changed comparison camera or surface")
    return True


def main():
    os.environ["THRUM_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan",action="store_true",help="Only read public configuration")
    mode.add_argument("--check",action="store_true",help="Verify all pinned bytes and re-rasterise the exported GLBs")
    mode.add_argument("--candidate",action="store_true",help="Build a proposed review without overwriting tracked pins")
    args = parser.parse_args()
    start = time.perf_counter()
    cfg,book = read(CONTRACT),read(INDEX)
    n = validate(cfg)
    print("Offline · zero AI calls, downloads, retries and rentals",flush=True)
    if args.plan:
        print("Two ordered trials, each with a front and nine additions. Four checks shared.")
        print("Two GLB audits, 14 coarse and three local closures, colour, pose and skin reports.")
        print("Compare",n,"against ten. Every mesh uses the original body photographs.")
        print(json.dumps(cfg,indent=2))
        return
    signature = sources(cfg,book)
    native = originals(cfg,book,not args.check)
    if args.check:
        token = read(PIN)["report"]
        report = read(h3_replay.verify_blob(bank.REVIEW,token+'.json'))
        check_run(report,cfg,signature)
    else:
        report = assemble(cfg,book,signature,native)
        h3_replay.verify(report['studies'])
        cache = bank.Cache(bank.BANK,False)
        token = cache.blob(encode(report),'json').split('.')[0]
        index = dict(schema=1,report=token,source=signature)
        atomic(RUN/'orbit-report.json',(json.dumps(index,indent=2,sort_keys=True)+'\n').encode())
        if not args.candidate and read(PIN)!=index:
            raise ValueError("Replay changed. Review the proposed report and preserve the original pin.")
    if not args.candidate:
        if read(PIN)!=dict(schema=1,report=token,source=signature):
            raise ValueError("Wrong orbit signature")
        # A reviewed extension can be the gallery entry while this original
        # experiment remains separately shareable and replayable.
        extension=HERE/'orbit-shortlist.json'
        accepted={token}
        if extension.exists() and read(extension).get('parent')==token:
            candidate=read(extension)['report']
            if (bank.REVIEW/(candidate+'.json')).is_file():
                extra=read(h3_replay.verify_blob(bank.REVIEW,candidate+'.json'))
                if extra.pop('shortlist',{}).get('parent')==token and extra==report:
                    accepted.add(candidate)
        if args.check:
            if read(bank.REVIEW/'catalog.json')['orla']['h3-'+STUDY].get('results') not in accepted:
                raise ValueError("Run the offline replay to restore the gallery link")
        else:
            with bank.updating(bank.REVIEW/'catalog.json') as catalog:
                entry=catalog['orla']['h3-'+STUDY]
                if entry.get('results') not in accepted:
                    entry['results']=token
    print(URL+token,flush=True)
    print("Verified in",round(time.perf_counter()-start,1),"seconds",flush=True)


if __name__=="__main__":
    main()
