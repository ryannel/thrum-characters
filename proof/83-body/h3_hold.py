"""Compare ordered runs on exactly the same never-fitted cameras."""
from h3_closure import read_build, read_mesh, HOME, Cache, encode, atomic, key


def common(record):
    identity = record.get("sequence",record.get("closure"))
    if not identity or not identity["control"]:
        raise ValueError("This trial has no independent photographs")
    names = identity["control"]
    frames = [f for f in record["frames"] if f["name"] in names]
    jobs = {f['job'] for f in frames}
    images = {record['inputs'][j] for j in jobs}
    fitted = {record['inputs'][f['job']] for f in record['frames'] if f['used']}
    if [f['name'] for f in frames]!=names or len(images)!=len(names) or images & fitted:
        raise ValueError("A check camera entered the solver or repeats another photograph")
    return dict(subject=record['subject'],span=record['span'],units=record['units'],
                inputs={j:record['inputs'][j] for j in sorted(jobs)},frames=frames)


def compare(builds, home=HOME):
    cache = Cache(home,False)
    rows = {name:read_build(home,k) for name,k in builds.items()}
    if not rows or len(set(builds.values()))!=len(rows):
        raise ValueError("Choose distinct trials")
    capture = common(next(iter(rows.values())))
    if any(common(row)!=capture for row in rows.values()):
        raise ValueError("Cannot compare observations from different cameras or recordings")
    calibration = key(capture)
    results = {}
    for label,row in rows.items():
        read_mesh(home,row)
        stages = {f['name']:row['stats']['views'][f['name']] for f in capture['frames']}
        used = [f['name'] for f in row['frames'] if f['used']]
        result = {k:v for k,v in row.items() if k not in ('closure','sequence','diagnostic','parent')}
        result.update(subject=row['subject'].removesuffix('-sequence')+'-checks',
            title="Orla · Unused photographs",label=label,stage='check-'+key([builds[label],label])[:16],
            calibration=calibration,registration=calibration,frames=capture['frames'],
            stats=dict(row['stats'],views=stages),trial=builds[label],fitOrder=used,
            decision="These photographs were excluded from the shape solve. They share one estimated camera per view across both trials. The depth origin is inferred.",
            note="Fit order · "+" → ".join(used))
        k = cache.blob(encode(result),'json').split('.')[0]
        entry = dict({name:result[name] for name in ('subject','title','task','stage','label','registration','calibration')},key=k)
        atomic(home/'review/catalog'/(k+'.json'),encode(entry))
        results[label] = k
    return results
