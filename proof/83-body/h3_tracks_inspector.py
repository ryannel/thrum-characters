"""Show the four independent fronts and the existing joint result together."""
import argparse

import numpy as np

from h3_tracks_review import BASE, LABELS, PIN as SOURCE, HERE, read, front, atomic, encode
from h3_front_extend import combine, sealed, Cache, BANK, read_build
from h3_front_limits import current, areas, face_geometry, repeated_depth
from h3_front_observe import angle
from h3_sensor_file import check

PIN = "tracks-study.json"
REPORT = "tracks-error.json"
KEYS = (*LABELS,BASE)


def publish(pin,stats):
    source = read(HERE/"seams-fit.json")
    original = read_build(BANK,source["report"])
    study = read_build(BANK,pin["report"])
    if (source["source"]!=pin["source"] or source["samples"]!=pin["samples"] or
            pin["choice"]!=BASE or pin["methods"][BASE]!=source["methods"][BASE] or
            list(study["front"]["order"])!=[BASE,*LABELS]):
        raise ValueError("Check comparison inputs")
    # Use the same measurements for the historical camera controls. Only
    # the current five surfaces are offered as independent experiments.
    joined = combine(original,dict(study,front=dict(study["front"],choice="tightonly")))
    data = joined["front"]
    keys = ["previous","body","narrow","detail",*KEYS]
    data.update(choice=BASE,order=keys)
    for field in ("methods","wider","balance","optics.charts","relief.methods","edges.models"):
        group,_,sub = field.partition(".")
        table,name = (data[group],sub) if sub else (data,group)
        table[name] = {k:table[name][k] for k in keys}
    source = read(HERE/"seams-study.json")
    prior = read_build(BANK,source["report"])["front"]
    if (prior["methods"][BASE]["build"]!=data["methods"][BASE]["build"] or
            prior["optics"]["camera"]!=data["optics"]["camera"] or
            prior["nativeMaps"]["photo"]!=pin["source"] or prior["samples"]!=pin["samples"]):
        raise ValueError("Mismatched sensor inspector")
    data["tracks"] = dict(controls=KEYS,original=source["report"],errors=stats)
    report = sealed(Cache(BANK,False),joined)
    return dict(schema=1,report=report,source=pin["source"],samples=pin["samples"],
                comparison=pin["report"],choice=BASE,builds={k:data["methods"][k]["build"] for k in KEYS})


def quantiles(x):
    return np.percentile(x,[50,95,100]).round(5).tolist()


def measure(pin):
    d = current(BASE)
    view = d.view
    other = repeated_depth(d.solver,view)
    study = read_build(BANK,pin["report"])["front"]
    if d.receipt["photo"]!=pin["source"] or d.receipt["samples"]!=pin["samples"]:
        raise ValueError("Check source fields")
    out = {}
    seen = view.valid&d.mask
    for name in KEYS:
        item = study["methods"][name]
        row,mesh,support = front.restore(item)
        if (row["glb"]!=pin["methods"][name]["mesh"] or
                not np.array_equal(d.mesh.faces,mesh.faces) or not np.array_equal(d.support,support)):
            raise ValueError("Changed connectivity or support")
        chart = check(view,item,d.mask)
        if chart!=study["optics"]["charts"][name]:
            raise ValueError("Changed projected rays")
        hit,_,z = view.render(mesh.xyz,mesh.faces)
        normals = face_geometry(mesh.xyz,mesh.faces)[0]@view.camera.R.T
        f = np.zeros_like(z,dtype=float)
        f[seen] = angle(normals[hit[seen]],view.normal[seen])
        first = (z.astype(float)-view.z)*1000.
        repeat = (z.astype(float)-other)*1000.
        offset = np.median(first[seen])
        table = {}
        for region,window in areas(view.z.shape,d.fields):
            ok = window&seen
            delta = first[ok]
            table[region] = dict(count=int(ok.sum()),originalMm=quantiles(abs(delta)),
                medianBiasMm=round(float(np.median(delta)),5),shiftedMm=quantiles(abs(delta-offset)),
                repeatMm=quantiles(abs(repeat[ok])),normalDeg=quantiles(f[ok]))
        out[name] = dict(mesh=row["glb"],parts=table)
        if name!=BASE:
            out[name]["inputs"] = row["diagnostic"]["detail"]
        print(name,table["all"],flush=True)
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = read(HERE/SOURCE)
    stats = measure(base)
    result = publish(base,stats)
    for path,doc in [(PIN,result),(REPORT,stats)]:
        if args.check:
            if doc!=read(HERE/path):
                raise ValueError("Different separate fits")
        else:
            atomic(front.DEST/path,encode(doc))
    print("Depth and normal controls",result["report"])
