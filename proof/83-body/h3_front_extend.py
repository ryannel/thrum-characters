"""Append registered trials without scoring every previous million-vertex surface again.

Recompute the selected parent and require the complete report on that surface,
the inputs, the camera and every calibration statistic to match exactly.
"""
from h3_sample_review import read_build, BANK, Cache
from h3_sample_audit import sealed


def combine(parent, addition):
    """Expand only the per-method tables and verify all other data."""
    a,b = parent["front"],addition["front"]
    key = a["choice"]
    if (key not in b["order"] or b["choice"] not in b["order"] or
            set(a["order"])&set(b["order"])!={key} or b["choice"]==key or
            any(len(set(t["order"]))!=len(t["order"]) for t in (a,b))):
        raise ValueError("Check parent, new candidates and selection")
    tail = [name for name in b["order"] if name!=key]
    if dict(parent,front=None)!=dict(addition,front=None):
        raise ValueError("Different capture")
    result = dict(a,order=a["order"]+tail,choice=b["choice"])
    fixed = dict(a,order=[],choice=None),dict(b,order=[],choice=None)
    for field in ("methods","wider","balance","optics.charts","relief.methods","edges.models"):
        group,_,sub = field.partition(".")
        left,right = [t[group][sub] if sub else t[field] for t in (a,b)]
        if (set(left)!=set(a["order"]) or set(right)!=set(b["order"]) or left[key]!=right[key]):
            raise ValueError("Different "+key+" control in "+field)
        joined = dict(left,**right)
        result[group] = dict(a[group],**{sub:joined}) if sub else joined
        for t in fixed:
            t[group] = dict(t[group],**{sub:None}) if sub else None
    if fixed[0]!=fixed[1]:
        raise ValueError("Changed inputs or camera")
    return dict(parent,front=result)


def append(study, parent, extra, choice):
    """Require the new measurements to share one immutable source and camera."""
    original = read_build(BANK,parent["report"])
    key = parent["choice"]
    if original["front"]["choice"]!=key or key in extra:
        raise ValueError("Different or duplicated anchor")
    methods = {key:original["front"]["methods"][key],**extra}
    update = study.compare((),methods,dict.fromkeys(methods,study.contact),choice)
    if (dict(update,choice=key,methods={},report=None)!=dict(parent,methods={},report=None) or
            update["methods"][key]!=parent["methods"][key]):
        raise ValueError("The previous measured surface changed")
    result = combine(original,read_build(BANK,update["report"]))
    return dict(update,methods={**parent["methods"],**update["methods"]},
                report=sealed(Cache(BANK,False),result))
