"""Studio's independent stills and the two archived Orla design requests."""
import re
import h3_drive_plan as d

BANK = d.ROOT / ".cache/references82"
RECIPES = {
    "sheet": ("character-sheet/portrait-extreme", "2c28f5c39a08a79f77c65b4940e5f09537ad41015c3ace8fffee00cac4ea9526", d.h3.DESIGN),
    "heads": ("face-sheet/portrait", "7044c59e8525c3c358cc50c9e620c8c119d91a6594d3f95eb3daef80a7561acd",
              "34966a420e22b5c97c76579de52cab224b2a7462fd2070109a7623003c928424"),
}
PORTRAIT = "293a6dbd26e9acee47712eed70c190d83e76ea7c0e010e10c69b16a90d1ec047"
HEAD = "bea7a9b88b037bb453b60b74965cf45cf1a730e14f1cdb049f8adbf5992de5b7"
NAMES = {"portrait":"Original portrait", "sheet":"Approved four views", "head":"Dedicated head · front",
         "heads":"Dedicated head sheet", "crop":"Face from approved sheet"}
SIZES = {"Portrait":d.SIZES,
         "Square":dict(draft=(2048,2048),reference=(4096,4096),detail=(6912,6912)),
         "Wide":dict(draft=(3072,1312),reference=(6144,2624),detail=(10528,4512))}
KINDS = {"head":"Headshot","sheet":"Four views","custom":"Custom image"}


def original(key):
    if key == "portrait":
        path, digest = d.ROOT/"sources/orla/concept.png", PORTRAIT
    elif key == "head":
        path, digest = BANK/"review"/(HEAD+".png"), HEAD
    elif key == "crop":
        return d.assets("sheet")[1]
    elif key in RECIPES:
        folder, _, digest = RECIPES[key]
        path = BANK/"inputs/orla"/folder/"image.png"
    elif key.startswith("picture:"):
        return d.reference("picture", key.removeprefix("picture:"))
    elif key.startswith("drive_image_"):
        d.verified(key)
        return d.folder(key)/"image.png"
    else:
        return d.reference("face",key)
    if path.is_symlink() or d.h3.digest(path) != digest:
        raise ValueError("Restore the original " + NAMES[key])
    return path


def recipe(key):
    folder, digest, output = RECIPES[key]
    path = BANK/"inputs/orla"/folder
    request = path/"submission.json"
    if d.h3.digest(request) != digest:
        raise ValueError("The archived prompt has changed")
    data = d.read(request)
    if data["input"] != PORTRAIT or d.read(path/"outcome.json")["sha256"] != output:
        raise ValueError("Check original portrait and sheet")
    return data


def as_face(key):
    source = original(key)
    digest = d.h3.digest(source)
    d.put(d.HOME/"references/face"/(digest+".png"),source.read_bytes())
    return digest


def plan(kind, prompt, refs, shape, resolution, seed, source="image", view="image", *, saved=None):
    """Seal the ordered files. Revalidation reads the copies in the take itself."""
    d.locks()
    if (kind not in KINDS or shape not in SIZES or resolution not in d.SIZES or
            view != "image" or source != "image" or type(seed) is not int):
        raise ValueError("Check image format and recipe")
    if not 0 <= seed < 2**31:
        raise ValueError("Choose an image seed between 0 and 2147483647")
    if (not isinstance(prompt,str) or not prompt.strip() or len(prompt)>12000 or
            not isinstance(refs,list) or len(refs)>3 or any(not isinstance(k,str) for k in refs)):
        raise ValueError("Add a prompt and up to three optional pictures")
    if any(int(i) not in range(1,len(refs)+1) for i in re.findall(r"<Picture (\d+)>",prompt)):
        raise ValueError("A picture number has no input. Add the picture or edit the prompt.")
    if re.search(r"\b(nude|nudity|naked|topless|unclothed|bottomless|undress\w*|underage)\b",prompt,re.I):
        raise ValueError("Use a clothed adult character or a headshot")
    args = dict(view=view,source=source,kind=kind,prompt=prompt,refs=refs,shape=shape,resolution=resolution,seed=seed)
    names = [f"ref{i+1}.png" for i in range(len(refs))]
    paths = [d.folder(saved)/"inputs"/k for k in names] if saved else [original(k) for k in refs]
    inputs = {k:d.h3.digest(p) for k,p in zip(names,paths,strict=True)}
    spec = dict(view=view,source=source,guides=names,prompt=prompt,size=list(SIZES[shape][resolution]),
                sampler="lcm",seed=seed)
    files = {f:d.h3.digest(d.h3.HERE/f) for f in d.WORKER} if not saved else d.read(d.folder(saved)/"plan.json")["files"]
    if set(files)!=set(d.WORKER):
        raise ValueError("Check the installed worker")
    key = d.graph_hash(dict(options=args,inputs=inputs,files=files,schema=d.SCHEMA))
    name = "drive_image_" + key[:16]
    result = dict(schema=d.SCHEMA,job=name,options=args,anchor=None,calls=1,retries=0,study=spec,inputs=inputs,
                  graph=d.graph_hash(d.graph_for(name,spec)),files=files)
    if saved:
        if name!=saved or result!=d.read(d.folder(saved)/"plan.json"):
            raise ValueError("Changed image plan or pictures")
        return result
    for k,path in zip(names,paths,strict=True):
        d.put(d.folder(name)/"inputs"/k, path.read_bytes())
    d.put(d.folder(name)/"plan.json",d.encode(result))
    return d.signed_plan(name)
