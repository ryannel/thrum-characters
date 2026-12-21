"""Review the exported, reloadable schematic block-in with independent colour labels."""
import argparse
from hashlib import sha256
import io
import cv2
import numpy as np
from PIL import Image
from h3_publish import bank, h3, NAMES
from form_source import ROOT, designs, base
from form_fit import FLOOR, HEIGHT, FRONT, SIDE, silhouette
from h3_block import VIEWS
from sculpt.evidence import orbit, iou
from sculpt.surface import Surface, unit
from raster import raster, interp

SCALE = 1.71/HEIGHT
CENTRE = 1.71/2
OFFSET = {"front": FRONT, "left45": 386., "left": SIDE, "rear": 384.}


def mesh(data,name):
    v=data[name]*[SCALE,-SCALE,SCALE]+[0,FLOOR*SCALE,0]
    q=data["faces"]
    # One subdivision of the schematic surface before projection.
    mat,faces=base.catmull(len(v),q)
    path=ROOT/(name+".glb")
    m=Surface(mat@v,base.triangles(faces),np.ones(mat.shape[0]))
    m.export(path,np.zeros(len(m.xyz)))
    result,_=Surface.reload(path)
    return result,h3.digest(path)


def project(m,view,capture):
    yaw,pitch=VIEWS[view]
    rot=orbit(yaw,pitch)
    v=(m.xyz-[0,CENTRE,0])@rot.T
    if capture:
        w,h=1024,1536
        scale= .91*h/1.71
        centre=np.array([w/2,h/2])
    else:
        w,h=765,1312
        scale=1/SCALE
        centre=np.array([OFFSET[view],FLOOR-HEIGHT*.5])
    pixels=v[:,:2]*[scale,-scale]+centre
    hit,b,z=raster(np.c_[pixels,v[:,2]],m.faces,w,h)
    fg=hit>=0
    n=np.zeros((h,w,3),np.float32)
    n[fg]=unit(interp(m.axes()@rot.T,m.faces,hit[fg],b[fg]))
    p=interp(m.xyz,m.faces,hit[fg],b[fg])
    return fg,n,z,p


def material(p,mode):
    # All optional labels are evaluated in object coordinates on the reloaded mesh.
    x,y,d=p.T
    t=FLOOR-y/SCALE
    front=d>0.
    if mode=="bands":
        paint = (t>318)&(t<786)
    elif mode=="labels":
        u=np.abs(x/SCALE)
        rear=np.clip((.025-d)/.064,0,1)
        upper=617-24*(u/103)**2-12*rear
        edge=744-1.10*u+rear*(1.10*u+9-34*((u-59)/71)**4)
        paint=(((u-58)**2+((t-433)*.97)**2<49**2)&front) | (
            (t>upper)&(t<edge)&(u<106+21*rear))
    else:
        paint=np.zeros(len(t),bool)
    return paint


def paint_form(fg,n,z,p,mode,guide=False):
    paint=material(p,mode)
    # Opaque, deliberately diagrammatic untextured teal surface.
    c=np.where(paint[:,None],[34,83,187],[174,174,174] if guide else [119,180,180])
    light=(.73+.27*np.maximum(0,n[fg,2])) if guide else (
        .53+.44*np.maximum(0,n[fg]@[.25,.4,.88])+.11*n[fg,2])
    rgb=np.full((*fg.shape,3),245,np.uint8)
    rgb[fg]=np.clip(c*light[:,None],0,255)
    return rgb


def small(images,path,cell=415):
    strip=np.concatenate(images,axis=1)
    im=Image.fromarray(strip)
    im.thumbnail((cell*len(images),900),Image.Resampling.LANCZOS)
    im.save(ROOT/path)


def preview():
    data=np.load(ROOT/"cage.npz",allow_pickle=False)
    images=[]
    for name in ("dressed","reference"):
        m,_=mesh(data,name)
        for k in ("front","left","left45","rear"):
            fg,n,z,p=project(m,k,name=="reference")
            images.append(paint_form(fg,n,z,p,"none"))
        small(images,name+".png",355)
        images=[]


def observation(cache, view, fg, rgb):
    spec, raw=designs.approved("orla")
    if spec["sha256"] != h3.DESIGN:
        raise ValueError("Check signed reference")
    with Image.open(io.BytesIO(raw)) as im:
        k=list(OFFSET).index(view)
        source=np.asarray(im.crop((round(k*im.width/4),0,round((k+1)*im.width/4),im.height)).convert("RGB"))
    if abs(source.shape[1]-fg.shape[1])>1:
        raise ValueError("Check panel crop")
    source=source[:,:fg.shape[1]]
    mask=silhouette(source)
    target=mask[290:1150]
    fit=fg[290:1150]
    # Keep the camera fixed. Exclude hair and shadows at ground contact.
    overlap=iou(target,fit)
    band=slice(355,743)
    diagnostic=rgb.copy()
    diagnostic[fg&~mask]=[231,126,56]
    diagnostic[mask&~fg]=[60,118,227]
    # Show the actual comparison band.
    diagnostic[[290,1149],::2]=[60,60,60]
    profile=None
    if view=="left":
        def leftmost(a):
            return np.argmax(a,axis=1)
        delta=leftmost(fg)-leftmost(mask)
        profile=dict(chest=round(float(np.median(delta[410:475])),1),
                     abdomen=round(float(np.median(delta[520:575])),1))
    return dict(design=bank.image(cache,source),difference=bank.image(cache,diagnostic)),dict(
        overlap=round(float(overlap),4),middle=round(float(iou(mask[band],fg[band])),4),
        held=view in ("left45","rear"),profile=profile)


def vector_map(fg,n,z):
    normal=np.clip(np.rint(n*127.5+127.5),0,255).astype("uint8")
    normal[~fg]=18
    depth=np.clip(np.rint(127.5+z*620),0,255).astype("uint8")
    depth[~fg]=18
    return normal,depth


def sha(array):
    return sha256(np.ascontiguousarray(array)).hexdigest()


def build(cache,mode,data):
    capture=mode=="reference"
    key={"reference":"form","dressed":"shape","initial":"rest"}[mode]
    title={"reference":"Mannequin · ten cameras","dressed":"Mannequin · adjusted","initial":"Mannequin · initial"}[mode]
    m,identity=mesh(data,mode)
    path=ROOT/(mode+".glb")
    asset=bank.Cache(bank.BANK.parent/"sculpt81",False).blob(path.read_bytes(),"glb")
    frames={}
    report={}
    for k in (VIEWS if capture else OFFSET):
        fg,n,z,p=project(m,k,capture)
        neutral=paint_form(fg,n,z,p,"none")
        normal,depth=vector_map(fg,n,z)
        images=dict(colour=bank.image(cache,neutral),normal=bank.image(cache,normal),depth=bank.image(cache,depth))
        record=dict(normal=sha(n[fg]),depth=sha(z[fg]),mask=sha(fg))
        h,w=fg.shape
        image=Image.fromarray(neutral)
        image.thumbnail((145,145),Image.Resampling.LANCZOS)
        f=dict(size=[w,h],crop=[0,0,w,h],images=images,thumb=bank.image(cache,np.asarray(image)),
               box=[0,0,w,h],form=True,angle=VIEWS[k])
        if capture:
            guide=paint_form(fg,n,z,p,"labels",guide=True)
            Image.fromarray(guide).save(ROOT/(k+"_form.png"))
            images["blocking"]=bank.image(cache,guide)
            f["box"]=list(cv2.boundingRect(fg.astype("uint8")))
            f["note"]="One reloaded 3D dummy. Switch the colour layer to change coverage. The camera, triangles, depth and normals stay fixed. All shape is an estimate."
            counts=[]
            for label in ("labels","bands"):
                new=paint_form(fg,n,z,p,label)
                images[label]=bank.image(cache,new)
                counts.append(int((new!=neutral).any(2).sum()))
            if min(counts)<=0 or counts[0]==counts[1]:
                raise ValueError("Expected distinct colour assignments")
            # Re-render from the saved mesh independently of the colour path.
            second,_=Surface.reload(path)
            mask2,n2,z2,_=project(second,k,capture)
            if not (np.array_equal(fg,mask2) and np.array_equal(n,n2) and np.array_equal(z,z2)):
                raise ValueError("Geometry changed on replay")
            f["changed"]=counts
            record.update(changed=counts,deltaDepth=0,deltaNormal=0,guide=h3.digest(ROOT/(k+"_form.png")))
            np.savez_compressed(ROOT/(k+"_rays.npz"),foreground=fg,normal=n[fg],depth=z[fg])
        else:
            extra,score=observation(cache,k,fg,neutral)
            images.update(extra)
            f["score"]=score
            record["score"]=score
            f["note"]=("Withheld from fitting. " if score["held"] else "Used to estimate proportions. ")+(
                "Blue is missing outline, orange is extra. The middle score includes arms over clothing. The same stance and hair cannot be assumed.")
        frames[NAMES[k]]=f
        report[k]=record
    result=dict(name="orla",role="h3-"+key,kind="body",h3Study=title,form=True,frames=frames,
                inputs=dict(design=h3.DESIGN,mesh=identity,asset=asset),stats={},views=list(frames),
                finding="Unrigged shape hypothesis. The head comes from HM08. Camera and geometry are prescribed.")
    ident=cache.blob(bank.encode(result),"json").split(".")[0]
    print(key,ident,flush=True)
    return key,dict(title=title,key=ident,views=list(frames),kind="body"),dict(
        key=ident,mesh=identity,topology=m.topology(),views=report)


def publish():
    receipt=bank.read(ROOT/"cage.json")
    pinned=bank.read(h3.HERE/"form-summary.json")
    if pinned["inputs"]!=receipt:
        raise ValueError("This cage belongs to a different design or revision")
    if any(h3.digest(path)!=receipt[k] for k,path in (
            ("script",h3.HERE/"form_fit.py"),("source",ROOT/"source.npz"),("cage",ROOT/"cage.npz"))):
        raise ValueError("Restore signed input, script and fitted cage")
    cache=bank.Cache(bank.BANK,False)
    report=dict(inputs=receipt)
    updates={}
    with np.load(ROOT/"cage.npz",allow_pickle=False) as data:
        for mode in ("initial","dressed","reference"):
            k,entry,report_key=build(cache,mode,data)
            updates["h3-"+k]=entry
            report[k]=report_key
    if report!=pinned:
        raise ValueError("Review differs from the recorded mesh, maps or scores")
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"].update(updates)
    h3.write(ROOT/"summary.json",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publish",action="store_true")
    if cli.parse_args().publish:
        publish()
    else:
        preview()
