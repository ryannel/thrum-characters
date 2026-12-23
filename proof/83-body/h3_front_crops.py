"""Keep raw and rigidly registered crop normals inspectable on the same rays."""
import cv2
import numpy as np

from h3 import SIZE
from h3_capture_checks import prepare
from h3_local import fields, sample, support, bank, byte
from h3_review_detail import crop_camera, inspect, raster_camera
from h3_sample_review import read_build, HOME


def show_eyes(mask, measured, eyes, full_height):
    """Only restore existing measurements hidden inside the white of an eye.

    The colour mask and audit sample remain unchanged. Coordinates are local
    to this crop. Eye spacing is tested relative to the complete exposure.
    """
    eyes = np.asarray(eyes)
    if (eyes.shape!=(2,3) or not np.isfinite(eyes).all() or not full_height>=len(mask) or
            mask.ndim!=2 or measured.shape!=mask.shape or mask.dtype!=bool or measured.dtype!=bool):
        raise ValueError("Check local eyes and measurement masks")
    distance = np.linalg.norm(eyes[0,:2]-eyes[1,:2])
    if eyes[:,2].min()<.5 or not .015*full_height<distance<.09*full_height:
        return mask
    out = mask.copy()
    _,labels,stats,_ = cv2.connectedComponentsWithStats((~mask).astype("uint8"),connectivity=8)
    span = distance*.25
    for i,(x,y,w,h,_) in enumerate(stats[1:],1):
        if not (x and y and x+w<mask.shape[1] and y+h<mask.shape[0] and max(w,h)<=span):
            continue
        row,col = np.nonzero(labels[y:y+h,x:x+w]==i)
        row,col = row+y,col+x
        if measured[row,col].all() and any(
                np.max(np.hypot(col-u,row-v))<=span for u,v,_ in eyes):
            out[row,col] = True
    return out


def projection(study,key,test,cache):
    """Show the exact tight field after the solver's one rotation.

    Use the original score mask on both sides. The wider field stays out
    of this comparison. The GLB is rasterised once for both predictions.
    """
    fitted,rotation,box = study.fields[key]
    if box!=test.box or fitted.shape!=test.local[0].shape:
        raise ValueError("Mismatched tight fields")
    v = study.trial.view
    camera = crop_camera(dict(shape=v.z.shape,camera=v.camera.record()),SIZE,box,test.mask.shape)
    mask = test.local_mask
    if key=="head":
        with np.load(study.solver.folder/"fields.npz",allow_pickle=False) as data:
            eyes = data["pose"][1:3]*[SIZE[0],SIZE[1],1.]
        x,y,r,b = box
        scale = len(mask)/(b-y)
        eyes[:,:2] = (eyes[:,:2]-[x,y])*scale
        known = sample(v.valid.astype("f"),box,mask.shape,SIZE)==1.
        measured = support(*test.local)&support(*test.whole)&known
        mask = show_eyes(mask,measured,eyes,SIZE[1]*scale)
    depth,raw = fields(cache,*test.local,mask)
    pixels = byte(.5*fitted+.5)
    pixels[~mask] = 18
    record = dict(box=box,raw=raw,depth=depth,aligned=bank.image(cache,pixels),
                  restored=int((mask&~test.local_mask).sum()),rotation=rotation)

    def evaluate(mesh,planes,score):
        hit = raster_camera(camera,camera.project(mesh.xyz),mesh.faces,*test.mask.shape[::-1])[0]
        before,_ = inspect(test.mask,test.whole[0],test.local[0],hit,planes)
        after,_ = inspect(test.mask,test.whole[0],fitted,hit,planes)
        if score["box"]!=box or any(score[k]!=n for k,n in before.items()):
            raise ValueError("The original crop score changed")
        return dict(record,count=before["valid"],rawHits=before["crop"],alignedHits=after["crop"],
                    both=after["both"],conflicts=after["conflict"])
    return evaluate


def review(study,cache):
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        tests = {k:prepare(study.solver.folder,data,study.plan,k) for k in study.fields}
    checks = {k:projection(study,k,t,cache) for k,t in tests.items()}

    def evaluate(item,mesh,planes):
        qa = read_build(HOME,item["quality"])["detail"][item["build"]]
        return {k:test(mesh,planes,qa[k]) for k,test in checks.items()}
    return evaluate
