"""A common 5,632 × 8,448 photo grid. No geometry, pose edits or new RGB."""
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image

from h3_tile_plan import PHOTO, FIELDS, SIZE
from h3_tile_worker import sha, read
from h3_tile_job import BASE, HERE, DEST, plan, verify
from h3_map_inspection import HOME
from depth.photo_fields import mosaic

MASK = "6cb8e2e53ef4688983d60dba3e3863e276ee21ff3d3fdac7362e096f4f9583f3"
SAMPLES = "497c94bef3140ba6d693b2f4d0e57ce38ee4c7223c55649cee0f4f8db356ae65"
FRAME = (0,0,*SIZE)
NAMES = {"head":"_head","hand0":"_hand","hand1":"_other","foot0":"_footA","foot1":"_footB"}
OUT = BASE.parents[1]/"photo-maps"


TRACED = "886ed35458eac6dd5b3ce635eee6759e8c65ef7bd35ba78412ad2fdbd80aac7d"


def traced():
    prior = source()
    path = OUT/"support/outline.png"
    if sha(path)!=TRACED:
        raise ValueError("Check finger separation")
    with Image.open(path) as image:
        result = np.asarray(image)>=128
    if result.shape!=prior.shape or (result&~prior).any() or np.count_nonzero(result!=prior)!=266:
        raise ValueError("Check the old and new outlines")
    return result


PERIMETER = "3ee46e83cba4dddb3ed5ea65a234f8ab56373284095e833603165b806bda1d4b"


def checked_outline():
    path = OUT/"perimeter/outline.png"
    if sha(path)!=PERIMETER:
        raise ValueError("Check colour-supported contour")
    with Image.open(path) as image:
        if image.mode!="L" or image.size!=SIZE:
            raise ValueError("Wrong perimeter")
        return np.asarray(image)>=128


def outline_id(mask):
    if np.array_equal(mask,source()):
        return MASK
    if np.array_equal(mask,traced()):
        return TRACED
    if np.array_equal(mask,checked_outline()):
        return PERIMETER
    raise ValueError("Unknown observation grid")


def source():
    maskfile = HOME/"review"/(MASK+".png")
    if (sha(maskfile)!=MASK or sha(BASE/"image.png")!=PHOTO or sha(BASE/"fields.npz")!=FIELDS or
            sha(BASE/"samples/samples.npz")!=SAMPLES):
        raise ValueError("Restore the measured photo, outline and sample arrays")
    with Image.open(maskfile) as image:
        if image.mode!="L" or image.size!=SIZE:
            raise ValueError("Wrong saved silhouette")
        mask = np.asarray(image)>=128
    return mask


def standard(mask,name,kind="normal"):
    """Read an unfiltered prediction from the private measurements."""
    if name=="torso":
        box = read(BASE/"fields.json")["regions"]["_crop"]["box"]
        with np.load(BASE/"fields.npz",allow_pickle=False) as data:
            value = data[kind+"_crop"]
    else:
        info = read(BASE/"samples/samples.json")
        key = kind+NAMES.get(name,name)
        box = info["plan"]["jobs"][key]["box"] or FRAME
        with np.load(BASE/"samples/samples.npz",allow_pickle=False) as data:
            value = data[key]
    return sensor(mask,name,box,value,kind)


def sensor(mask,name,box,value,kind,available=None):
    valid = mosaic.centre_mask(mask,box,value.shape[:2])
    if available is not None:
        valid &= available
    if kind=="normal":
        valid &= np.linalg.norm(value,axis=-1)>.0001
        array = mosaic.unit(value)
    elif kind=="pointmap":
        array = value if value.ndim==2 else value[...,2]
        valid &= array>0
    else:
        raise ValueError("Unknown observation type")
    return mosaic.Field(name,tuple(box),array,valid)


def measures(kind):
    spec = plan()
    record = verify(DEST/kind,spec,kind)
    return spec,record["items"]


def fresh(mask,name,spec,records,kind="normal"):
    row = records[name]
    box = spec["windows"][name.removesuffix("_flip")]["box"]
    with np.load(DEST/kind/(name+".npz"),allow_pickle=False) as data:
        raw = data["field"]
    field,count = mosaic.unshift(raw,row["offsets"])
    if row["flipped"]:
        if kind!="normal":
            raise ValueError("Unexpected reflected depth")
        field = field[:,::-1]*np.array([-1.,1.,1.],"f")
        count = count[:,::-1]
    return sensor(mask,name,box,field,kind,count==len(raw))


def quantiles(x):
    return np.percentile(x,[50,95,99,100]).round(5).tolist()


def batches(mask,box=FRAME,lines=256):
    x,y,a,b = box
    for p in range(y,b,lines):
        j,i = np.nonzero(mask[p:min(p+lines,b),x:a])
        if i.size:
            yield i+x,j+p


def save(path,image):
    path.parent.mkdir(parents=True,exist_ok=True)
    data = image[...,::-1] if image.ndim==3 else image
    if not cv2.imwrite(str(path),data,[cv2.IMWRITE_PNG_COMPRESSION,2]):
        raise IOError(path)
    rec = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if not np.array_equal(data,rec):
        raise ValueError("Changed PNG samples")
    return sha(path)


def normal_files(home,mask,field):
    # Zero is reserved for absent support in the data PNG. Every
    # foreground channel maps [-1,1] onto integers [1,65535] including 0.
    data = np.zeros((*mask.shape,3),np.uint16)
    maximum = 0.
    for x,y in batches(mask):
        vec = field[y,x]
        if not np.isfinite(vec).all() or abs(np.linalg.norm(vec,axis=1)-1.).max()>2.e-6:
            raise ValueError("Check every visible vector before encoding")
        rgb = np.rint(vec*32767.+32768.).clip(1,65535).astype("uint16")
        data[y,x] = rgb
        maximum = max(maximum,float(mosaic.angles(vec,rgb.astype("f")-32768.).max()))
    return dict(png=save(home/"normal16.png",data),maxAngleDeg=round(maximum,6))


def write_report(dest,record):
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+"\n")
