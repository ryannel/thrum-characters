"""Photometric support for the single-photo fields. Original mask retained."""
import numpy as np
from PIL import Image

import h3_photo_maps as photo
from h3_map_inspection import topology
from depth.photo_fields.aperture import trace

ROOT = photo.OUT/"support"


def build():
    prior = photo.source()
    plan = photo.plan()
    boxes = [plan["windows"]["hand"+str(i)]["box"] for i in (0,1)]
    with Image.open(photo.BASE/"image.png") as original:
        out,report = trace(np.asarray(original.convert("RGB")),prior,boxes)
    shape,before = topology(out),topology(prior)
    if (len(report)!=4 or shape["subject"]["count"]!=1 or shape["background"]["count"]!=1 or
            (out&~prior).any() or sum(q["opened"] for q in report)!=int((out!=prior).sum())):
        raise ValueError("Inspect colour, finger gaps and changed samples")
    print(report)
    stats = dict(photo=photo.PHOTO,prior=photo.MASK,gaps=report,topology=shape,original=before,
                 outline=photo.save(ROOT/"outline.png",out.astype("uint8")*255),
                 removed=photo.save(ROOT/"changes.png",(out!=prior).astype("uint8")*255))
    photo.write_report(ROOT/"outline.json",stats)
    print(stats["outline"],shape)


if __name__=="__main__":
    build()
