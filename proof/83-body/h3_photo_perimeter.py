"""Patrol the full outline independently from the two model predictions."""
from PIL import Image
import numpy as np
import h3_photo_maps as photo
from h3_photo_maps import OUT, BASE
from h3_map_inspection import topology
from depth.photo_fields.perimeter import inspect


def build():
    base = photo.traced()
    with Image.open(BASE/"image.png") as original:
        mask,report = inspect(np.asarray(original.convert("RGB")),base)
    check = topology(mask)
    if check["subject"]["count"]!=1 or check["background"]["count"]!=1:
        raise ValueError("Check every foreground and background component")
    new = mask&~base
    lost = base&~mask
    dest = OUT/"perimeter"
    report.update(photo=photo.PHOTO,prior=photo.TRACED,topology=check,
                  added=int(new.sum()),removed=int(lost.sum()),
                  outline=photo.save(dest/"outline.png",mask.astype("uint8")*255),
                  additions=photo.save(dest/"added.png",new.astype("uint8")*255),
                  removals=photo.save(dest/"removed.png",lost.astype("uint8")*255))
    photo.write_report(dest/"outline.json",report)
    print(report["outline"],report["added"],report["removed"],report["after"])


if __name__=="__main__":
    build()
