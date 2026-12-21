"""Front comparisons on original files at matched distances from the eyes."""
import argparse
import numpy as np
from PIL import Image

SERIES=[("First sheet","direct4_front"),("Athletic","active48"),("Portrait","portrait48"),("Tent","scan48"),("Fill","even48")]


def neck_shade(image,eyes):
    """Report vertical shading separately from left vs right.
    Sample under the centre of the chin using the same eye spacing ruler.
    This is relative radiance in the image. No assumption of equal albedo.
    """
    from capture_light import LUMA, linear
    x,y,d=eyes
    if d<30 or min(x,y,image.width-x,image.height-y)<d or y+2.55*d>image.height:
        raise ValueError("Check the eye ruler")
    def med(x0,x1,y0,y1):
        a,b,r,t=map(round,(x+d*x0,y+d*y0,x+d*x1,y+d*y1))
        rgb=linear(image.crop((a,b,r,t)).convert("RGB"))
        return np.median(rgb@LUMA)
    cheek=(med(-.73,-.46,.24,.53)+med(.46,.73,.24,.53))*.5
    rows=np.linspace(1.82,2.4,12)
    values=[med(-.16,.16,c-.065,c+.065) for c in rows]
    low=int(np.argmin(values))
    return dict(stop=round(float(np.log2((values[low]+1e-5)/(cheek+1e-5))),3),
                pixel=[x,round(y+d*rows[low])])


def publish():
    from h3_publish import bank, INDEX, ROOT, prepare_frame, h3
    book=bank.read(INDEX)
    cache=bank.Cache(bank.BANK,False)
    frames={}
    for label,job in SERIES:
        # Preserve the shared lighting report. None of its radiance
        # samples rely on predicted fields or foreground segmentation.
        f=prepare_frame(cache,job,book["files"][job],book,current="archive")
        if f["study"]["view"]!="front":
            raise ValueError("Expected frontal samples")
        with Image.open(ROOT/job/"image.png") as original:
            f["neck"]=neck_shade(original,f["focusEyes"])
        print(label,f["focusEyes"],f["neck"],f["light"]["side"],f["light"]["tail"])
        frames[label]=f
    role="h3-lighting"
    data=dict(name="orla",role=role,kind="body",h3Study="Orla · frontal lighting",frames=frames,
              views=list(frames),inputs={"seed":h3.SEED,"design":h3.DESIGN},stats={},
              finding="Look under the chin as well as across the cheeks. Both sides can be equally dark. Compare at the same eye size. Different subjects and poses confound the lighting tests.")
    ident=cache.blob(bank.encode(data),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"][role]=dict(title="H3 · Face and neck lighting",key=ident,views=data["views"],kind="body")
    print("lighting",ident)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    publish()
