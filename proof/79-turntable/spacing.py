"""Front to diagonal eye spacing in the actual cells. No mesh or pose priors."""
from trial import HERE,BANK,capture,read,sha,save,PEOPLE,SEEDS
from turnaround.check import detect
from common import np
from PIL import Image
import sys


def measure(k):
    src=capture.plate(BANK/k)
    rec=read(HERE/k/'review.json')
    assert sha(src)==rec['sha256']
    with Image.open(src) as sheet:
        crops=[np.asarray(sheet.crop(rec['cells'][i]['crop']).convert('RGB')) for i in (0,1,7)]
    data=detect(crops)
    result={'centres':{},'sha256':rec['sha256'],'widths':{},'views':{}}
    def dist(pts,a,b):
        return float(np.linalg.norm(pts[a].mean(0)-pts[b].mean(0)))
    for v,item in zip(('front','left45','right45'),data):
        if item is None:
            result['widths'][v]=None
            continue
        p=item.landmarks
        result['centres'][v]=[p[ids].mean(0).tolist() for ids in ([33,133],[362,263])]
        w={'centres':dist(p,[33,133],[362,263]),
           'pupils':dist(p,[468],[473]),'outer':dist(p,[33],[263]),'inner':dist(p,[133],[362])}
        result['widths'][v]=w
        if v!='front':
            ratio={z:w[z]/result['widths']['front'][z] for z in w}
            result['views'][v]=dict(ratio=ratio,angle={z:float(np.degrees(np.arccos(r))) if 0<=r<=1 else None
                                                   for z,r in ratio.items()})
    save(HERE/k/'spacing.json',result)
    print(k,{v:round(q['ratio']['centres'],3) for v,q in result['views'].items()})


if __name__=='__main__':
    for job in sys.argv[1:]:
        measure(job)
