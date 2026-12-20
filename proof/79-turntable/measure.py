"""Evaluate without fitting any character. The frozen mesh is a ruler only."""
from trial import HERE,BANK,PEOPLE,SEEDS,ROOT,read,sha,save,capture,PROMPT
from common import BASE,CACHE,np
from coverage import probe,Surface,Rig
from PIL import Image
from clay.observations import DENSE
import cv2,sys


def widths(rgb,scale):
    m=(rgb.min(2)<215).astype('uint8')
    _,ids,stats,_=cv2.connectedComponentsWithStats(m)
    i=stats[1:,4].argmax()+1
    x,y,w,h,area=map(int,stats[i])
    b=ids[y:y+h]==i
    lo=b.argmax(1)
    hi=b.shape[1]-b[:,::-1].argmax(1)
    # First 3 pupil spans below each silhouette's upper extremity.
    # No per-view rescaling or warp. Sample an equal vertical extent.
    n=np.rint(np.arange(1,189)*scale).astype(int)
    return dict(box=[x,y,w,h],area=area,extentsMm=[round(w/scale,3),round(h/scale,3)],
                rowsMm=[round(float((hi[j]-lo[j])/scale),3) if j<h else None for j in n],
                edgeContact=[bool(v.any()) for v in [m[0],m[-1],m[:,0],m[:,-1]]])


def one(name,seed,hybrid=False):
    key=(('pilot/' if seed=='pilot' else '')+name+'/'+('137' if seed=='pilot' else seed))
    if hybrid:
        key='hybrid/'+key
    prompt=PROMPT.with_name('head-turntable-hybrid.txt') if hybrid else PROMPT
    folder=BANK/key
    out=HERE/key
    receipt=read(out/'receipt.json')
    assert receipt['request']==read(folder/'sheet-submission.json')
    assert receipt['outcome']==read(folder/'sheet-outcome.json')
    assert receipt['request']['prompt']==(HERE/'pilot.txt' if seed=='pilot' else prompt).read_text().strip()
    src=capture.plate(folder)
    assert sha(src)==receipt['outcome']['sha256']
    old=BASE/name
    span=read(old/'report.json')['spanMm']
    cage=CACHE/name/'legacy/cage.npz'
    fixed=read(HERE.parent/'78-depth'/name/'coverage.json')
    assert sha(cage)==fixed['cage'] and sha(old/'clay.glb')==fixed['glb']
    body=np.load(cage)['body']
    review=read(folder/'review.json')
    save(out/'review.json',review)
    try:
        row=probe(name,folder,body,Surface(body),Rig(old/'clay.glb').parts['Skin'],span)
    except ValueError as exc:
        save(out/'metrics.json',dict(failed=str(exc)))
        print(key,'failed',exc)
        return
    row.update(cage=fixed['cage'],ruler=fixed['glb'])
    with Image.open(src) as sheet:
        for k,r in zip(DENSE,review['cells'],strict=True):
            rgb=np.asarray(sheet.crop(r['crop']).convert('RGB'))
            row['views'][k]['width']=widths(rgb,row['views']['front']['scaleNative'])
    save(out/'metrics.json',row)
    print(key,'blocked',row['colourBlocked'],'yaw',row['ring']['azimuth'],
          'poles',[round(row['views'][k]['pose'][4],1) for k in ('above','below')],
          'support',{k:round(v['fraction'],3) for k,v in row['coverage'].items()})


if __name__=='__main__':
    for job in sys.argv[1:]:
        one(*job.removeprefix('hybrid/').split('/'),hybrid=job.startswith('hybrid/'))
