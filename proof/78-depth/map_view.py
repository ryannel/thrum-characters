"""Lossless original map cells for the private comparison, without any pigment access."""
from common import HERE,ROOT,CACHE,read,sha,np,save
from display import WEB,INDEX,url
from data import paths,depth_file
from fields import native
from depth.rays import digest
from clay.observations import DENSE,rgb
from multifit import depth_axis
from PIL import Image
import cv2

MAPS=CACHE/'map-routes.json'


def make(name,kind):
    pack,atlas,storage,cal=paths(name,kind)
    inputs=read(pack/'source.json')
    directory=native(name,kind)
    views=read(directory/'registration.json')
    fixed=read(cal/'cameras.json')
    assert views['calibration']==sha(cal/'cameras.json') and views['inputs']==fixed['inputs']
    close='atlasFront' in views['views']
    depth=depth_file(name,kind,storage)
    assert sha(depth)==views['inputs']['depth']
    assert sha(atlas/'review.json')==fixed['review']
    result={}
    def add(key,encoded):
        file=directory/(key+'.npz')
        item=views['views'][key]
        assert sha(file)==item['pack']
        row=fixed['views'][key]['calibration']
        z=(depth_axis(encoded)*row['scale']+row['bias']).astype('f')
        assert digest(z)==item['reference']
        with np.load(file,allow_pickle=False) as data:
            normal=data['normal']
            assert (digest(normal)==item['normal'] and normal.shape==encoded.shape
                    and np.array_equal(data['z'],z,equal_nan=True))
        result[key]=dict(signs=(np.asarray(item['normalSigns'])*[-1,1,1]).tolist(),
                         normalValid=item['normalValid'],pixels=item['total'])
        for label,image in [('normal',normal),('encoded',encoded)]:
            out=WEB/name/kind/key/(label+'.png')
            assert cv2.imwrite(str(out),image[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2])
            assert np.array_equal(rgb(out),image)
            result[key][label]=dict(url=url(out),sha256=sha(out),source=digest(image))
        print(name,kind,key,result[key]['signs'],normal.shape,'verified RGB and range',flush=True)
    with Image.open(depth) as im:
        for key,cell in zip(DENSE,read(atlas/'review.json')['cells'],strict=True):
            tag='atlasFront' if key=='front' and close else key
            add(tag,np.asarray(im.crop(cell['crop']).convert('RGB')))
    if close:
        src=ROOT/'sources'/name/'depth.png'
        assert sha(src)==inputs['portrait']['inputs']['depth']
        add('front',rgb(src))
    return dict(native=sha(directory/'registration.json'),maps=result)


def attach(data):
    extra=read(MAPS)
    if extra['base']!=sha(INDEX):
        raise ValueError('Different camera set for the map previews')
    files={}
    for name,person in data.items():
        for key,group in person['targets'].items():
            bank=extra['records'][name][key]
            if bank['native']!=sha(native(name,key)/'registration.json'):
                raise ValueError('Different native measurements')
            for cell in group['views']:
                view=cell['key']
                details=bank['maps'][view]
                for label in ('normal','encoded'):
                    item=details[label]
                    p=WEB/name/key/view/(label+'.png')
                    if (url(p)!=item['url'] or not p.resolve().is_relative_to(WEB.resolve())
                            or sha(p)!=item['sha256']):
                        raise ValueError('Map preview changed')
                    files[url(p)]=p
                    cell[label]=url(p)
                cell['signs']=details['signs']
                cell['normalValid']=details['normalValid']
    return files


if __name__=='__main__':
    data=read(INDEX)
    result={name:{k:make(name,k) for k in r['targets']} for name,r in data.items()}
    save(MAPS,dict(base=sha(INDEX),records=result))
    print(len(attach(data)),'native inputs verified')
