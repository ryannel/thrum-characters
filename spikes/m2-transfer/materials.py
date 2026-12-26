"""Pack the verified Stage 5 maps alongside the cached M0-D fibre and weave."""
from pathlib import Path
import json,shutil
import numpy as np
from PIL import Image
from foundation import CACHE,STAGE,sha,HAIR,STYLE

# Albedo textures are sRGB, normal and packed masks are linear.
MATERIALS={
    'Skin':dict(color=[1,1,1],paint=True,rough=1.,packed='skin_roughness.png',base='skin_albedo.png',normal='skin_normal.png',strength=.31),
    'Enamel':dict(color=[1,1,1],rough=1.,base='teeth_gums_albedo.png',packed='teeth_gums_roughness.png'),
    'Oral':dict(color=[1,1,1],rough=1.,base='tongue_albedo.png',packed='tongue_roughness.png'),
    'Iris':dict(color=[1,1,1],paint=True,rough=1.,base='eye_albedo.png',packed='eye_roughness.png'),
    'Curls':dict(color=[1,1,1],rough=.67,base='fibre.png',normal='fibre_n.png',
                 strength=.87,alpha=.47,double=True,paint=True),
    'Wool':dict(color=[1,1,1],rough=.77,base='yarn.png',normal='knit.png',strength=.43,double=True,paint=True),
    'Twill':dict(color=[1,1,1],rough=.72,base='yarn.png',normal='knit.png',strength=.31,double=True,paint=True),
    'Cornea':dict(color=[.049,.028,.021],rough=.075,opacity=.03,normal='skin_normal.png',strength=.001),
    'Brow':dict(color=(np.array(HAIR['color'])*.61).tolist(),rough=.59,double=True,normal='skin_normal.png',strength=.015),
    'Lash':dict(color=(np.array(HAIR['color'])*.25).tolist(),rough=.48,double=True,normal='skin_normal.png',strength=.015)
}
def material(k):
    if k.startswith('Cornea'):return 'Cornea'
    if k.startswith('Eye'):return 'Iris'
    if k.endswith('Gums'):return 'Enamel'
    return dict(Body='Skin',Hair='Curls',Knit='Wool',Trousers='Twill',Brows='Brow',Lashes='Lash',Tongue='Oral')[k]


if __name__=='__main__':
    manifest=json.loads((STAGE/'stage.json').read_text())
    for name,digest in manifest['outputs'].items():
        if name.startswith(('textures/','fit/')):
            assert sha(STAGE/name)==digest
            if name.endswith('.png'):shutil.copyfile(STAGE/name,CACHE/Path(name).name)

    if STYLE['cut']=='crew_tailored':
        # Cross-wale jersey instead of vertical rib knit.
        for tex in ('yarn.png','knit.png'):
            path=CACHE/tex
            pix=np.array(Image.open(path).transpose(Image.Transpose.TRANSPOSE))
            if tex=='knit.png':pix[:,:,[0,1]]=255-pix[:,:,[1,0]]
            Image.fromarray(pix).save(path)
