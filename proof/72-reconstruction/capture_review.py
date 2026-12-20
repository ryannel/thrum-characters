"""Report capture lighting and how far the frontal features have moved."""
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from record import HERE, roster, sha
from trial import ROOT, detect, save
from portrait_review import aligned

ANCHORS = [33, 133, 362, 263, 1, 98, 327, 61, 291, 0, 17, 234, 454, 172, 397]


def face_compare(name):
    dest = HERE/name
    front = ROOT/'sources'/name/'front.png'
    photos = [Image.open(front).convert('RGB')]
    result = {'source':dict(sha256=sha(front))}
    for label, src in [('previous', HERE.parent/'71-cameras/portrait-swap'/name), ('unlit', dest)]:
        review, angles = (json.loads((src/k).read_text()) for k in ('review.json','angles.json'))
        path = next(p for p in (src/'sheet.jpg',src/'sheet.png') if p.exists())
        if not sha(path)==review['sha256']==angles['sheet']:
            raise ValueError('Sheet changed since review')
        with Image.open(path) as im:
            photos.append(im.crop(review['cells'][0]['crop']).convert('RGB'))
        cells = review['cells']
        result[label] = dict(sha256=sha(path), lightFlags=[c['index'] for c in cells if c['light']['flags']],
                             clipped=[c['index'] for c in cells if c['clipped']],
                             frontal=cells[0]['light']['cells'][0],
                             pose=[c.get('templateRelativeDeg') for c in angles['cells']])
    samples = detect([np.asarray(p) for p in photos])
    ref = aligned(samples[0].landmarks)[0]
    strip = Image.new('RGB',(3*532+16,606),'#12202a')
    drawer = ImageDraw.Draw(strip)
    for i, (key, photo, obs, label) in enumerate(zip(result, photos, samples,
            ['Front source', 'Previous swap', 'Unlit swap'], strict=True)):
        p, (x, y), h = aligned(obs.landmarks)
        err = np.linalg.norm((p-ref)[ANCHORS],axis=1)
        result[key]['meanOffsetOverEyeChin'] = float(err.mean())
        result[key]['offsets'] = dict(zip(map(str,ANCHORS), err.tolist()))
        left = i*532+16
        crop = (x-h, y-.91*h, x+h, y+1.09*h)
        strip.paste(photo.crop(tuple(round(a) for a in crop)).resize((516,516),Image.Resampling.LANCZOS),(left,74))
        drawer.text((left,24),name.title()+'   /   '+label,fill='#98e2d4' if i==2 else '#eef3f8',font=ImageFont.load_default(size=25))
    strip.save(dest/'capture.jpg',quality=95)
    save(dest/'capture.json',result)
    for k, data in result.items():
        print(name, k, round(100*data['meanOffsetOverEyeChin'],3),'%', data.get('lightFlags'), data.get('clipped'))


if __name__ == '__main__':
    import sys
    for subject in roster(sys.argv[1:]):
        face_compare(subject)
