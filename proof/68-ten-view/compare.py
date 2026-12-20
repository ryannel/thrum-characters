"""Verify lossless panel extraction, bundle the second trial and compare lighting."""
import argparse
import json
import zipfile
from PIL import Image, ImageChops
from capture import HERE, roster, sha


def results(folder):
    receipt=json.loads((folder/'sheet.json').read_text())
    review=json.loads((folder/'review.json').read_text())
    path=next(p for p in [folder/'sheet.jpg',folder/'sheet.png'] if p.exists())
    if not sha(path)==receipt['sha256']==review['sha256']:
        raise ValueError('Sheet, receipt and review must match')
    if len(review['cells'])!=10:
        raise ValueError('Expected ten panel rectangles')
    with Image.open(path) as source:
        for record in review['cells']:
            with Image.open(folder/f"cell-{record['index']:02}.png") as tile:
                crop=source.crop(record['crop']).convert('RGB')
                if crop.size!=tile.size or ImageChops.difference(tile,crop).getbbox():
                    raise ValueError('Panel changed since extraction')
    front=review['cells'][0]['light']['cells'][0]
    return receipt, dict(flagged=[c['index'] for c in review['cells'] if c['light']['flags']],
        frontalSideEV=front.get('sideEV'),nasalEV=max(front.get('nasalEV',[None])),
        mainSilhouettes=[c['heads'] for c in review['cells']],
        touchingEdge=[c['index'] for c in review['cells'] if c['clipped']])


def compare(name):
    folder=HERE/'flat'/name
    first,a=results(HERE/name)
    second,b=results(folder)
    for k in ('inputs','model','config','size'):
        if first[k]!=second[k]:
            raise ValueError('Different '+k)
    comparison={'original':a,'flat':b}
    (folder/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    print(comparison)
    with zipfile.ZipFile(folder/'cells.zip','w') as archive:
        for i in range(1,11):
            path=folder/f'cell-{i:02}.png'
            archive.write(path,path.name)
        for key in ('review.json','comparison.json'):
            archive.write(folder/key,key)
    with zipfile.ZipFile(folder/'cells.zip') as archive:
        if archive.testzip() is not None:
            raise ValueError('Bad archive')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    compare(roster([args.parse_args().name])[0])
