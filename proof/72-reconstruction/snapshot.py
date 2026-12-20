"""Validate and copy the requested private previews, never update the live cast."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from prepare import CACHE, HERE, ROOT, sha, roster
from trial import save


def read(path):
    return json.loads(path.read_text())


def install(name,*,cache=CACHE,here=HERE,atlas=None,extra=None):
    folder=here/name
    work=cache/name
    preview=work/'preview'
    sculpt=work/'sculpt'
    info=read(preview/'asset.json')
    manifest=read(preview/'face.json')
    report=read(sculpt/'report.json')
    assembly=read(work/'actor/assembly.json')
    material=read(work/'actor/material.json')
    if (len(manifest['faceChannels'])!=52 or 'Speech' not in info['clips'] or
            info['research']['published'] or info['research']['sculpt']!=report['sha256']
            or sha(sculpt/'clay.glb')!=report['sha256'] or report['sha256']!=assembly['sculpt']
            or sha(work/'actor/assembly.json')!=material['assembly'] or
            any(k in info for k in ('beard','hair'))):
        raise ValueError('Different study inputs or incomplete performance rig')
    staged=folder/'actor'
    staged.mkdir(exist_ok=True)
    for k,v in info['resources'].items():
        file='face.glb' if k=='lod0.glb' else k
        if file not in ('face.glb','blink.png','wrinkles.png','strain.png') or sha(preview/file)!=v:
            raise ValueError('Mismatched surface '+file)
        shutil.copyfile(preview/file,staged/file)
    for file in ('face.json','asset.json'):
        shutil.copyfile(preview/file,staged/file)
    for file,dest in [('clay.glb','clay.glb'),('report.json','report.json')]:
        shutil.copyfile(sculpt/file,folder/dest)
    if (sculpt/'front.jpg').is_file():
        shutil.copyfile(sculpt/'front.jpg',folder/'clay.jpg')
    save(folder/'material.json',material)
    data=dict(actor=info['resources']['lod0.glb'],clay=report['sha256'],
              assignment=read((atlas or folder)/'review.json')['sha256'],
              motion=info['motionPrior'],registration=assembly.get('registration'),
              relief=assembly['transfer'],triangles=manifest['triangles'],
              channels=len(manifest['faceChannels']),correctives=len(manifest['correctives']),
              clips=list(info['clips']),joints=manifest['skeleton'],resources=info['resources'],
              evidence=report['evidence'],published=False)
    save(folder/'study.json',{**(extra or {}),**data})
    print(name,data['actor'],data['clips'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    names=roster(p.parse_args().names)
    for label,folder,file in [('clay','sculpt','clay.glb'),('portraits','preview','face.glb')]:
        receipt=HERE/('check-'+label+'.json')
        result=CACHE/('check-'+label+'.json')
        subprocess.run(['node','scripts/validate.mjs','--out',result,
                        *(CACHE/n/folder/file for n in names)],cwd=ROOT,check=True)
        save(receipt,(read(receipt) if receipt.is_file() else {})|read(result))
    for name in names:
        install(name)
