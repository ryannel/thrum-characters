"""Audit existing colour inputs without paying, writing points or replacing sources."""
import argparse,json,os,sys
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_light import inspect,landmarks,role,checkable
from capture_set import digest,roster
from workflow import write


def audit(path,kind):
    src=digest(path)
    measured=None
    points=path.with_suffix('.points.json')
    if kind=='face' and points.exists():
        data=json.loads(points.read_text())
        if data.get('sha256')==src and len(data['points'])==478:measured=data['points']
    with Image.open(path) as image:
        result=inspect(image,kind,landmarks if measured is None else lambda _:measured)
    return dict(result,sha256=src)


def renders(name,before,after):
    """Run the same nasal and broad-area screen at fixed image locations."""
    import numpy as np
    from capture_light import paired
    file='face-Rest-Albedo.png'
    pairs=[]
    for folder in (before,after):
        source=folder/name
        meta=json.loads((source/'layers.json').read_text())
        frame=meta['frames'][file]
        if (meta['name']!=name or frame['mode']!='Albedo' or frame['pose']!='Rest' or
                frame['source'] or digest(source/file)!=frame['sha256']):
            raise ValueError('Expected a verified neutral albedo frame for '+name)
        current={key:meta[key] for key in ('mesh','lod','size','wind','lens')}
        current['frame']=frame['frame']
        with Image.open(source/file) as im:
            if im.size!=(meta['size'],)*2:raise ValueError('Unexpected frame dimensions')
            rgb=np.asarray(im.convert('RGB'))
        if not pairs:
            settings=current
            points=landmarks(rgb)
        elif current!=settings:raise ValueError('Head or framing changed for '+name)
        pairs.append(dict(paired(rgb,points),sha256=frame['sha256']))
    return dict(**settings,before=pairs[0],after=pairs[1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--all',action='store_true',help='Include the full expression set')
    group.add_argument('--renders',nargs=2,type=Path,metavar=('BEFORE','AFTER'),
                       help='Compare two inspect_layers output directories using identical landmarks')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    os.environ['THRUM_OFFLINE']='1'
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/mpl'))
    rows={}
    for name in roster(opt.names):
        if opt.renders:
            result=rows[name]=renders(name,*opt.renders)
            print(name,result['before']['nasalEV'],result['after']['nasalEV'],result['after']['flags'])
            continue
        folder=ROOT/'sources'/name
        if not (folder/'front.png').exists():raise ValueError('Missing neutral capture '+name)
        source=rows[name]={}
        for path in sorted(folder.rglob('*.png')):
            relative=path.relative_to(folder)
            if 'performance' in relative.parts and not opt.all:continue
            kind=role(relative)
            if not checkable(kind):continue
            source[relative.as_posix()]=audit(path,kind)
        print(name,len(source),'plates',sum(bool(row['flags']) for row in source.values()),'flagged',flush=True)
    write(opt.out,rows)


if __name__=='__main__':main()
