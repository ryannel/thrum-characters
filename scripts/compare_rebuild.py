"""Assemble an offline, pose-matched rebuild comparison from two recorded runs.

Use hair_transmission.py with the same angles, lens and wind for both runs
and --camera-from OLD for the second groom.
Use mouth_sequence.py --camera-from OLD for the second close-up pass.
Original PNGs, input camera settings and controls remain available for review.
Add --motion MODE BEFORE AFTER for each pair recorded by compare_motion.py.
The optional --smile-stats files come from inspect_smile.py at the same rate.
"""
import argparse,json,math,shutil,subprocess,sys
from pathlib import Path
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import roster,digest
from workflow import read,write
from plate import plate
from corner_check import CORRIDOR
from groom_camera import match as match_camera


def same(pair,keys):
    for k in keys:
        if pair[0][k]!=pair[1][k]:
            raise ValueError(f'Mismatched {k}')


def picture(folder,file,sha,size,dest):
    if Path(file).name!=file or Path(file).suffix!='.png':
        raise ValueError('Expected one local PNG filename')
    path=folder/file
    if digest(path)!=sha:raise ValueError('Changed frame '+str(path))
    with Image.open(path) as frame:
        if frame.size!=size:raise ValueError('Wrong frame size on '+str(path))
    if not dest.is_file() or digest(dest)!=sha:
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
    return dest.name


LINING_KEYS={prefix+joint for prefix in ('__lining_','__liningArc_')
             for joint in ('jaw','hinge','laugh','stretch','A','E')}|{
                 '__liningEnd_A','__liningLead_A','__liningTurn_A','__liningEase_A',
                 '__blade_E','__bladeArc_E',*CORRIDOR}


def paired_mouth(records,earlier_viewer=None):
    same(records,('subject','mode','lighting','width','height','camera'))
    a,b=records
    if a['poses'].keys()!=b['poses'].keys():raise ValueError('Different pose sets')
    controls={}
    for pose,left in a['poses'].items():
        right=b['poses'][pose]
        same((left,right),('source',))
        controls[pose]=left['controls'],right['controls']
        angles=[x['yaw'] for x in left['frames']]
        if len(set(angles))!=len(angles) or not angles:raise ValueError('Missing or repeated yaw')
        if angles!=[x['yaw'] for x in right['frames']]:raise ValueError('Different mouth views')
        if not all(isinstance(angle,int) for angle in angles):raise ValueError('Expected whole degrees')
    return paired_controls(controls,earlier_viewer)


def replay_controls(viewer,inputs):
    """Resolve the public coefficients in a trusted, explicitly selected checkout."""
    js="""import {resolveMouth} from './web/performance.js'
    import {readFileSync} from 'node:fs'
    const inputs=JSON.parse(readFileSync(0,'utf8'))
    for(const [k,v] of Object.entries(inputs)) inputs[k]=resolveMouth(v)
    process.stdout.write(JSON.stringify(inputs))"""
    return json.loads(subprocess.check_output(['node','--input-type=module','-e',js],
                      input=json.dumps(inputs,allow_nan=False).encode(),cwd=viewer))


def paired_controls(controls,earlier_viewer=None):
    """Compare two resolved rigs under the exact same public input."""
    changed,retimed={},{}
    for pose,(before,after) in controls.items():
        if before==after:continue
        # A newer rig can add derived inner-cheek channels. Retiming an
        # existing lining channel needs exact replay with BOTH resolvers.
        added=after.keys()-before.keys()
        moved={k for k in before.keys()&after.keys() if before[k]!=after[k]}
        if before.keys()-after.keys() or (added|moved)-LINING_KEYS:
            raise ValueError('Mismatched controls for '+pose)
        if moved:
            if not all(k.startswith('__lining') for k in moved):
                raise ValueError('Mismatched controls for '+pose)
            if earlier_viewer is None:
                raise ValueError('Changed lining timing for '+pose+' requires --earlier-viewer')
            retimed[pose]=sorted(moved)
        changed[pose]={k:v for k,v in after.items() if not k.startswith('__')}
    if changed:
        for side,viewer in enumerate((earlier_viewer,ROOT)):
            if viewer is None:continue
            expected=replay_controls(viewer,changed)
            for pose in changed:
                if expected[pose]!=controls[pose][side]:
                    which='rebuilt' if side else 'earlier'
                    raise ValueError(f'Incorrect {which} derived controls for '+pose)
    if retimed:
        return dict(retimed=retimed,solvers=[
            {file:digest(folder/'web'/file) for file in ('performance.js','poses.js')}
            for folder in (earlier_viewer,ROOT)])


def paired_hair(records):
    same(records,('subject','size','wind','light','lod','lensMm','mask'))
    def sequence(log):
        result=[(v['mode'],v['angle']) for v in log['views']]
        if len(set(result))!=len(result):raise ValueError('Repeated hair view')
        if ('all',0.) not in result:raise ValueError('Include the frontal groom')
        return result
    views=sequence(records[0])
    if views!=sequence(records[1]):raise ValueError('Different hair views')
    for a,b in zip(records[0]['views'],records[1]['views']):
        # A legacy same-head ablation can still prove identical framing
        # with byte-identical bare renders. A refit needs actual cameras.
        if ('camera' not in a and 'camera' not in b and a.get('bare') and
                a['bare']==b.get('bare') and records[0]['head']==records[1]['head']):continue
        match_camera(a.get('camera'),b.get('camera'))
    return views


def transmission(front):
    """Compare like regions. A missing side has no valid sample in one build."""
    method='portrait' if all(f.get('portrait') for f in front) else 'interior'
    def percent(key):
        readings=[]
        for frame in front:
            data=frame.get(key)
            if not data:
                readings.append(None)
                continue
            value=data['transmission']
            if not 0<=value<=1 or data['pixels']<=0:raise ValueError('Invalid transmission sample')
            readings.append(round(100.*value,3))
        return readings
    fields={}
    if method=='portrait':
        for key in ('left','right'):
            pair=percent(key)
            if None not in pair:fields[key]=pair
    return dict(region=method,transmission=percent(method),sides=fields)


def study_crop(root,pose,yaw,record):
    """Unaltered capture pixels. Only list genuinely observed directions."""
    if record['poses'][pose]['source']!='capture':return
    if yaw==0:
        stem=root/('front' if pose=='neutral' else 'stretch') if pose in ('neutral','stretch') else root/'performance'/pose
        png=stem.with_suffix('.png')
        marks=stem.with_suffix('.points.json')
        if not (png.is_file() and marks.is_file()):return
        doc=read(marks)
        if digest(png)!=doc['sha256']:raise ValueError('Stale landmarks for '+pose)
        p=doc['points']
        x,y=((p[13][i]+p[14][i])*.5 for i in (0,1))
        camera=record['camera']
        h=math.dist(p[468][:2],p[473][:2])*camera['heightMm']/camera['pupilSpanMm']
        w=h*record['width']/record['height']
        with Image.open(png) as im:
            box=[max(0,round(x-w/2)),max(0,round(y-h/2)),min(im.width,round(x+w/2)),min(im.height,round(y+h/2))]
    elif yaw in (47,90):
        stem=root/'performance'/('rim-profile' if yaw==90 else 'rim-oblique')
        png=stem.with_suffix('.png')
        index=stem.with_suffix('.json')
        if not (index.is_file() and png.is_file()):return
        entry=read(index).get(pose)
        if not entry or entry['mirror']:return
        box=entry['cell']
    else:return
    with Image.open(png) as im:
        x,y,r,b=box
        if not (0<=x<r<=im.width and 0<=y<b<=im.height):raise ValueError('Invalid mouth crop')
        crop=im.crop(box)
    return crop,dict(source=png.relative_to(root).as_posix(),input=digest(png),box=box)


def studies(root,out,record,poses):
    table={}
    for i,pose in enumerate(poses):
        angles={}
        for yaw in pose['angles']:
            result=study_crop(root,pose['label'],yaw,record)
            if result is None:continue
            crop,info=result
            path=out/f'study-{i}-{yaw}.png'
            crop.save(path)
            angles[str(yaw)]=dict(info,file=path.name,sha256=digest(path))
        if angles:table[pose['label']]=angles
    write(out/'studies.json',table)
    return {k:{angle:info['file'] for angle,info in views.items()} for k,views in table.items()}


def smile_readout(source,film):
    """Bind the on-screen readout to the actor, clip timing and pose solver."""
    expected=film['frames']
    if (expected<2 or film['mode']!='playback' or source['mesh']!=film['mesh'] or source['level']!=0 or
            source['samples']!=expected or len(source['sweep'])!=expected or source['hz']!=film['fps'] or
            abs(source['seconds']*source['hz']+1-expected)>1.e-6 or
            any(source['scripts'][key]!=film['scripts'][key] for key in ('poses.js','performance.js'))):
        raise ValueError('Smile reading belongs to a different mesh, clip rate or solver')
    for i,probe in enumerate(source['sweep']):
        if not math.isclose(probe['phase'],i/(expected-1),abs_tol=1.e-6):
            raise ValueError('Changed smile timeline')
    def sizes(probe):
        sizes=[probe['widthMm'],probe['Teeth']['areaMm2'],probe['Gingiva']['areaMm2']]
        if not all(math.isfinite(x) and x>=0. for x in sizes):raise ValueError('Invalid oral projections')
        return sizes
    return dict(frames=[sizes(probe) for probe in source['sweep']],
                full=sizes(source['probes']['full']),source=source['probes']['full']['source'])


def motion_clips(folder,name,builds,requests,readings):
    """Make one synchronized movie per pair. Reject cross-run substitutions."""
    if not requests:return []
    import compare_motion as film
    from types import SimpleNamespace
    clips=[]
    for i,(mode,before,after) in enumerate(requests):
        if mode not in ('playback','smile','speech','mix','turn'):raise ValueError('Unknown motion '+mode)
        opts=SimpleNamespace(names=[name],mode=mode,before=Path(before),after=Path(after),
                             out=folder/f'motion-{i}.mp4')
        pair=[read(path/name/(mode+'.json')) for path in (opts.before,opts.after)]
        if builds!=[v['mesh'] for v in pair]:raise ValueError('Movie and stills show different builds for '+name)
        film.comparable(*pair)
        a,b=pair
        view=a['screen']
        item=dict(mode=mode,frames=a['frames'],rate=a['fps'],angle=view['yaw'],light=view['lighting'],
                  published=bool(a.get('publication')),width=view['width']*2,height=view['height']+64,
                  file=opts.out.name,data=opts.out.with_suffix('.json').name)
        if mode=='playback' and readings:
            rows=[read(path)[name] for path in readings]
            same(rows,['pxPerMm','pupilSpanMm'])
            item['smile']=[smile_readout(source,clip) for source,clip in zip(rows,pair)]
            for stage,data in zip(('earlier','rebuilt'),rows):
                write(folder/stage/'playback.json',data)
        film.join(opts)
        movie=read(opts.out.with_suffix('.json'))
        if movie['timeline']!=[dict(start=0.,before=a,after=b)]:
            raise ValueError('Motion inputs changed during comparison')
        item['sha256']=movie['video']
        clips.append(item)
    return clips


def collect(opts,name):
    folder=opts.out/'pairs'/name
    heads=[q/name for q in opts.hair]
    hair=[read(p/'transmission.json') for p in heads]
    mouth=[read(p/(name+'.json')) for p in opts.mouth]
    timing=paired_mouth(mouth,getattr(opts,'earlier_viewer',None))
    views=paired_hair(hair)
    for h,m in zip(hair,mouth):
        if h['subject']!=name or m['subject']!=name or h['head']!=m['mesh'] or h['lod']!=0:
            raise ValueError('Mismatched portrait and mouth assets for '+name)
    if opts.characters and digest(opts.characters/name/'lod0.glb')!=hair[-1]['head']:
        raise ValueError('Different published head for '+name)
    angles=[]
    head_dirs=['earlier','rebuilt']
    for j,key in enumerate(head_dirs):
        out=folder/key
        out.mkdir(parents=True,exist_ok=True)
        used=[]
        for p,(mode,yaw) in enumerate(views):
            if mode!='all':continue
            i=len(angles) if j==0 else angles.index(yaw)
            if j==0:angles.append(yaw)
            file=f'{i}-all.png'
            picture(heads[j],file,hair[j]['views'][p]['sha256'],(hair[j]['size'],)*2,out/file)
            record=hair[j]['views'][p]
            picture(heads[j],f'{i}-bare.png',record['bare'],(hair[j]['size'],)*2,out/f'{i}-bare.png')
            used.append(record)
        for k,pose in enumerate(mouth[j]['poses'].values()):
            for f in pose['frames']:
                f['file']=picture(opts.mouth[j],f['file'],f['sha256'],(mouth[j]['width'],mouth[j]['height']),
                                  out/f'{k}-{f["yaw"]}.png')
        write(out/'mouth.json',mouth[j])
        write(out/'hair.json',{**hair[j],'views':used})
    source=opts.sources/name/'concept.png'
    if source.is_file():shutil.copyfile(source,folder/'concept.png')
    poses=[dict(label=k,angles=[f['yaw'] for f in p['frames']],source=p['source'])
           for k,p in mouth[1]['poses'].items()]
    front=[r['views'][views.index(('all',0.))] for r in hair]
    builds=[v['head'] for v in hair]
    clips=motion_clips(folder,name,builds,getattr(opts,'motion',None),getattr(opts,'smile_stats',None))
    return dict(name=name,angles=[round(math.degrees(v)) for v in angles],poses=poses,
                studies=studies(opts.sources/name,folder,mouth[1],poses),
                source=digest(source) if source.is_file() else None,wind=hair[0]['wind'],
                lens=hair[0]['lensMm'],light=hair[0]['light'],mode=mouth[0]['mode'],
                closeLight=mouth[0]['lighting'],**transmission(front),
                size=hair[0]['size'],width=mouth[0]['width'],height=mouth[0]['height'],
                builds=builds,clips=clips,**({'timing':timing} if timing else {}))


def summary_boards(opts,subjects):
    for item in subjects:
        name=item['name']
        earlier='First trial' if any(not c['published'] for c in item.get('clips',[])) else 'Earlier build'
        if not item['source']:continue
        files=[opts.sources/name/'concept.png']
        for d in opts.hair:
            doc=read(d/name/'transmission.json')
            index=[q['angle'] for q in doc['views'] if q['mode']=='all'].index(0.)
            path=d/name/f'{index}-all.png'
            frame=Image.open(path).convert('RGBA')
            bg=Image.new('RGBA',frame.size,'#edebe6')
            bg.alpha_composite(frame)
            tile=opts.out/'pairs'/name/('portrait-'+str(len(files))+'.png')
            bg.convert('RGB').save(tile)
            files.append(tile)
        # Match the aspect of the square viewport. Letterbox tall concepts.
        ref=Image.open(files[0]).convert('RGB')
        concept=opts.out/'pairs'/name/'casting.png'
        ImageOps.pad(ref,(item['size'],)*2,color='#edebe6').save(concept)
        plate(opts.out/(name+'.jpg'),[[concept,*files[1:]]],
              ['Casting',earlier,'Rebuilt'],aspect=1.,width=666)
        sheets={'corners':(('full',90),('full',47),('laugh',-47),('stretch',0)),
                'speech':(('A',90),('A',0),('surprise',-90),('opening.12',47),('speech5',0))}
        for label,views in sheets.items():
            crops=[]
            for pose,yaw in views:
                for k,entry in enumerate(item['poses']):
                    if entry['label']==pose and yaw in entry['angles']:
                        crops.append([opts.out/'pairs'/name/d/f'{k}-{yaw}.png' for d in ('earlier','rebuilt')])
            if crops:
                plate(opts.out/(name+'-'+label+'.jpg'),crops,[earlier,'Rebuilt'],
                      aspect=item['width']/item['height'],width=640)
        rows=[]
        folder=opts.out/'pairs'/name
        for pose,yaw in (('full',90),('full',47),('jaw',90),('jaw',47),('stretch',0)):
            capture=item['studies'].get(pose,{}).get(str(yaw))
            if not capture:continue
            k=next(i for i,v in enumerate(item['poses']) if v['label']==pose)
            # Pad the study for the contact sheet only. Leave its native crop
            # in the interactive page and keep both renders pixel matched.
            study=folder/('board-'+capture)
            with Image.open(folder/capture) as src:
                ImageOps.pad(src.convert('RGB'),(item['width'],item['height']),color='#171b1e').save(study)
            rows.append([study,*[folder/d/f'{k}-{yaw}.png' for d in ('earlier','rebuilt')]])
        if rows:
            plate(opts.out/(name+'-study.jpg'),rows,['Capture crop  /  approximate view',earlier,'Rebuilt'],
                  aspect=item['width']/item['height'],width=556)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--mouth',type=Path,nargs=2,required=True,metavar=('OLD','NEW'))
    parser.add_argument('--earlier-viewer',type=Path,
                        help='Trusted earlier checkout for exact replay of retimed lining controls')
    parser.add_argument('--hair',type=Path,nargs=2,required=True,metavar=('OLD','NEW'))
    parser.add_argument('--motion',nargs=3,action='append',metavar=('MODE','OLD','NEW'),
                        help='Pair two compare_motion.py recordings. Repeat for more clips.')
    parser.add_argument('--smile-stats',type=Path,nargs=2,metavar=('OLD','NEW'),
                        help='Include matching per-frame inspect_smile.py readings for playback')
    parser.add_argument('--characters',type=Path,default=ROOT/'web/public/characters')
    parser.add_argument('--sources',type=Path,default=ROOT/'sources')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    if opt.smile_stats and not any(q[0]=='playback' for q in opt.motion or []):
        parser.error('--smile-stats requires a playback motion comparison')
    opt.out=opt.out.resolve()
    data=[collect(opt,n) for n in roster(opt.names)]
    summary_boards(opt,data)
    write(opt.out/'comparison.json',data)
    source=Path(__file__).with_name('rebuild.html').read_text()
    page=source.replace('/*DATA*/',json.dumps(data,allow_nan=False).replace('<',r'\u003c'))
    (opt.out/'index.html').write_text(page)
    for d in data:
        print(d['name'],len(d['angles']),'head angles',sum(len(p['angles']) for p in d['poses']),'mouth views')


if __name__=='__main__':main()
