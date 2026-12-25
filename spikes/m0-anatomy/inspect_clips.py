"""Decode local H.264 proof films at native resolution for manual frame stepping.

Frame indices in filenames are zero-based in the encoded movie. This verifies
the entire stream is decodable. Only viewed frames count as visual evidence.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from trial import OUT
from study import dump

SELECT={
    'smile-aa':(0,15,30,45,60),
    'oo-seal':(0,24,39,50,59),
    'ff':(0,25,42,52,60),
    'gaze-blink':(0,20,26,30,36,43,60),
    'phrase':(0,13,28,40,59,76,88,101,120),
}


def sample(name):
    if name in SELECT:
        length=145 if name=='phrase' else 85
        return [i*length+12+f for i in range(4) for f in SELECT[name]],length*4
    if name.endswith('_motion'):
        return [3,18,26,39,75,91,112,129,152,170,182,196,211,228,252,282,296,304],305
    if name.endswith('_turntable'):
        return [13,43,73,102,134,155,192,226],240
    if name=='sections':return [12,60,78,105,121,152,182,202,213,220,244,284,316,338,364],365
    if name=='portable':return [0,20,43,60,62,85,91,108,121,122,137,152,165,182],183
    raise ValueError(f'No schedule for {name}')


def decode(relative):
    path=OUT/relative
    chosen,total=sample(path.stem)
    target=OUT/'inspected'/path.stem
    target.mkdir(exist_ok=True,parents=True)
    stream,=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
          'stream=codec_name,codec_type,width,height,r_frame_rate,nb_frames','-of','json',str(path)]))['streams']
    if (stream['codec_type']!='video' or stream['r_frame_rate']!='60/1' or
          int(stream['nb_frames'])!=total):raise ValueError(f'Unexpected movie {path}')
    select='select='+'+'.join(f'eq(n\\,{i})' for i in chosen)
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-xerror','-y','-i',str(path),
        '-vf',select,'-fps_mode','passthrough','-enc_time_base','1:60','-frame_pts','1',
        '-compression_level','2','-threads','2',str(target/'%03d.png')],check=True)
    for i in chosen:
        if not (target/f'{i:03}.png').is_file():raise ValueError(f'Missing frame {i}')
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    dump(target/'frames.json',dict(file=relative,sha256=sha,stream=stream,decoded_indices=chosen))
    print(path.stem,stream['width'],stream['height'],total,'selected',len(chosen),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('paths',nargs='*')
    paths=args.parse_args().paths
    if not paths:
        paths=['body/'+a+'_'+k+'.mp4' for a in ('small','large') for k in ('motion','turntable')]
        paths+=['face/'+k+'.mp4' for k in SELECT]+['ict/sections.mp4','portable/portable.mp4']
    for path in paths:decode(path)

