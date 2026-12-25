"""Render the reopened studies, never the numerical fitting targets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
import subprocess
import time
import numpy as np
from PIL import Image,ImageDraw
from trial import OUT,ACTORS,TAKES
from study import CANDIDATES,CLOCK
from playback import Playback
from clay import CAMERAS,render,font,ACCENT,QUIET,LIGHT

DEST=OUT/'face'
BACK=(15,19,24)
W,H=380,446
GAP=6
LEFT=16
HEADER=110
LINE=30
EXTRA=38
WIDTH=W*4+GAP*3+LEFT*2
ANGLES={
 'Front':(242,(0,65,-10)),
 'Oblique':(258,(0,65,-10)),
 'Profile':(269,(0,71,-10)),
 'Low':(248,(0,55,14)),
}
NAMES=['smile-aa','oo-seal','ff','gaze-blink','phrase']
SHORT=['Asymmetric smile to AA','OO to bilabial seal','Lower lip to upper incisors','Downward gaze, blink and reopening','“Let me out” to rest']


def frame_at(take,t):
    a,b=CLOCK[take-1]
    return a+round((b-a)*t)


def light(t):
    return -62*math.cos(math.pi*t)


def head(data,camera,angle,ss=1):
    az,el=CAMERAS[camera]
    span,center=ANGLES[camera]
    return render(data,az,el,angle,w=W,h=H,span=span,ss=ss,center=center,samples=20 if ss==1 else 30)


def title(rows,caption,small,foot,cols=None):
    board=Image.new('RGB',(WIDTH,HEADER+len(rows)*(LINE+H)+EXTRA),BACK)
    d=ImageDraw.Draw(board)
    d.text((LEFT,12),'M0-B     /     FACIAL FOUNDATIONS',font=font(13,True),fill=ACCENT)
    d.text((LEFT,35),caption,font=font(26,True),fill=LIGHT)
    d.text((WIDTH-LEFT,40),small,font=font(16,True),fill=QUIET,anchor='ra')
    labels=cols if cols is not None else CANDIDATES.values()
    for i,name in enumerate(labels):
        x=LEFT+i*(W+GAP)
        d.text((x,78),name,font=font(17,True),fill=LIGHT)
    d.line((LEFT,104,WIDTH-LEFT,104),fill=(59,67,75))
    for j,row in enumerate(rows):
        d.text((LEFT,HEADER+5+j*(LINE+H)),row,font=font(15),fill=ACCENT)
    d.text((LEFT,board.height-27),foot,font=font(14),fill=QUIET)
    return board


def paste(board,im,col,row):
    board.paste(im,(LEFT+col*(W+GAP),HEADER+LINE+row*(H+LINE)))


def store(sheet,filename):
    filename.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(filename,quality=96,subsampling=0)


@contextmanager
def encode(path,size,fps=60):
    path.parent.mkdir(parents=True,exist_ok=True)
    process=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{size[0]}x{size[1]}','-r',str(fps),'-i','-','-an','-vcodec','libx264','-threads','4',
        '-preset','fast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    try:yield process.stdin
    finally:
        process.stdin.close()
        if process.wait()!=0:
            raise RuntimeError(f'Encoding {path} failed')


def take_board(take,cam,actor):
    row=[f'{actor.title()}   /   t = {t:.1f}     ·     Blender {frame_at(take,t):03}     ·     {light(t):+.0f}° key'
         for t in (0.,.5,1.)]
    return title(row,SHORT[take-1],f'{take:02}   /   {cam.upper()}     ·     {actor.upper()}',
            'Reopened Blender geometry  ·  60 Hz  ·  identical field of view and light in each row  ·  grey iris marks the rotating shell')


def stream_grid():
    return [[Playback(name,actor) for name in CANDIDATES] for actor in ACTORS]


def neutral(streams,workers):
    # Simultaneous handoff views with no acting difference.
    for camera in CAMERAS:
        page=title([a.title() for a in ACTORS],'Neutral fit',camera.upper(),
                   'Bind frame   /   same scale and light in both rows   /   no photographic features or hair')
        def one(pair):
            j,i=pair
            return j,i,head(streams[j][i].scene(0,44),camera,-48,2)
        for j,i,im in workers.map(one,np.ndindex(2,4)):
            paste(page,im,i,j)
        store(page,DEST/'neutral'/f'{camera.lower()}.jpg')


def comparison(streams,take,workers,movies):
    # Stage all angles per pose so ambient visibility is computed only once.
    # A temporary lossless buffer avoids repeated geometry work or seeking.
    temp=DEST/'frames'/NAMES[take-1]
    temp.mkdir(parents=True,exist_ok=True)
    sheets={(cam,actor):take_board(take,cam,actor) for actor in ACTORS for cam in CAMERAS}
    a,b=CLOCK[take-1]
    def column(job):
        i,j,f,quality=job
        data=streams[j][i].scene(f,32)
        angle=light((f-a)/(b-a))
        return i,j,{cam:head(data,cam,angle,quality) for cam in CAMERAS}
    started=time.monotonic()
    size=None
    for f in (range(a,b+1) if movies else [a,(a+b)//2,b]):
        t=(f-a)/(b-a)
        key=t in (0.,.5,1.)
        frames={}
        if movies:
            for cam in CAMERAS:
                board=title([a.title() for a in ACTORS],SHORT[take-1],
                        f'{take:02}   /   {cam.upper()}     ·     {f:03}     ·     t = {t:.3f}',
                        'Blender playback   /   60 Hz        ·        moving key from −62° to +62°        ·        four matched cameras')
                d=ImageDraw.Draw(board)
                d.rectangle((LEFT,board.height-5,LEFT+round((WIDTH-2*LEFT)*t),board.height-3),fill=ACCENT)
                frames[cam]=board
                size=board.size
        for i,j,ims in workers.map(column,[(i,j,f,2) for i in range(4) for j in range(2)]):
            for cam,im in ims.items():
                if key:paste(sheets[cam,ACTORS[j]],im,i,round(t*2))
                if movies:paste(frames[cam],im,i,j)
        for cam,page in frames.items():
            page.save(temp/f'{cam}-{f}.png',compress_level=1)
        if key:print('take',take,'at',t,round(time.monotonic()-started,1),'s',flush=True)
    for (cam,actor),page in sheets.items():
        store(page,DEST/NAMES[take-1]/f'{actor}-{cam.lower()}.jpg')
    if movies:
        path=DEST/(NAMES[take-1]+'.mp4')
        with encode(path,size) as pipe:
            for cam in CAMERAS:
                for f in range(a,b+1):
                    with Image.open(temp/f'{cam}-{f}.png') as im:frame=im.tobytes()
                    for _ in range(13 if f in (a,b) else 1):
                        pipe.write(frame)
        print(path,round(time.monotonic()-started,1),'s',flush=True)


def detail(streams,workers):
    # Exact same camera span per row. No displaced layers or overlays.
    for j,actor in enumerate(ACTORS):
        for tag,shotlist in [
            ('vowels',[(1,0.,0,0,'Smile'),(1,1.,22,-6,'AA'),(2,0.,-37,0,'OO')]),
            ('seal',[(2,.5,20,0,'Halfway'),(2,1.,0,0,'Closed'),(2,1.,90,0,'Closed in profile')]),
            ('pressure',[(3,.5,0,0,'Approach'),(3,1.,8,-14,'FF contact'),(3,1.,82,-8,'FF contact in profile')]),
            ('tongue',[(5,0.,0,0,'L onset'),(5,0.,33,-22,'L onset from below'),(5,.50,12,-8,'Release')]),
            ('lids',[(4,0.,0,0,'Downward gaze'),(4,.5,0,0,'Closure'),(4,.67,25,-20,'Reopening')])]:
            page=title([f'{row}    ·    frame {frame_at(take,t)}' for take,t,az,el,row in shotlist],
                       actor.title()+'   /   '+tag.capitalize(),'CLOSE VIEW',
                       'Material point inspection   /   same field across candidates   /   central rays through the posed geometry')
            def one(pair):
                row,i=pair
                take,t,az,el,_=shotlist[row]
                s=streams[j][i]
                dat=s.scene(frame_at(take,t),48)
                if tag=='lids':
                    ctr=s.eyes['EyeLeft']+[0,-10,0]
                    span=57
                else:
                    ctr=s.landmarks['stomion']+[0,3,-7]
                    span=86
                im=render(dat,az,el,[-47,-24,42][row],w=W,h=H,span=span,center=ctr,ss=2,samples=42)
                return row,i,im
            for row,i,im in workers.map(one,np.ndindex(3,4)):
                paste(page,im,i,row)
            store(page,DEST/'detail'/f'{actor}-{tag}.jpg')


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--takes',type=int,nargs='+',choices=range(1,6))
    p.add_argument('--neutral',action='store_true')
    p.add_argument('--detail',action='store_true')
    p.add_argument('--stills',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    arg=p.parse_args()
    streams=stream_grid()
    full=not(arg.neutral or arg.detail or arg.takes)
    with ThreadPoolExecutor(arg.workers) as pool:
        if arg.neutral or full:neutral(streams,pool)
        if arg.detail or full:detail(streams,pool)
        for take in (range(1,6) if full else arg.takes or []):
            comparison(streams,take,pool,not arg.stills)

