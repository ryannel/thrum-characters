"""Close-ups at the original native coordinates, geometry only on every sheet."""
from common import HERE,read,np
from cells_readback import classified,classification
from render import Source,page,label,frame,extract,export,Image,ImageDraw,TEXT,DIM,MINT,GOLD,FIRE,BG
from clay.score import windows
from turnaround.fields import measurement
from turnaround.ray_check import COLOURS
import cv2


def plate(n):
    w,h=1648,1460
    im=page(w,h,n+'     /     profile tip','Which depth intervals can fit the other outlines?',
            'Each row uses one profile camera. The four, eight and ten directions include the source. It never tests itself.')
    draw=ImageDraw.Draw(im)
    for x,tag,col in [(38,'Tip window',GOLD),(250,'Possible point',COLOURS[1]),
                      (501,'Range conflict',COLOURS[2]),(778,'Outline conflict',COLOURS[3]),
                      (1052,'No measured depth',COLOURS[5])]:
        draw.rectangle((x,165,x+19,184),fill=tuple(col))
        label(im,(x+29,174),tag,19,TEXT,'normal','lm')
    labels=['Source depth','Four main','Add diagonals','Add high and low']
    for i,tag in enumerate(labels):
        label(im,(196+i*356,222),tag,23,MINT,'bold')
    row=0
    for kind in ('saved','direct'):
        s=Source(n,kind)
        records=read(HERE/n/(kind+'-cells.json'))['views']
        for k in ('left','right'):
            y=264+row*282
            record=records[k]
            dom,valid,maps=classified(s,k)
            view=measurement(s.native,k,s.raw)
            _,region,mask=windows(view,s.fixture,dom)['tip']
            fixed=np.zeros(dom.shape,bool)
            fixed[region]=mask
            b,a=np.where(fixed)
            centre=(.5*(a.max()+a.min()),.5*(b.max()+b.min()))
            size=(342,234)
            box=frame(centre,view.camera.scale*48,size)
            edge=cv2.morphologyEx(fixed.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((3,3),'uint8'))>0
            label(im,(34,y+70),'Saved' if kind=='saved' else 'Replacement',21,TEXT,'bold')
            label(im,(34,y+108),k.title(),22,DIM)
            for i,group in enumerate(('depth','main','ring','all')):
                x=196+i*356
                if group=='depth':
                    viewdata=np.array(s.depth(k))
                    cap=f"{int((valid&fixed).sum()):,} valid rays"
                else:
                    codes=classification(dom,valid,maps,group)
                    viewdata=COLOURS[codes]
                    count=record['regions']['tip'][group]
                    assert count['rangeOnly']==int(((codes==2)&fixed).sum())
                    cap=f"{count['rangeOnly']:,}   ·   {count['rangeOnly']/count['valid']:.1%} range conflict"
                viewdata[edge]=GOLD
                im.paste(extract(Image.fromarray(viewdata),box,size),(x,y))
                label(im,(x,y+242),cap,18,DIM)
            row+=1
    label(im,(34,1410),'Each valid tip ray shown here admits some position when its own depth interval is removed.',19,TEXT)
    export(im,HERE/n/'cells.jpg')


if __name__=='__main__':
    for name in ('orla','arun'):
        plate(name)
