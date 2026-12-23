"""One photograph, nested windows. All rectangles are half-open photo coordinates."""
import math

SIZE = (5632,8448)
PHOTO = "cab98380570fc4e2b96a481164346e77a50deb68ae6db98db2aec7c31c751e45"
FIELDS = "993a0eb47b9a842abaaf2da899cca0e4e82dcb8b5ab97954b1d6ce6f5f8b8dbd"
MODELS = "9bfc2d9e66a23e07bd9c2deb46f6299d682fe25103e2368d1098a219d8b654a7"
INPUT = (768,1024)


def windows(joints,base):
    """Cover both sides of each visible joint. 5 wider audit boxes stay out."""
    if len(joints)!=63 or any(len(p)!=3 or not all(math.isfinite(float(x)) for x in p)
                               for p in joints):
        raise ValueError("Check body and hand joints")
    xy = [(round(float(x)*SIZE[0]),round(float(y)*SIZE[1])) for x,y,_ in joints]
    if not all(0<=x<SIZE[0] and 0<=y<SIZE[1] for x,y in xy):
        raise ValueError("Check pose coordinates")
    result = {}
    def place(key,centre,w,*,level="part",reserve=False,phases=4):
        h = w*4//3
        x = max(0,min(SIZE[0]-w,round(centre[0]-w/2)))
        y = max(0,min(SIZE[1]-h,round(centre[1]-h/2)))
        box = [x,y,x+w,y+h]
        if w%3 or key in result or (not reserve and key.startswith("test")):
            raise ValueError("Check window")
        result[key] = dict(box=box,level=level,reserve=reserve,phases=phases)
    def mix(a,b,t=.5):
        return [(1.-t)*x+t*y for x,y in zip(a,b,strict=True)]
    shoulder,hip,knee = [mix(xy[i],xy[i+1]) for i in (5,9,11)]
    place("neck",mix(xy[0],shoulder,.86),1536)
    place("upper",mix(shoulder,hip,.22),2112)
    place("waist",mix(shoulder,hip,.59),1920)
    place("pelvis",hip,2304)
    place("thighs",mix(hip,knee,.4),2496)
    place("testTorso",mix(shoulder,hip,.39),2688,level="check",reserve=True)
    for side in range(2):
        i = str(side)
        s,e,q,k,a = [xy[t+side] for t in (5,7,9,11,13)]
        wrist = xy[(62,41)[side]]
        place("arm"+i,mix(s,e,.37),1536)
        place("forearm"+i,mix(e,wrist,.3),1536)
        place("testArm"+i,mix(s,wrist,.54),2112,level="check",reserve=True)
        place("leg"+i,mix(q,k,.35),1344)
        place("knee"+i,mix(q,k,.89),1152)
        place("calf"+i,mix(k,a,.36),1152)
        place("ankle"+i,mix(k,a,.81),1056)
        place("testLeg"+i,mix(k,a,.08),2304,level="check",reserve=True)
    # Reuse the archived crop coordinates for a direct, repeated range
    # measurement. Keep the original dx=0 predictions as a replay check.
    for name in ("head","hand0","hand1","foot0","foot1"):
        x,y,a,b = base[name]
        centre = [(x+a)*.5,(y+b)*.5]
        place(name,centre,a-x,level="anchor",phases=16)
        if result[name]["box"]!=[x,y,a,b]:
            raise ValueError("Recovered a different original crop")
    place("crown",xy[0],1152,level="fine")
    place("face",xy[0],768,level="fine")
    for idx in range(2):
        u = xy[21:42] if idx==0 else xy[42:63]
        centre = [(min(p)+max(p))*.5 for p in zip(*u,strict=True)]
        place("digits"+str(idx),centre,864,level="fine")
        toe = xy[15:18] if idx==0 else xy[18:21]
        centre = [(min(p)+max(p))*.5 for p in zip(*toe,strict=True)]
        place("toes"+str(idx),centre,960,level="fine")
    if len({tuple(row["box"]) for row in result.values()})!=len(result):
        raise ValueError("Duplicated window")
    return result


def offsets(task,window):
    """Retain the full raw shifted tensor and record its input origin."""
    if task=="normal":
        return [(2,0)] if window["level"]=="anchor" else [(0,0)]
    if task!="pointmap" or window.get("phases") not in (4,16):
        raise ValueError("Unknown observation")
    cycle = (0,1,-1,2)
    return [(x,y) for y in (cycle if window["phases"]==16 else (0,)) for x in cycle]
