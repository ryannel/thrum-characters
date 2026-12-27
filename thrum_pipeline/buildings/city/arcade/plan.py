"""One glazed bow window, two separate doors and two residential windows per shop."""

from math import isfinite
import re
from random import Random

from ..harbour.plan import House

TRADES = {
    "Books": ("FENN  BOOKS","THE  OLD  BINDERY","THE  READING  ROOM"),
    "Tea": ("CEDAR  TEA","SAFFRON  &  LEAF","THE  TEA  CHEST"),
    "Fabric":("REED  &  CO","SILK  MERCHANTS","HEM  &  HAWTHORN"),
    "Maps":("THE  CHART  ROOM","FIELD  &  ATLAS","MORRIS  MAPS"),
    "Pots":("POTTER  &  SON","THROWN  CLAY","LINNET  HILL"),
    "Florist":("SWEETBRIAR","FERN  &  VINE","WILD  THYME"),
    "Cafe":("THE  SUGAR  HOUSE","THE  WREN","CLOVER  CAFE"),
    "Wine":("CHARLES  VINTNERS","THE  CELLAR","BOTTLE  &  CASK"),
}
PAINT=("BlackLacquer","BlackLacquer","DarkGreen","BlackLacquer","LampBlack")
STONE=("f2e6cf","efe1c5","e9dac3","f6ead7","edded2")


class Bow(House):
    @property
    def georgian(self):
        # Reuse the slate gable roof, rise and chimney calculation.
        return True

    @property
    def course(self):
        return self.lot["course"]

    @property
    def front(self):
        return self.lot["paint"]

    @property
    def shop_name(self):
        return self.lot["trade"]

    def validate(self):
        item=self.lot
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,18}",self.id) or self.id=="Road":
            raise ValueError("Check shop ID")
        if not (4.12<=self.w<=6.8 and 8<=self.depth<=18 and 9<=self.height<=12.6 and 3.25<=self.course<=4.2):
            raise ValueError("Check width, depth, shop height and cornice")
        if not (re.fullmatch(r"[A-Za-z0-9 &'.-]{1,32}",item["label"]) and item["label"].strip()
            and re.fullmatch(r"[A-Z0-9]{1,4}",item["number"])
            and re.fullmatch(r"[0-9a-f]{6}",item["wall"])
            and self.front in (*PAINT,"Marine","Claret","Navy","Olive","Pine")
            and item["trade"] in TRADES
            and all(type(item[k]) is bool for k in ("trellis","plants","sign"))):
            raise ValueError("Check shop colours, number, trade and details")
        if len(item["floors"])!=2 or any(len(row)!=1 for row in item["floors"]):
            raise ValueError("Expected one casement on each of two upper floors")
        x,z,w,h=item["display"]
        if not (.37<=z<=.8 and 1.94<=h and z+h<=self.course-.48 and 1.86<=w<=3.96 and min(x,self.w-x)-w/2>=1.09):
            raise ValueError("Leave a door on either side of the display")
        last=self.course-.18
        for row in item["floors"]:
            u,b,s,t=row[0]
            if not (all(map(isfinite,(u,b,s,t))) and 1.43<=s<=2.96 and 1.41<=t<=2.8
                and min(u,self.w-u)-s/2>=.52 and b>=last+.285 and b+t<=self.height-.45):
                raise ValueError("Check upper casement clearance")
            last=b+t


def plans(survey,style,full=()):
    if full:
        raise ValueError("Bow-front shop houses provide exteriors only")
    if (not survey.get("lots") or survey.get("issues") or len(survey["lots"])!=survey["count"]
        or style.get("kit")!="bow" or survey.get("kit")!="bow"):
        raise ValueError("Resolve the bow-front row before building")
    cuts=[0]
    out=[]
    for data,look in zip(survey["lots"],style["lots"],strict=True):
        if set(data)!={"id","width","eave","display","floors"} or set(look)!={"trade","label","depth","wall","paint","trellis","plants","number","sign"}:
            raise ValueError("Check the measured shop or its art direction")
        item=dict(family="harbour",kit="bow",frame="Ivory",course=survey["course"],
             dormers=[],gable=None,attic=None,**data,**look)
        p=Bow(item,cuts[-1],"shell")
        p.validate()
        cuts.append(round(cuts[-1]+p.w,3))
        out.append(p)
    if (len(set(p.id for p in out))!=len(out) or cuts!=survey.get("cuts",cuts)
        or cuts[-1]!=survey["length"]):
        raise ValueError("Check IDs and lot divisions")
    return out


def art(seed,count,first=1,step=2):
    rng=Random(seed)
    trade=list(TRADES)
    names=set()
    result=[]
    for i in range(count):
        if i%len(trade)==0:rng.shuffle(trade)
        key=trade[i%len(trade)]
        label=rng.choice([name for name in TRADES[key] if name not in names])
        names.add(label)
        result.append(dict(trade=key,label=label,depth=11.6,number=str(first+i*step),
                 trellis=i==count-1,plants=rng.random()<.54,sign=i%3==1,
                 paint=rng.choice(PAINT),wall=rng.choice(STONE)))
    return dict(kit="bow",lots=result)
