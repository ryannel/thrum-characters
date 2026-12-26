"""An offline view of the two warm-worker runs. Show original samples and range maps."""

import json


def page(names, report, records, *, packed):
    details = {}
    for who in ("a", "b"):
        for view in names:
            pair = report["pairs"][who][view]
            for k in ("first", "second"):
                n = pair[k]
                row = records[n]
                info = report["measurements"][n]
                details[n] = dict(
                    path=n + "/" + n if packed else n,
                    depth="inputs/" + next(iter(row["inputs"])),
                    exact=pair["maximum"] == 0,
                    angle=info["angle"],
                    iou=info["outline"]["iou"][1],
                )
    return (
        TEMPLATE.replace(
            "__DATA__", json.dumps(details, sort_keys=True).replace("<", "\\u003c")
        )
        .replace("__NAMES__", json.dumps(names))
        .encode()
    )


TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Orla · Ten cameras</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:18px 22px 30px;max-width:1390px;background:#15191a;color:#ecf0ee;font:15px/1.45 system-ui,sans-serif}
header,nav,footer,figcaption,.links{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header,footer,figcaption{justify-content:space-between}h1{font-size:21px;font-weight:580;margin:0}header{margin-bottom:10px}
nav{margin-bottom:10px}button,select{cursor:pointer;border:1px solid #495053;border-radius:4px;padding:7px 12px;color:inherit;background:#262b2c;font:inherit}
button:hover,select:hover{border-color:#a2e3cd}button[aria-pressed=true]{background:#adead5;color:#10352e;border-color:transparent}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}figure{margin:0;min-width:0}
main img{display:block;width:100%;height:clamp(280px,calc(100vh - 248px),900px);object-fit:contain;background:#212627}
a{color:#adead5;text-underline-offset:3px}figure>a{cursor:zoom-in}figcaption{margin:8px 0 2px}
small,p,footer{font-size:13px;color:#bfc9c7}p{margin:4px 0 0}footer{margin-top:10px;padding-top:10px;border-top:1px solid #333c3b}
#summary{font-variant-numeric:tabular-nums}strong{font-weight:550;color:#edf1ef}
@media(max-width:700px){body{padding:10px}button,select{padding:6px 8px}main img{height:56vw}h1{font-size:19px}nav{gap:4px}}
</style>
<header><h1>Orla <span style="color:#82b5a4">/</span> Ten cameras</h1>
<div class="links"><select id="compare" aria-label="Comparison">
<option value="a0b0">Orla and second character</option><option value="a0a1">Orla · repeat</option>
<option value="b0b1">Second character · repeat</option><option value="a0ga">Orla and guide</option>
<option value="b0gb">Second character and guide</option></select>
<button id="back" aria-label="Previous camera">←</button><button id="next" aria-label="Next camera">→</button></div></header>
<nav id="angles" aria-label="Camera"></nav>
<main><figure></figure><figure></figure></main>
<footer><span id="summary" aria-live="polite"></span><span>Vanilla Krea 2 Turbo · seed 707 · 768 × 1152 · 8 steps</span></footer>
<p>Use ← and → to change camera. Select a photograph for the original pixels.
Both passes use the same seed and a depth guide for each camera. The guide sets the outline.
A match measures repeatability on one A40. Likeness, skin lighting and sculpting accuracy still need review.</p>
<script>
const data=__DATA__,labels=__NAMES__,views=Object.keys(labels),el=id=>document.getElementById(id);
let index=0;
function move(direction){index=(index+direction+views.length)%views.length;draw()}
el('next').onclick=()=>move(1);el('back').onclick=()=>move(-1);
el('compare').onchange=draw;
for(const [i,name] of Object.values(labels).entries()){
 const b=document.createElement('button');b.textContent=name;b.onclick=()=>{index=i;draw()};el('angles').append(b);
}
document.addEventListener('keydown',ev=>{
 if(ev.target.tagName==='SELECT'||ev.altKey||ev.metaKey||ev.ctrlKey)return;
 if(ev.key==='ArrowRight'||ev.key==='ArrowLeft'){ev.preventDefault();move(ev.key==='ArrowRight'?1:-1)}
});
function draw(){
 const view=views[index],mode=el('compare').value, pair=[mode.slice(0,2),mode.slice(2)];
 Array.from(el('angles').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
 const figs=document.querySelectorAll('figure');
 pair.forEach((s,i)=>{
  const guide=s[0]==='g', key=guide?s[1]+'0':s, row=data['dt'+key+view];
  const photo=guide?row.depth:row.path+'.png';
  const label=guide?'Synthetic depth guide':(key[0]==='a'?'Orla':'Second character')+' · pass '+(+key[1]+1);
  figs[i].innerHTML='<a target="_blank" rel="noopener" href="'+photo+'"><img alt="'+label+' · '+labels[view]+'" src="'+photo+'"></a>'+
  '<figcaption><strong>'+label+'</strong>'+(guide?'<small>3D mannequin</small>':'<div class="links"><a href="'+row.path+'.txt">Prompt</a><a href="'+row.path+'.json">Graph</a></div>')+'</figcaption>';
 });
 const row=data['dt'+pair[0]+view], [yaw,tilt]=row.angle;
 el('summary').textContent='Camera '+(index+1)+' / 10  ·  Yaw '+yaw+'°  ·  Elevation '+tilt+'°  ·  '+
 (pair[0][0]===pair[1][0]?(row.exact?'Identical RGB in both passes':'Pixels differ across passes'):
 pair[1][0]==='g'?'Estimated silhouette overlap '+(100*row.iou).toFixed(1)+'%':'First pass on both guides');
}
draw();
</script></html>"""
