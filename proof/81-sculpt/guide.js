import {serialize} from './state.js'

// Each observation is attached to the exact pair in a checked-in report.
export function comparisons({trials={},withheld={},control={}},catalog){
  const keys=new Set(catalog.map(r=>r.key))
  const cases=[]
  function add(topic,title,finding,a,b,v,view={}){
    if(keys.has(a)&&keys.has(b)){
      cases.push({topic,title,finding,b,v,href:serialize({a,b,v,...view})})
    }
  }
  const {orla,gatehouse,dragon}=trials
  const reel=control['0.017']
  add('Registration','Camera choices change the shape',
    'Adjusting six cameras restores much of the dragon before any depth or normal fitting.',
    dragon?.nominal,dragon?.strict,0)
  add('Body','One outline hides duplicate surfaces',
    'Assuming a rounded section along each arm removes most duplicates. The fingers still merge.',
    orla?.fit,orla?.guided,2)
  add('Building','The passage survives',
    'The shared fit leaves the doorway open. The clearer recesses on B come from a new planar solid.',
    gatehouse?.fit,gatehouse?.planes,1)
  add('Dragon','The pink wings are supplied',
    'The front mask guides a membrane. Its thickness, sweep and attachment are assumptions.',
    dragon?.fit,dragon?.guided,8,{mode:'support'})
  add('Regression','The back gets worse',
    'The wing fit misses more of the rear outline. Blue shows missing shape, orange shows excess.',
    dragon?.fit,dragon?.guided,5,{mode:'errors'})
  add('Withheld view','Four views leave thick slabs',
    'From above, silhouette overlap falls to 34%. Camera and shape errors both count.',
    withheld.dragon?.strict,withheld.dragon?.both,8)
  add('Known geometry','The exterior can transfer',
    'With exact fields, both fits exceed 97% overlap at this unused angle. Neither recovers the hole.',
    reel?.depth,reel?.both,10)
  add('Information limit','Two possible interiors',
    'All ten fit images are identical for these two targets. From above, a stop appears inside B.',
    reel?.open,reel?.stop,11,{mode:'depth',source:'depth',z:2})
  add('Missing evidence','The fit seals the bore',
    'The ten-view fit blocks all 540 through rays. The open reference on B makes the error visible.',
    reel?.both,reel?.open,11,{mode:'errors',source:'mask',z:2,mx:.5,my:.5,note:'Filled bore'})
  add('Extra observation','Looking down the bore changes the fit',
    'One extra view restores 447 of 540 through rays. The orange rim is still wrong.',
    reel?.both,control.axialFit?.both,11,{mode:'errors',source:'mask',z:2})
  return cases
}

export async function fillGuide(container,catalog,json){
  const cases=comparisons(await json('study.json'),catalog)
  const links=await Promise.all(cases.map(async row=>{
    const record=await json('data/'+row.b+'.json')
    const frame=record.frames[row.v]
    const a=document.createElement('a')
    a.href=row.href
    const image=new Image()
    image.alt=''
    image.src='data/'+frame.images.source
    const text=document.createElement('span')
    const heading=document.createElement('strong')
    heading.textContent=row.title+' ↗'
    const topic=document.createElement('small')
    topic.textContent=row.topic+' · '+frame.name
    text.append(topic,heading,document.createTextNode(row.finding))
    a.append(image,text)
    return a
  }))
  container.replaceChildren(...links)
  if(!links.length)container.textContent='The measured builds are absent. Review the local subjects using the header, or restore the original records.'
}
