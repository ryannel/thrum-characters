"""One guided 8K colour request, or an offline plan, with no automatic map jobs."""
from pathlib import Path
import argparse
import importlib.util
import json
import sys
import os

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLDER=HERE.parent/'68-ten-view'
sys.path[:0]=[str(OLDER),str(ROOT/'pipeline')]
from capture import request,roster,sha,references
from turnaround.rig import VIEWS,prompt
from turnaround.check import detect,evaluate,assess
from turnaround.diagram import draw
from turnaround.verify import inspect_pixels,require_alignment
from turnaround import spheres


def sheet_review():
    # capture.py adds pipeline/ to sys.path. Its review.py reviews a rig,
    # whereas the sheet reviewer lives alongside the study 68 transport.
    spec=importlib.util.spec_from_file_location('ten_view_review',OLDER/'review.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.review


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def prepare():
    for ext in ('png','svg'):
        draw(HERE/('guide.'+ext))
    for guided,file in [(True,'prompt.txt'),(False,'text-camera.txt')]:
        (HERE/file).write_text(prompt(guide=guided))
    measurements=require_alignment(inspect_pixels(HERE/'guide.png'))
    first=HERE/'first'/'guide.png'
    checks=dict(guide=sha(HERE/'guide.png'),measurements=measurements)
    if first.exists():
        checks['previous']=dict(guide=sha(first),measurements=inspect_pixels(first))
    save(HERE/'diagram-audit.json',checks)
    markers={plane:[dict(camera=m['camera'],x=m['centre'][0]/measurements['width'],
                         y=m['centre'][1]/measurements['height'])
                    for m in measurements[plane]['cameras']] for plane in ('top','side')}
    save(HERE/'cameras.json',dict(guide=sha(HERE/'guide.png'),
         convention='Origin at pupil height on the interaural midline. +X image right from front, +Y up, +Z nose.',
         diagram=markers,
         cameras=[v.record() for v in VIEWS]))


def verify_guide():
    check=json.loads((HERE/'cameras.json').read_text())
    path=HERE/'guide.png'
    if check['guide']!=sha(path) or check['cameras']!=[v.record() for v in VIEWS]:
        raise ValueError('Camera guide differs from the requested views. Regenerate the guide.')
    require_alignment(inspect_pixels(path))
    return path


def audit(name,folder,output,guide=None,*,tolerance=7.5,description_only=False,text_only=False):
    record=json.loads((folder/'review.json').read_text())
    receipt=json.loads((folder/'sheet.json').read_text())
    path=next(p for p in (folder/'sheet.png',folder/'sheet.jpg') if p.exists())
    src=ROOT/'sources'/name
    inputs={p.name:sha(p) for p in references(name,guide,description_only=description_only,text_only=text_only)}
    if sha(path)!=record['sha256'] or receipt['sha256']!=record['sha256'] or receipt['inputs']!=inputs:
        raise ValueError('Input or reviewed sheet differs')
    if len(record['cells'])!=10:
        raise ValueError('Wrong number of views')
    with Image.open(path) as im:
        if list(im.size)!=record['size']:
            raise ValueError('Unexpected sheet size')
        # Read from the actual reviewed sheet, never from editable crop files.
        crops=[np.asarray(im.crop(cell['crop']).convert('RGB')) for cell in record['cells']]
    top=np.where(crops[0].min(2)<215)[0].min()
    recipe=json.loads((src/'recipe.json').read_text())
    result=assess(evaluate(detect(crops),recipe,top),crops,record,tolerance)
    result.update(sheet=record['sha256'],inputs=inputs,recipe=sha(src/'recipe.json'))
    save(output,result)
    print(output.relative_to(ROOT),result['status'],'flagged panels',result['blocked'],'inspect',result['inspect'])
    return result


def verify_clay(name):
    dest=HERE/name
    meta=json.loads((dest/'reference.json').read_text())
    path=dest/'target.jpg'
    if meta['input']!=sha(HERE.parent/'70-clay'/name/'clay.glb') or meta['requested']!=[v.record() for v in VIEWS]:
        raise ValueError('Clay or cameras changed. Review the reference before capture.')
    with Image.open(path) as im:
        if im.width*2!=im.height*5 or im.format!='JPEG':
            raise ValueError('Expected the 5 by 2 clay render')
        im.verify()
    return path


def generic_control(name,instruction):
    dest=HERE/'generic'
    guide=dest/'target.jpg'
    meta=json.loads((dest/'reference.json').read_text())
    if (meta['input']!=sha(ROOT/'templates/base.obj') or meta['target']!=sha(guide)
            or meta['requested']!=[v.record() for v in VIEWS]):
        raise ValueError('Generic mesh, guide or cameras changed')
    prior=json.loads((HERE/'description'/name/'sheet.json').read_text())
    if prior['inputs']!={'target.jpg':sha(verify_clay(name))} or instruction!=prior['prompt']:
        raise ValueError('Expected the original written prompt and fitted-clay control')
    print('Identical prompt verified. Generic guide SHA-256',meta['target'],flush=True)
    return guide


def sphere_control(name,original):
    prior=json.loads((HERE/'generic-control'/name/'sheet.json').read_text())
    if original!=prior['prompt']:
        raise ValueError('Written identity differs from the generic clay trial')
    guide=HERE/'spheres.png'
    instruction=spheres.instruction(original)
    if (HERE/'sphere-prompt.txt').read_text().strip()!=instruction:
        raise ValueError('Sphere instructions changed')
    with Image.open(guide) as im:
        print('Maximum marker error in pixels',max(spheres.check(im)))
    return guide,instruction


def generic_sheet():
    guide=HERE/'generic/target.jpg'
    meta=json.loads((guide.parent/'reference.json').read_text())
    if (meta['target']!=sha(guide) or meta['input']!=sha(ROOT/'templates/base.obj')
            or meta['requested']!=[v.record() for v in VIEWS]):
        raise ValueError('Generic camera reference changed')
    return guide


def portrait_prompt(name):
    # Preserve the first experiment's exact request when replaying it offline.
    receipt=HERE/'portrait-swap'/name/'sheet.json'
    if receipt.exists():
        legacy=(HERE/'portrait-swap-prompt.txt').read_text().strip()
        if json.loads(receipt.read_text())['prompt']==legacy:
            return legacy
    return (HERE/'portrait-transfer-prompt.txt').read_text().strip()


def swap_control(name,instruction):
    guide=generic_sheet()
    prior=json.loads((HERE/'generic-control'/name/'sheet.json').read_text())
    if prior['inputs']!={guide.name:sha(guide)}:
        raise ValueError('Generic camera reference changed')
    if instruction==prior['prompt']:
        raise ValueError('Expected a new character replacement prompt')
    print('Reusing the verified generic sheet with the new swap prompt.',flush=True)
    return guide


def trial(name,*,text_camera=False,clay_camera=False,description=None,generic=False,sphere=False,swap=False,short_swap=False,portrait_swap=False,paid=False,tolerance=7.5):
    description_only=description is not None
    if (generic or sphere or swap or short_swap) and not description_only:
        raise ValueError('Control requires --description')
    if description_only:
        instruction=description.read_text().strip()
        if not instruction:
            raise ValueError('Missing written identity')
        if swap or short_swap:
            guide=swap_control(name,instruction)
            variant='short-swap' if short_swap else 'swap-control'
            if short_swap:
                prior=json.loads((HERE/'swap-control'/name/'sheet.json').read_text())
                if prior['inputs']!={guide.name:sha(guide)} or prior['prompt']==instruction:
                    raise ValueError('Expected the same guide and a different prompt')
        elif sphere:
            guide,instruction=sphere_control(name,instruction)
            variant='sphere-control'
        else:
            guide=generic_control(name,instruction) if generic else verify_clay(name)
            variant='generic-control' if generic else 'description'
    elif portrait_swap:
        variant='portrait-swap'
        instruction=portrait_prompt(name)
        guide=generic_sheet()
    elif clay_camera:
        guide=verify_clay(name)
        variant='clay-camera'
        instruction=(HERE/'clay-prompt.txt').read_text()
    else:
        guide=None if text_camera else verify_guide()
        variant='text-camera' if text_camera else 'guided'
        instruction=prompt(guide=guide is not None)
        if (HERE/('prompt.txt' if guide else 'text-camera.txt')).read_text()!=instruction:
            raise RuntimeError('Refresh the saved prompts with --prepare')
    folder=HERE/variant/name
    path=request(name,folder,instruction.strip(),paid,guide,description_only=description_only)
    if path is None:
        print('Plan only. No colour, depth or normal request sent.')
        return
    sheet_review()(name,folder=folder,guide=guide,description_only=description_only)
    result=audit(name,folder,folder/'angles.json',guide,tolerance=tolerance,description_only=description_only)
    if result['blocked']:
        raise SystemExit('Camera or capture checks failed. The trial is retained for diagnosis. No map jobs.')
    print('Inspect the remaining views before separately considering any map requests.')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name',nargs='?')
    action=args.add_mutually_exclusive_group()
    action.add_argument('--prepare',action='store_true',help='Render the protractor and prompts locally')
    action.add_argument('--check-saved',action='store_true',help='Assess both colour trials from study 68')
    action.add_argument('--one-paid-sheet',action='store_true',help='Submit one request if the trial is missing')
    controls=args.add_mutually_exclusive_group()
    controls.add_argument('--text-camera',action='store_true',help='Same identity input with camera instructions in text only')
    controls.add_argument('--clay-camera',action='store_true',help='Use the ten rendered poses as the camera reference')
    controls.add_argument('--portrait-swap',action='store_true',help='Use the verified portrait followed by the stock HM08 sheet')
    controls.add_argument('--description',type=Path,help='Complete written character prompt with the clay sheet as the sole image')
    guides=args.add_mutually_exclusive_group()
    guides.add_argument('--generic-clay',action='store_true',help='Repeat a written prompt with the stock HM08 camera sheet')
    guides.add_argument('--spheres',action='store_true',help='Use the orientation chart with the same written character')
    guides.add_argument('--swap',action='store_true',help='Use a full replacement prompt with the generic guide')
    guides.add_argument('--short-swap',action='store_true',help='Compare a shorter replacement prompt with the same generic guide')
    args.add_argument('--tolerance',type=float,default=7.5)
    a=args.parse_args()
    if not 0<a.tolerance<90:
        args.error('Expected an angular tolerance between 0 and 90 degrees')
    if a.prepare:
        prepare()
    else:
        if not a.name:
            args.error('Expected a subject')
        name,=roster([a.name])
        if a.check_saved:
            os.environ['THRUM_OFFLINE']='1'
            for suffix,base in [('original',OLDER),('flat',OLDER/'flat')]:
                audit(name,base/name,HERE/name/(suffix+'.json'),tolerance=a.tolerance)
        else:
            trial(name,text_camera=a.text_camera,clay_camera=a.clay_camera,description=a.description,
                  generic=a.generic_clay,sphere=a.spheres,swap=a.swap,short_swap=a.short_swap,
                  portrait_swap=a.portrait_swap,paid=a.one_paid_sheet,tolerance=a.tolerance)
