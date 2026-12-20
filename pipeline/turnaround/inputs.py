"""Pack a single reviewed portrait atlas. Keep raw observation hashes and pixels separate."""
from pathlib import Path
import numpy as np
from banana import sha
from beard import evidence
from clay.observations import HELD, dense_inputs, jaw_support, all_views
from . import admit, capture, conditioning, scaled_recipe


def close_up(portrait,folder):
    """Optional one-image observations. Reject other identities or mixed resolutions."""
    from clay.observations import portrait_inputs
    from PIL import Image
    if sha(folder/'front.png')!=sha(portrait):
        raise ValueError('Close-up observations must come from the chosen portrait')
    with Image.open(portrait) as src:
        for kind in ('mask','depth','normal'):
            with Image.open(folder/(kind+'.png')) as field:
                if field.size!=src.size:
                    raise ValueError('Unregistered close-up '+kind)
    return portrait_inputs(folder)


def pack(portrait,recipe,atlas,fields,out,review,*,reference=None,legacy=False,portrait_fields=None,
         meter_mask=None):
    """No known cast, character folder, previous build or portrait maps required."""
    recipe = scaled_recipe(recipe)
    ref = portrait if reference is None else reference
    if ref!=portrait:
        if legacy:
            from .illumination import checked_conditioning
            if ref!=checked_conditioning(atlas/'balanced.png',portrait.parent):
                raise ValueError('Missing provenance for old exposure correction')
        elif ref!=conditioning.conditioned(portrait,atlas,meter_mask=meter_mask):
            raise ValueError('Different source of the atlas')
    plate = admit.approved(atlas,ref,review,legacy=legacy)
    for role in ('depth','normal'):
        receipt = capture.check(fields/(role+'.png'),role,plate)
        if receipt.get('approvedReview',review)!=review:
            raise ValueError('Different approved colour plate for '+role)
    values,hashes = dense_inputs(atlas,fields,portrait.parent,reference=ref)
    hashes.update(front=sha(portrait),conditioning=sha(ref))
    color,points = conditioning.frontal(portrait)
    confidence,occ = jaw_support(evidence(color,points))
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/'identity.npy',points,allow_pickle=False)
    for held,part in ((False,'fit'),(True,'test')):
        data = {k:v for k,v in values.items() if (k.split('_')[0] in HELD)==held}
        np.savez(out/(part+'.npz'),**data)
    info = dict(inputs=hashes,fit=sha(out/'fit.npz'),test=sha(out/'test.npz'),
                jawConfidence=confidence,growth=occ,recipe=recipe,outlineOnly=False,
                review=review,identity=sha(out/'identity.npy'))
    if portrait_fields is not None:
        from clay.observations import jaw_confidence
        original,digests = close_up(portrait,portrait_fields)
        np.savez(out/'portrait.npz',**original)
        # Use the same hash-checked landmark set for both the close-up
        # correspondence and its occlusion estimate.
        info['jawConfidence'],info['growth'] = jaw_confidence(portrait_fields)
        info.pop('identity')
        info['portrait'] = dict(sha256=sha(out/'portrait.npz'),inputs=digests)
    capture.save(out/'source.json',info)
    panels,_,_ = all_views(out)
    blocked = [k for k,p in panels.items() if p.depth is None or p.normal is None]
    if blocked:
        raise ValueError('Poor field registration in '+', '.join(blocked))
    return info
