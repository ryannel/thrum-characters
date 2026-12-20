"""One recorded attempt at a time. No credentials in the study, no billing changes."""
import argparse
from common import HERE, ROOT, CACHE, read, save, sha, saved
from turnaround import capture

PREVIOUS = ('75-photo-fit','76-coverage')
LIMIT = 15  # Ten initial, three in the range protocol and two paired normal controls.


def charge(usage):
    if not usage:
        return None
    count = usage.get('totalTokenCount',usage.get('total_tokens'))
    inputs = usage.get('promptTokenCount',usage.get('total_input_tokens'))
    modes = usage.get('candidatesTokensDetails',usage.get('output_tokens_by_modality',[]))
    images = sum(m.get('tokenCount',m.get('tokens',0)) for m in modes if m['modality'].lower()=='image')
    return round((inputs*1.50+(count-images-inputs)*7.50+images*30)/1.e6,6)


def ledger():
    groups = {}
    for key in (*PREVIOUS,HERE.name):
        root = (HERE.parent/key if key!=HERE.name else CACHE/'captures')
        attempts = []
        for f in sorted(root.glob('**/*-submission.json')):
            role = f.stem.split('-')[0]
            record = read(f)
            file = f.with_name(role+'.json')
            rec = read(file) if file.exists() else {}
            outcome = f.with_name(role+'-outcome.json')
            result = read(outcome) if outcome.exists() else {}
            received = rec.get('sha256')
            if received and not any(p.exists() and sha(p)==received for p in (file.with_suffix('.jpg'),file.with_suffix('.png'))):
                raise ValueError('Missing field or receipt differs')
            attempts.append(dict(folder=str(f.parent.relative_to(ROOT)),role=role,submission=record,
                result=result or dict(status='received' if received else 'unknown',sha256=received),
                receiptHash=sha(file) if rec else None,estimatedUSD=charge(rec.get('usage',result.get('usage')))))
        groups[key] = attempts
    entries = sum(groups.values(),[])
    report = dict(allowance=500,priorCount=sum(len(groups[k]) for k in PREVIOUS),currentCount=len(groups[HERE.name]),
                  rateSource='https://ai.google.dev/gemini-api/docs/pricing#gemini-nano-banana-3',
                  billingChanges=False,studyAttemptLimit=LIMIT,attempts=groups,
                  estimatedUSD=round(sum(x['estimatedUSD'] or 0. for x in entries),6),
                  unknownCharges=sum(x['estimatedUSD'] is None for x in entries))
    print(report['priorCount'],'prior,',report['currentCount'],'new, estimated USD',report['estimatedUSD'],
          'unknown',report['unknownCharges'],flush=True)
    save(HERE/'attempts.json',report)
    return report


def run(name,role,trial,review,paid):
    _,old,_ = saved(name)
    portrait = ROOT/'sources'/name/'front.png'
    folder = CACHE/'captures'/trial/name
    previous = None
    if trial=='metered':
        from turnaround.conditioning import conditioned
        capture.retry(portrait,CACHE/'captures/orbit'/name)
        portrait = conditioned(portrait,folder,create=True)
    if role=='sheet':
        if trial not in ('orbit','flat','metered'):
            raise ValueError('Not a colour experiment')
        if trial=='flat':
            previous = CACHE/'captures/orbit'/name
        source = portrait
        digest = sha(portrait)
    else:
        plate = old if trial=='same' else (CACHE/'captures/orbit'/name if trial=='repeat' else folder)
        if trial in ('wide','wide-repeat','normal-control'):
            if role!=('normal' if trial=='normal-control' else 'depth'):
                raise ValueError('Use the specified control field on the already-approved sheet')
            case = read(HERE/'cases.json')[name]
            plate = ROOT/case['atlas']
            portrait = ROOT/case['reference']
            if case['review']!=review or sha(plate/'review.json')!=review:
                raise ValueError('Different review')
            if trial=='normal-control':
                _,_,fields = saved(name)
                if capture.prompt(role,normal_control=True)!=read(fields/'normal.json')['prompt']:
                    raise ValueError('Different historical normal control')
        if trial=='balanced':
            from clay.poles import verified
            from turnaround.illumination import checked_conditioning
            plate = HERE.parent/'76-coverage/balanced'/name
            verified(plate,portrait.parent)
            portrait = checked_conditioning(plate/'balanced.png',portrait.parent)
        source = capture.plate(plate)
        digest = sha(source)
        if trial=='repeat' and role!='depth':
            raise ValueError('Only repeat depth')
    budget = ledger()
    prior = sum('/normal-control/' not in x['folder'] for x in budget['attempts'][HERE.name])
    if paid and (budget['currentCount']>=LIMIT or (trial!='normal-control' and prior>=13) or
            budget['estimatedUSD']+budget['unknownCharges']+1>=budget['allowance']):
        raise ValueError('Stop at recorded study limit')
    try:
        capture.submit(role,source,folder,paid=paid,expected=digest,previous=previous,
                       portrait=portrait,review=review,wide=trial in ('wide','wide-repeat'),
                       normal_control=trial=='normal-control',
                       legacy=trial in ('balanced','same') or (trial in ('wide','wide-repeat','normal-control') and case['previous']))
    finally:
        if paid:
            ledger()


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name',choices=['orla','arun','ledger'])
    cli.add_argument('role',choices=['depth','normal','sheet'],nargs='?')
    cli.add_argument('--trial',choices=['orbit','same','repeat','flat','metered','balanced','wide','wide-repeat','normal-control'],default='orbit')
    cli.add_argument('--review')
    cli.add_argument('--paid',action='store_true')
    a = cli.parse_args()
    if a.name=='ledger':
        ledger()
    else:
        run(a.name,a.role,a.trial,a.review,a.paid)
