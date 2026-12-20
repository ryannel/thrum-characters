"""Report the controlled first-update differences without changing the baseline."""
from common import HERE, read, sha, np
from sensitivity import CASES, measure, XCOL
from report import num, table, csv_file


def main():
    variants = dict(ordinary='Original weights', fixed='Freeze weights', soft='Pseudo-Huber',
         noNormals='Omit normal term', noBending='Omit bending', neither='Omit both terms',
         flat='Quadratic', basis='Linear projection')
    rows, data, patches, stages = [], [], [], []
    for n in ('orla','arun'):
        folder = HERE/n/'section-response'
        record = read(folder/'sensitivity.json')
        assert record['program']==sha(HERE/'sensitivity.py')
        assert record['design']==sha(HERE/'frozen.json')
        assert record['baseline']==sha(folder/'ten.json') and record['reference']==sha(folder/'inputs.json')
        assert record['unperturbedMaxDifferenceMm']==0
        assert record['widthMm']==4.375
        np.testing.assert_array_equal(record['x'],XCOL)
        want = np.array(read(folder/'inputs.json')['intendedMm'])
        orig = read(folder/'ten.json')
        assert set(record['cases'])==set(CASES)
        for label in CASES:
            item = record['cases'][label]
            for k,change in item.items():
                measured = measure(np.asarray(change['columnMm']),want)
                keys = ('negativeX','positiveX','all','rms')
                values = [change[f] for f in keys]
                np.testing.assert_allclose(values,[measured[f] for f in keys],rtol=0.,atol=1.e-12)
                data.append([n,label,k,*values])
            a = item['proposal']
            p = item.get('third',a)
            rows.append([n.title(),variants[label],num(a['all'],4),
                         *[num(item[f]['all'],4) if f in item else '—' for f in ('first','second','third')],
                         num(p['negativeX'],4),num(p['positiveX'],4)])
        for label in ('negativeX','positiveX'):
            for key,source in (('front','Portrait'),('atlasFront','Sheet')):
                p = record['patch'][label][key]
                patches.append([n.title(),source,'−' if label=='negativeX' else '+',p['pixels'],
                          num(p['residualMm']),num(p['deltaMm']),num(p['w'],3),
                          num(p['secant'],3),p['nonpositive']])
        for k,t in (('landmark ranges','First pass'),('range cage','Joint'),('fine','Fine'),('GLB','GLB')):
            a,b = [np.array(orig[sign]['trace'][k]['depth']) for sign in ('minus','plus')]
            got = measure(.5*(b-a),want)
            if k=='landmark ranges':
                np.testing.assert_allclose(got['columnMm'],record['cases']['ordinary']['third']['columnMm'],
                                           rtol=0.,atol=1.e-6)
            stages.append([n.title(),t,*[num(got[f],4) for f in ('negativeX','positiveX','all')]])
            data.append([n,'trace',k,*[got[f] for f in ('negativeX','positiveX','all','rms')]])
    lines = ['# Why does the same edit move one side more?','',
      '[Signed section test](section-response.md) · [Study](README.md) · [All coefficients](sensitivity.csv) · '
      '[Orla](orla/section-response/sensitivity.json) · [Arun](arun/section-response/sensitivity.json) · '
      '[Log](checks/sensitivity.txt)','',
      'The two bumps are symmetric. On Arun the ten-view export recovers 44.1% of the commanded '
      'change on the negative X side and 19.7% on positive X. Part of the difference is already '
      'present after the first three frontal iterations. At that point neither profiles nor '
      'obliques have entered the range solve. On Orla the larger difference emerges later.','',
      'The coordinate signs refer to the displayed frontal camera. Each half omits the centre '
      'column. The combined coefficient includes all 209 columns. All three are projections of '
      'the signed depth change onto the intended change. The following measurements come from '
      'the original two end-to-end runs for each person.']
    table(lines,['Person','Stage','−X','+X','Whole'],stages,2)
    lines += ['## How much changes when the weights stay fixed?','',
      'Replay only the [initial registration](../../pipeline/clay/depth_fit.py). Store the per-pixel '
      'Cauchy weights at each iteration on the unmodified inputs. Use that sequence on both the raised '
      'and recessed fields. Without a depth edit this reproduces every measured column at every step '
      'exactly. Under the edit, Arun’s positive side now recovers 19.7% at the end of registration, '
      'up from 10.9%. The difference between sides falls from 8.1 to 3.0 percentage points. The weight '
      'change therefore accounts for part of the uneven response. The two sides of the actual face, '
      'including their starting geometry and measured slopes, need not be symmetric.','',
      'Proposal is the first computed movement before multiplying by 0.87 and limiting strain. The '
      'next columns follow the actual applied updates. The last two columns split the third update '
      'by side. For the linear projection they split just the proposal.']
    table(lines,['Person','Change','Proposal','After 1','After 2','After 3','−X','+X'],rows,2)
    lines += [
      '* Pseudo-Huber uses the square root of the original residual weight. Quadratic gives all residuals '
      'the same weight before geometry and measurement confidence.',
      '* Omission tests remove the tangent-normal penalty, the thin-plate penalty or both. '
      'The other constraints on spatial variation and total displacement remain. Their effects interact.',
      '* Linear projection replaces the frontal residuals with the known displacement alone on the '
      'same visible first hits and subdivision basis. It keeps the numerical diagonal and image weights. '
      'It omits surface priors, normal penalties, robust weighting and step limits. This is a local '
      'capacity test. It gives no guarantee of a viable full mesh.','',
      '## Where the weighting changes','',
      'These are medians on the original packed grids within 1.5 mm horizontally and 1 mm vertically '
      'of each centre. Both centres are on the original 19 mm section. The signed residual e is requested '
      'depth minus initial rendered depth. The unsigned change d comes from the positive bump. Both are in '
      'model mm. The weighting function is w(e) = 1 / (1 + (e / 4.375)²). The secant is the change in '
      'e × w(e) between e − d and e + d divided by 2d. The last column counts nonpositive secants.']
    table(lines,['Person','Field','X','Rays','e','d','Weight','Secant','≤ 0'],patches,3)
    lines += [
      'On Arun’s positive side the two fields ask for changes in opposite directions at the start. '
      'The typical weighted response in each is less than a quarter of the imposed differential. '
      'The secant describes one term in the right-hand side. It cannot predict the final displacement '
      'alone. The matrix weights also change, a blurred residual contributes to the target, and '
      'neighbouring controls share the motion.','',
      'These runs explain attenuation in a specific inconsistent test. Giving every conflicting ray '
      'more influence can also propagate wrong depth. The alternate updates stop before the joint fit '
      'and do not replace any exported candidate.','']
    (HERE/'sensitivity.md').write_text('\n'.join(lines))
    csv_file(HERE/'sensitivity.csv',['person','case','step','negativeX','positiveX','all','rmsMm'],data)
    print('Verified',len(data),'responses and',len(patches),'patches')


if __name__=='__main__':
    main()
