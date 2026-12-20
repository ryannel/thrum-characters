from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_enamel import compare


class PairedColour(unittest.TestCase):
    def setUp(self):
        def patch(k):
            return dict(ref=dict(rgb=[182,145,120],luma=[110,148,158,175]),
                        web=dict(rgb=[182,145,120+k],luma=[110,148,158,175]),
                        samples=100,overlap=.82)
        self.old={'person':{'stretch':{'maxilla.center':patch(6),'maxilla.lateral':patch(3),
                                        'maxilla.rear':patch(1),'mandible.center':patch(2)}}}
        self.new=deepcopy(self.old)
        self.new['person']['stretch']['maxilla.center']=patch(0)
        self.new['person']['stretch']['maxilla.lateral']=patch(4)

    def test_one_adverse_region_survives_better_mean(self):
        report=compare(self.old,self.new)['summary']
        result=report['maxilla']['centralThroughSide']
        self.assertEqual(result['regions'],2)
        self.assertEqual(result['worse']['redMinusBlue'],1)
        self.assertEqual(result['before']['redMinusBlue'],4.5)
        self.assertEqual(result['after']['redMinusBlue'],2.)
        self.assertEqual(report['maxilla']['rear']['before'],report['maxilla']['rear']['after'])
        self.assertEqual(report['mandible']['centralThroughSide']['worse']['rgb'],0)

    def test_missing_changed_or_empty_support_is_not_a_comparison(self):
        for key,value in [('samples',12),('overlap',.21),('ref',{})]:
            other=deepcopy(self.new)
            other['person']['stretch']['maxilla.center'][key]=value
            with self.assertRaises(ValueError):compare(self.old,other)
        self.new['person']['stretch'].pop('maxilla.rear')
        with self.assertRaises(ValueError):compare(self.old,self.new)
        with self.assertRaises(ValueError):compare({},{})

    def test_nonfinite_samples_are_rejected(self):
        self.new['person']['stretch']['maxilla.center']['web']['rgb'][1]=float('nan')
        with self.assertRaises(ValueError):compare(self.old,self.new)
