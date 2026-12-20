"""The lip and tooth boundaries are different observations."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('scripts','pipeline')]
from inspect_smile_fit import PX,measurements,check_model,span


class SmileWidth(unittest.TestCase):
    def setUp(self):
        self.labels=np.zeros((8*PX,22*PX),'B')
        self.labels[2*PX:6*PX,3*PX:19*PX]=1
        self.labels[2*PX:4*PX,4*PX:8*PX]=2
        self.labels[2*PX:5*PX,9*PX:17*PX]=2
        self.labels[5*PX:6*PX,3*PX:19*PX]=5

    def test_disconnected_upper_teeth_and_unequal_corners(self):
        # Even when the lower teeth reach both lips, use upper enamel alone.
        m=measurements(self.labels)
        self.assertEqual(m['upper']['widthMm'],13.)
        self.assertEqual(m['opening']['widthMm'],16.)
        self.assertEqual(m['upper']['areaMm2'],32.)
        self.assertEqual(m['toLipMm'],[1.,2.])

    def test_macro_does_not_invent_a_lip_edge(self):
        self.assertEqual(measurements(self.labels,dental=True),{'upper':span(self.labels==2)})

    def test_registered_centre_separates_teeth_from_lip_movement(self):
        a=measurements(self.labels)['centreMm']
        self.assertEqual(a['opening'],4.)
        self.assertEqual(a['lower'],1.)
        self.assertEqual(a['lowerEdge'],-1.)
        self.assertEqual(a['lipBottom'],-2.)
        self.assertEqual(a['upperEdge'],-1.)
        self.assertAlmostEqual(sum(a[k] for k in ('upper','lower','other','gum')),4.)
        self.labels[self.labels==5]=1
        b=measurements(self.labels)['centreMm']
        self.assertIsNone(b['lowerEdge'])
        self.assertEqual(b['lower'],0.)
        self.assertEqual(b['opening'],a['opening'])
        self.assertEqual(b['other'],a['other']+1.)

    def test_background_island_and_one_pixel_border(self):
        self.labels[:PX,:PX]=2
        self.labels[2*PX,3*PX:4*PX]=2
        self.assertEqual(measurements(self.labels)['toLipMm'],[1.,2.])
        self.labels[2*PX:2*PX+2,3*PX:4*PX]=2
        m=measurements(self.labels)
        self.assertEqual(m['upper']['byHeightMm']['0.2'],14.)
        self.assertEqual(m['upper']['byHeightMm']['0.5'],13.)

    def test_closed_mouth_and_no_enamel(self):
        for lab in (self.labels>0,np.zeros_like(self.labels)):
            m=measurements(lab)
            self.assertIsNone(m['upper']['widthMm'])
            self.assertEqual(m['upper']['areaMm2'],0.)
            self.assertNotIn('toLipMm',m)

    def test_wrong_inputs_units_or_level_must_not_compare(self):
        info=dict(levels={'0':{},'1':{}},resources={'lod0.glb':'a','lod1.glb':'b'},
                  captureDigest='same',ipd=.066,pupilSpanMm=63.)
        check_model('x',info,'same',63.,0,'a')
        for args in (('other',63.,0,'a'),('same',62.,0,'a'),('same',63.,1,'a'),
                     ('same',63.,2,'c'),('same',63.,0,'edited')):
            with self.subTest(args=args),self.assertRaises(ValueError):
                check_model('x',info,*args)
