"""Distinguish a changed cut from a change in the locks above it."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('scripts','pipeline')]
from inspect_nape import path_offsets,displaced,compare_fibres


class NapeAudit(unittest.TestCase):
    def setUp(self):
        y=np.array([5.,2.,2.,1.,-2.,-3.,-4.])
        self.g=np.stack([y*0,y,y*0],axis=1)[None,:,:]

    def test_exact_trim_and_resampling_are_on_the_original_path(self):
        short=self.g.copy()
        short[0,:,1]=np.linspace(5.,-1.,len(short[0]))
        np.testing.assert_allclose(path_offsets(self.g,short),0.,atol=1.e-10)
        self.assertAlmostEqual(path_offsets(short,self.g).max(),3.)
        self.assertIsNone(displaced(self.g,short,7.)['aboveEars'])

    def test_followers_keep_identity_and_reveal_shortened_upper_curves(self):
        # All new samples are on the old path. The reverse query must
        # still notice that a bend above the ear has been cut away.
        x=self.g.copy()
        x[0,-1]=[3.,5.,0.]
        meta={'earTopMm':2.,'earMm':5.,'rootsMm':-1.}
        pins=np.array([[1,2,3,4]])
        obs=np.zeros(1,bool)
        pair=(pins,obs,x)
        y=x.copy()
        y[0,-1]=x[0,-2]
        result=compare_fibres(pair,(pins,obs,y),meta,2.)
        self.assertEqual(result['aboveEars']['overMm'],1)
        self.assertIsNone(result['measured'])
        with self.assertRaises(ValueError):compare_fibres(pair,(pins+1,obs,y),meta,2.)
        with self.assertRaises(ValueError):compare_fibres(pair,(pins,~obs,y),meta,2.)

    def test_group_reassignment_near_the_part_is_visible_even_with_untouched_roots(self):
        original=np.repeat(self.g,2,axis=0)
        original[1,:,0]=2.
        moved=original.copy()
        moved[0,1,0]=2.
        moved[1,-1,0]=-1.
        record=displaced(original,moved,0.)
        self.assertEqual(record['aboveEars']['guides'],2)
        self.assertEqual(record['aboveEars']['overMm'],1)
        self.assertEqual(record['aboveEars']['maxMm'],2.)
        self.assertEqual(record['all']['overMm'],2)
        self.assertEqual(record['all']['maxMm'],3.)
