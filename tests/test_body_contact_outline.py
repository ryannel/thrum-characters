"""No private input is needed for edge and proximity checks."""
import unittest
import numpy as np

from tests.body_imports import study_imports

with study_imports():
    import h3_sensor_margin as margin
    import h3_contact_checks as audit


class Contact(unittest.TestCase):
    def setUp(self):
        shape = (128,200)
        mask = np.zeros(shape,bool)
        mask[6:100,18:80] = True
        mask[6:100,120:182] = True
        mask[6:32,18:182] = True
        true = mask.copy()
        true[97:] = False
        colour = np.full((*shape,3),200,"u1")
        colour[true] = [159,105,90]
        normal = np.zeros((*shape,3),"f")
        normal[...,1] = 1.
        normal[true] = [0.,0.,1.]
        self.original,self.true,self.colour = mask,true,colour
        self.fields = {key:(normal[:,a:a+100],None,(a,0,a+100,128))
                       for key,a in (("foot0",0),("foot1",100))}

    def test_local_rejection_preserves_an_enclosed_spot(self):
        # Even both signals together cannot open a hole from inside the foot.
        n = self.fields["foot0"][0]
        n[93:95,28:35] = [0.,1.,0.]
        self.colour[93:95,28:35] = [200,200,200]
        mask,fields = margin.classify(self.original,self.true,self.colour,78,self.fields)
        self.assertEqual(len(fields),2)
        np.testing.assert_array_equal(mask,self.true)
        q = np.array([[[36.,96.],[36.,97.],[36.,98.]]])
        check = fields[0].signed(q)
        self.assertGreater(check[0,0],0.)
        self.assertLess(check[0,1],0.)
        self.assertLess(check[0,2],0.)
        self.assertEqual(fields[0].contains(np.array([[36,90],[36,78],[170,90]])).tolist(),
                         [True,False,False])
        self.assertTrue(self.original[99,30])

    def test_abstain_without_exterior_contrast(self):
        mask,fields = margin.classify(self.original,self.true,self.colour*0+100,78,self.fields)
        np.testing.assert_array_equal(mask,self.original)
        self.assertEqual(fields,[])
        with self.assertRaises(ValueError):
            margin.classify(self.true,self.original,self.colour,78,self.fields)
        with self.assertRaises(ValueError):
            margin.classify(self.original,self.true,self.colour,0,self.fields)

    def test_edge_length_does_not_change_distance(self):
        q = np.array([[8.,-3.],[17.,2.],[30.,0.]])
        s = np.array([[[1.,0.],[20.,0.]]])
        np.testing.assert_allclose(audit.distance(q,s),[3,2,10])
        split = np.array([[[12.,0.],[1.,0.]],[[12.,0.],[20.,0.]]])
        np.testing.assert_allclose(audit.distance(q,split),[3,2,10])
        with self.assertRaises(ValueError):
            audit.distance(q,s*0)
