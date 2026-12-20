"""A repeat is informative only for identical input evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_replay import comparison


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.a={'format':1,'subjects':{'actor':dict(subject='actor',inputs='evidence',
            models={'face.glb':'a','lod0.glb':'b'},viewer={'strain.png':'layer'},
            authoring={'preview.png':'p'},beard={'sha256':'hair'},hair={'levels':[0,1,2]})}}
        self.b=deepcopy(self.a)
        self.row=self.b['subjects']['actor']

    def test_compare_each_output_and_list_blender_separately(self):
        self.assertEqual(comparison(self.a,self.b)['actor'],dict(differences=[],authoring=[]))
        self.row['authoring']={}
        self.row['models']['face.glb']='different'
        self.row['viewer']['beard.bin']='buffer'
        self.row['hair']['levels'][2]=0
        self.row.pop('beard')
        self.assertEqual(comparison(self.a,self.b)['actor'],dict(
            differences=['beard','hair.levels','models.face.glb','viewer.beard.bin'],
            authoring=['authoring.preview.png']))

    def test_reject_replacement_source_or_incomplete_roster(self):
        self.row['inputs']='other'
        with self.assertRaisesRegex(ValueError,'inputs'):comparison(self.a,self.b)
        self.b['subjects'].clear()
        with self.assertRaisesRegex(ValueError,'roster'):comparison(self.a,self.b)
