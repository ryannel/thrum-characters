"""An extra matched review must preserve the evidence used at publication."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from review import review


class IndependentReview(unittest.TestCase):
    def test_batch_isolation_and_missing_capture_still_blocks(self):
        with tempfile.TemporaryDirectory() as work,redirect_stdout(io.StringIO()):
            root=Path(work)
            extra=root/'comparison'
            for name in ('sample','another'):
                source=root/'sources'/name
                source.mkdir(parents=True)
                (source/'recipe.json').write_text('{}')
                publication=root/'exports'/name/'review'
                publication.mkdir(parents=True)
                (publication/'review.json').write_text('saved')
                result=review(source,output_root=extra)
                self.assertEqual((publication/'review.json').read_text(),'saved')
                self.assertEqual(result['state'],'blocked')
                self.assertEqual(json.loads((extra/name/'review.json').read_text())['subject'],name)
                self.assertTrue((extra/name/'fields.jpg').is_file())
            self.assertEqual({p.name for p in extra.iterdir()},{'sample','another'})

    def test_default_location_and_evidence_key_are_preserved(self):
        with tempfile.TemporaryDirectory() as work,redirect_stdout(io.StringIO()):
            root=Path(work)
            source=root/'sources'/'sample'
            source.mkdir(parents=True)
            (source/'recipe.json').write_text('{}')
            baseline=review(source)
            other=review(source,output_root=root/'comparison')
            self.assertEqual(baseline['evidence'],other['evidence'])
            saved=root/'exports'/'sample'/'review'/'review.json'
            self.assertEqual(json.loads(saved.read_text()),baseline)
