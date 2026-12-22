"""A worldwide capacity check must remain distinct from a decision to rent."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests.body_imports import study_imports

with study_imports():
    import h3_locations as survey


def device(name=survey.GPU, memory=48, secure=True, price=.59):
    return dict(manufacturer="NVIDIA", id=name, memory=memory, secure=secure, price=dict(secure=price))


def site(code, kind=survey.GPU, disk=.1, stock="LOW"):
    return dict(id=code, region="TEST", podDiskPrice=dict(containerDiskPerGbMonth=disk),
                gpuAvailability=[dict(id=kind, availability=stock)])


class Locations(unittest.TestCase):
    def test_compare_regions_with_no_automatic_substitution(self):
        rows=survey.offers([device(), device("other", 80, price=2.19)],
                           [site(survey.DC),site("abroad",stock="HIGH"),site(survey.DC,"other")])
        self.assertEqual([r["site"] for r in rows], ["abroad",survey.DC,survey.DC])
        self.assertEqual([r["currentPlan"] for r in rows], [False, True, False])
        self.assertEqual([r["stopUSD"] for r in rows], [1.23,1.23,4.43])
        self.assertEqual(rows[1]["hourlyUSD"], .615)
        for rate in (.6,2):
            self.assertFalse(survey.offers([device(price=rate)], [site(survey.DC)])[0]["currentPlan"])

    def test_unknown_or_impossible_rates_are_not_bargains(self):
        self.assertEqual([], survey.offers([device()], [site("A", disk=None),
            site("B", disk=-.12), site("C",stock="NONE"), site("D",disk=float("nan")), {"id":"E"}]))
        for candidate in (device(memory=32),device(secure=False),device(price=True),
                          device(price=float("inf")),device(price=0),device(price=None)):
            self.assertEqual([], survey.offers([candidate], [site(survey.DC)]))

    def test_offline_never_calls_provider(self):
        with patch.dict(os.environ,THRUM_OFFLINE="1"),patch.object(survey,"api") as api:
            with self.assertRaises(RuntimeError):
                survey.quote()
            api.assert_not_called()
        self.assertEqual(survey.storage()["modelBytes"], 49289162266)

    def test_get_only_redacted_offline_replay(self):
        samples={"catalog/gpus":dict(gpus=[device()]),
                 survey.CATALOG:dict(dataCenters=[site("distant")]),
                 "global-volumes":dict(globalVolumes=[dict(id="secret-id", name="private-name")])}
        def fetch(method, path):
            self.assertEqual(method,"GET")
            return samples[path]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as output:
            path=Path(tmp)/"rates.json"
            with patch.dict(os.environ,THRUM_OFFLINE=""),patch.object(survey,"api",fetch),\
                    patch.object(sys,"argv",["survey","--live","--save",str(path)]):
                survey.main()
                with self.assertRaises(FileExistsError):
                    survey.main()
            raw=path.read_text()
            self.assertNotIn("secret-id",raw)
            self.assertNotIn("private-name",raw)
            self.assertEqual(json.loads(raw)["globalVolumesSeen"],1)
            with patch.dict(os.environ,THRUM_OFFLINE="1"),patch.object(survey,"api") as api,\
                    patch.object(sys,"argv",["survey","--replay",str(path)]):
                survey.main()
                api.assert_not_called()
            self.assertEqual(output.getvalue().count("distant"),2)
