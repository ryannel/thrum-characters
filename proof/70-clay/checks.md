# Checks on the clay and camera studies

[Clay fit](README.md) · [Camera experiment](../71-cameras/README.md)

These are output excerpts from the local runs. The unit test times exclude interpreter startup. The transport test mocks the provider and uses temporary 16 × 16 fixtures.

## Fastest relevant tests

~~~sh
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_turnaround_camera.py tests/test_clay_fit.py
~~~

~~~text
Ran 28 tests in 0.887s
OK
~~~

## Unit suites

~~~sh
THRUM_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p 'test_*.py'
npm test
~~~

~~~text
Ran 555 tests in 30.030s
OK
ℹ tests 57
ℹ suites 0
ℹ pass 57
ℹ fail 0
ℹ cancelled 0
ℹ skipped 0
ℹ todo 0
ℹ duration_ms 832.458917
~~~

## Browser

Run against the loopback server and the locally generated files as described in the [replay](README.md#replay). This exercises the two study builds, camera diagram and readouts, matched captures, poses, changing motion frames, download URL and debug materials.

~~~sh
THRUM_OFFLINE=1 .venv/bin/python proof/70-clay/review.py orla arun
~~~

~~~text
orla 0b7d437c1dbab99c7391489babab9eef5ee238c36332d60c294c8afccb56afea matched builds, rig, cameras and materials OK
arun d0c8e793f3ac9157457ced92ce86744d49b69f6e9bcc3fd29ecb8a9146117314 matched builds, rig, cameras and materials OK
~~~

The two build digests match the repeat hashes and motion audit inputs. Each exported GLB returned `{"numErrors": 0, "numWarnings": 0, "numInfos": 0, "codes": {}}`. Full data is in the reports for [Orla](orla/report.json), [Arun](arun/report.json) and the [sparse control](orla-sparse/report.json). The sparse control was built once.

After the [camera map correction](../71-cameras/README.md#what-changed-after-checking-the-drawing), the live in-app browser check started each rig in Tilt and clicked all 11 markers. Each selected Rest and its matching camera. Both rigs reported the same ordered (azimuth, elevation) pairs in degrees.

~~~text
Top     (0,0) (45,0) (90,0) (135,0) (180,0) (225,0) (270,0) (315,0)
Side    (0,0) (0,+30) (0,-30)
~~~

## Retrospective camera review

~~~sh
THRUM_OFFLINE=1 .venv/bin/python proof/71-cameras/trial.py orla --check-saved
~~~

~~~text
proof/71-cameras/orla/original.json blocked flagged panels [1, 2, 4, 5, 6, 7, 8, 9, 10] inspect [3, 4, 5, 6, 7, 8, 9, 10]
proof/71-cameras/orla/flat.json blocked flagged panels [8, 9] inspect [2, 3, 4, 5, 6, 7, 8, 9, 10]
~~~

An individual panel may have a hard flag on one check and need inspection on another. The first sheet also fails lighting. These are historical diagnostics. They did not invalidate a cached file, submit a request or change the published cast.
