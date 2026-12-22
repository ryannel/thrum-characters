---
name: thrum-runpod
description: Operate a bounded RunPod session for Thrum captures and surface checks. Use for planning GPU time, finding a prior submission, checking remaining spend, renewing a server stop or retrieving evidence and closing the rental.
---

# RunPod in Thrum

Start with the elapsed cost of the whole job. A successful image can be cheap while preparation, waiting and downloads are expensive. Read the [rental evidence](../../../proof/83-body/H3-TURN.md#rental-and-provenance) and the user's current limits on location, spend and transfers. Record the estimate, number of planned attempts and retry limit before a batch. For stills use [H3 Image](../minimax-h3-image/SKILL.md).

## Find the session

The facial emphasis study uses `--take focus` on both controllers. Start with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_source_lease.py plan --take focus`. Check the signed sheet, pose and native 256 px square of the same sheet in that order. The extra slot has its own file digest and decoded pixel digest. No previous generation or unrelated portrait goes to this worker. Verify the return with `h3_focus.py focus --check`. The placement, timer and spend rules below still apply.

The [one-photo studies](../../../proof/83-body/FRONT.md) use separate receipts. `--front` selects the original resolution experiment. `--native` selects the implementation and workflow checks. `--response` selects the 80 sampling and colour controls. All are sublimits inside the Orla budget. They never increase it.

The [source controls](../../../proof/83-body/REALISM.md) bind each job to its own directory. `h3_source_lease.py plan` reviews the single retake staged from the original already on the response worker. Its `--subtle` and `--plain` plans select the two subsequent leases. For billing and termination with `h3_session.py`, use `--response`, `--source` and `--plain` respectively. Check the directory, price, remaining time and original digest before any transfer. The face condition is a crop made on the worker from the same covered photograph. Never recycle a closed receipt.

The [shaded pose](../../../proof/83-body/POSE.md) has a separate one-shot plan. Use `h3_source_lease.py plan --rig` to validate the signed sheet, monochrome guide and worker hashes offline. Use `h3_session.py --rig` for quote, placement, status, renewal and termination, and `h3_source_lease.py ACTION --rig` for setup, logs, submit and fetch. Keep all other guides and the diagnostic overlays local. Recheck active spend before any placement and verify the receipt with `h3_rig_front.py --check` after retrieval.

For the [joint drawing](../../../proof/83-body/POSE.md#separating-pose-from-appearance) use `h3_source_lease.py plan --take bones`, `h3_session.py --take bones ACTION` and `h3_source_lease.py ACTION --take bones`. This study sends the signed four-view sheet first and the joint drawing second. Verify the return with `h3_framed.py bones --check`. Check for a direct endpoint and the setup log even when the provider already says RUNNING. Do not start a second lease while the first is provisioning. For a matched lighting test use `--take axis` on both controllers and `h3_exposure.py axis --check` after retrieval. The previous graph is read locally to verify a prompt-only change. No previous generated pixels go to the worker.

When a rear image survived a stop but its predictions are missing, [prepare the verified PNG alone](../../../proof/83-body/DIRECT.md#resume-the-missing-rear-measurements). Start with `h3_map_job.py JOB --plan` in the project environment. Staging is offline. Budget for setup and transfer on a new authorised worker. Keep the recovered files separate until the image, arrays and model versions pass `--check-return` and the result has been inspected.

From the repository root, `.venv/bin/python proof/83-body/pod_spend.py` reads local receipts without contacting the provider. Use `--json` for arithmetic and `--closed` to require verified deletion. The figures include each study rental plus disk through the last provider check. Confirm actual charges in [RunPod billing](https://console.runpod.io/billing). Other projects are outside these totals.

The [Orla turn](../../../proof/83-body/ORBIT.md) uses `.venv/bin/python proof/83-body/h3_session.py --orbit status` for a fresh read on its dedicated Canadian A40. Keep `--orbit` for every action on this session, including termination. Omitting it selects an earlier rental. The orbit has its own receipts under `.cache/body83/orbit` and stores new photographs with the earlier originals under `.cache/body83/turn`. Check the current agreement before transferring anything. The orbit controller accepts the selected covered front, profile and rear, with camera cues derived from these.

Use the following actions for an active session. Its [controller](../../../proof/83-body/h3_session.py) binds one placement and an absolute time ceiling to one request. A deleted session is final. Retain the receipts. A future study needs its own directory, current quote and authority.

- Use `status` for fresh timing and placement. If a submission response was lost, use `recover` to look up that exact name before any other placement. Treat a missing receipt or ambiguous match as unresolved. Only a confirmed out-of-stock response with HTTP 400 and no matching pod may free a request slot. Review the archived refusal, then quote again before placing another request.
- Check the GPU, region, combined hourly cost and returned UTC stop before sending any assets. The two-hour stop is enforced by RunPod and survives a lost connection. Keep the token and SSH private key on the controller. Transfer only the required approved inputs, using the verified host.
- Use `logs submit_JOB comfy` to follow an existing job. Reads never extend the lease. `renew` refreshes the stop during active work, with a readback and a fixed maximum. Reserve time for transfer, validation and shutdown. An expired timer can leave billable storage.
- Queue a named `submit JOB` or `geometry JOB` once. `--after submit_JOB` waits for success. Check logs before assuming failure. A wait timeout leaves remote work running. Check the named log and the receipt before submitting anything else. A disconnected transfer can be repeated independently with `collect JOB` or `maps JOB`. Verify hashes, cache every guide and inspect the results before continuing.
- After retrieval use `terminate` and check `pod_spend.py --closed`. A successful deletion requires a provider readback. Report the last verified state, duration, cost estimate, failures and remaining gaps. Never extend a rental to keep it available for a future request.

For new integrations compare the [current pod lifecycle](https://docs.runpod.io/pods/pod-lifecycle) to the [media-lab session accounting](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/scripts/lab.py#L738-L795) and [runtime checks](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/scripts/runpod_runtime.py#L141-L225). Recheck rate units, stop semantics and API availability before reusing a controller.
