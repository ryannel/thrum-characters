# Orla studio

**[Open Orla Studio](http://127.0.0.1:8894/lab/tree/Orla%20Studio.ipynb)** in
the browser Jupyter opened. If another browser asks for a password or token,
use that original window and double-click **Orla Studio.ipynb** in its file list.

On a Mac, double-click **Open Orla Studio.command** in this folder in Finder.
The terminal equivalent is `./notebook orla` from the project root. Both start
a private JupyterLab or reopen the running one without moving your active
notebook. Opening Studio is free. If you already have controls open, return
to that tab to keep unsaved prompt changes.

On a new machine create the project `.venv` and run `./notebook orla --install`
once. For a separate copy use `./notebook orla --preview-copy`. When the
main file already exists the new name includes a timestamp. Offline mode
and custom ports take effect when the server starts.

## Get one photograph

The underlined word below the pod status shows your current step. The large
button advances it. The status shows Thrum’s own receipts, including other
Thrum jobs using a pod. A price check is free. The first paid step is
**Rent A40** or **Rent A100**.

1. Choose **Run → Run All Cells**. Wait for the first front preview and the
   pod summary. This step reads local receipts and pictures. It cannot rent a
   GPU, send a picture, or start a render. On a narrow window, click the folder
   icon on the far left to collapse the file browser.
2. Try **Edit prompt** or **Change pictures**. Choose **Preview changes** above
   the camera to check the exact prompt and numbered inputs. Click a picture
   to see the original. The default order is the signed, clothed Orla sheet,
   the camera's joint drawing, and the face crop from the sheet.
3. Choose **Get live quote**. It checks which supported Montréal GPU costs
   least, an A40 or an A100 80 GB PCIe. Check the site, hourly price including
   disk, estimated cost and stop time. The budget at the top belongs to this
   Orla experiment. Find your account credit separately in RunPod.
4. To start billing, type the exact phrase shown, **Rent A40** or **Rent A100**,
   then click the matching button. A quote expires after five minutes. Use
   **Dismiss quote** to get a new price without starting a rental. Editing
   the shot clears the quote and any transfer approval.
5. Use **Check startup**, then **Install H3**. The first download is about
   49 GB. **Check setup** shows the stage and elapsed time. Setup and idle
   time are billable. If installation fails, choose **End rental**.
6. Review the pictures and prompt. Tick the transfer confirmation and choose
   **Render one**. Use **Check render** and **Collect photo**, then **Open
   photo** for the [shared viewer](http://127.0.0.1:5204/references/). A
   submitted take cannot be submitted twice. Change a setting for a new one.
7. **End rental** when finished. Collect results first. Type the exact pod
   name and choose **Delete pod**. Wait for deletion verification. Closing
   the browser or stopping Jupyter leaves the rental in place. The scheduled
   stop is a backup and does not verify deletion.

| Resolution | Dimensions | When to use it |
| --- | --- | --- |
| Fast draft · 4.15 MP | 1,664 × 2,496 | First pass for wording and pose. Runtime still unmeasured. |
| Reference · 16.61 MP | 3,328 × 4,992 | Check likeness and framing. Prior A40 renders took 88–108 s. |
| Detail · 47.58 MP | 5,632 × 8,448 | Inspect small features. Prior A40 renders took 250–330 s. |

These observations exclude setup and transfer. Changing resolution preserves
the prompt, references and seed. The seed menu offers a paired run and a
control. **Restore a prepared take** recovers a previous preview.

## Pictures, measurements and the turn

Use only approved Orla assets or an explicitly chosen, covered adult Orla
reference or pose drawing. In **Change pictures**, choose a face or pose,
choose a PNG or JPEG up to 24 MiB, confirm its contents and use **Add locally**.
The clean copy stays local until a confirmed render. A face supplements the
sheet as picture 3. A custom pose replaces picture 2 for the current angle.
The prompt keeps a hairless adult in a fully opaque fitted blue swim top
and briefs. The signed design stays unchanged.

**Saved takes** opens local photos, the submitted prompt, measurements and
comparison links. Archive examples are read-only. For a new covered photo,
use **Measure photo** separately while the pod is ready. The default checks
pose, depth and normals on the full frame and torso. Choose the options
before submitting. There is only one measurement job per take.

If **Photo rim** appears, click it to inspect a dark band beside the blue
before spending time on maps. With maps it opens the same spot next to the
torso normal. A real fold can also look dark. Check the edges manually
even when this shortcut is absent.

- A **Detail** capture can also measure the head, hands and feet from that
  same photo. This adds ten predictions.
- For a **Detail front**, tick **Include head, hands and feet** and then
  **Check four depth offsets on this front** for the most useful comparison.
  The second choice includes those five regions and adds up to 21 predictions
  in total beyond the standard maps. It returns about 193 MiB of extra data.
  Leave at least eight minutes on the pod clock. Changing either option
  clears the measurement confirmation.
- Confirm the covered photo, then choose **Measure photo → Check maps →
  Collect maps → Open photo**. End the rental once you have the files.
  You can return to them through **Saved takes**.

Complete the five review checks and enter a reason to **Keep this view**.
Keep a covered front before rendering the other angles. Each camera uses
that front for likeness and lighting. You can preview any pose before
choosing a front. **Save set → Export set** saves a private manifest, missing
views and a viewer link. Export before choosing a different front, which
starts a new selection. **Verify offline** rebuilds the saved comparison.

## Inspect a first hollow

To try this without a pod, open **Saved takes → Revised** and choose
[One vs four offsets](http://127.0.0.1:5204/references/?person=orla&geometry=4205f20f75b859fe85d8dfa4b9888040063cb49b10dd3c212b016f4b8ce254f4&a=2aed81a3f0329f21027316df5191024d212d3ad5bee877b3978d264b35d8fe6e&b=010d9944ebe086615cf8c6343a0364c02a2bc472bcc2ccd130f982c4ca1c59dc&region=Face&l=slope&r=slope)
or **Compare hollows**. The first link compares the surface directions implied
by depth. Use **Four offsets vs normal** to see how closely they agree with
the normal prediction. Both come from one photo. They can share errors.

**Depth difference** shows where a single depth cannot match both readings
within 1 mm. Gold and red flag gaps over 2 mm. Choose **Matched grid**
to use the original sampling, **Direct fit** for the current sculpt input
or **Resize effect** to isolate what the conversion itself changed.

**Cover edges** jumps to the strongest local change in direction on the
exported clay. In **Quality → Cover edges**, choose an edge to inspect.
The two numbers give the angle across it and nearby. Compare the original
photo and the predicted surface direction. [See the measured examples](../proof/83-body/REVISED-FRONT.md#does-the-cover-reach-the-exported-surface).

For your own kept **Detail front**, choose **Save set → Build first hollow**.
The notebook reloads the photograph and fields on this computer and checks
each exported surface in the original camera. Allow a few minutes. Open
**Front and clay**, **Compare face** or **Quality**. Without four offsets
you get two whole-frame fits. With them you also get a fit to the combined
depth and a fine-detail pass checked against wider crops. A comparison never
locks the camera or changes your signed design.

## Reconnect and verify

- Rerun **Run All Cells** to reload local receipts and the studio code.
  **Refresh status** checks known rentals. A pod marked **Busy elsewhere**
  is read-only. A pending render or measurement remains accessible above
  older photos. Use **Recover request** after a lost rental response.
- RunPod actions read `RUNPOD_API_KEY` from the local project `.env`.
  Keep the private notebook and all of `.cache/body83/` out of source control.
  The clean template has no outputs. On a template update the launcher preserves
  the old working copy beside the new one in `.cache/body83/jupyter/work/`.
- The local controller stores inputs and receipts in `.cache/body83/drive/`.
  Each collected take has separate timing files for rendering and measurement.
  They contain seconds for setup, transfer, processing and validation. Setup
  is shared by the rental. No prompts or credentials are recorded in timings.
- To work disconnected, use `THRUM_OFFLINE=1 ./notebook orla`. The checks below
  run in disposable local workspaces with a simulated worker. Chrome proof
  stays under `.cache/body83/jupyter/proof/`.

```sh
./notebook orla --check
./notebook orla --browser-check --port 8893
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_h3_drive.py tests/test_h3_active.py
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_drive.py --replay HASH
```

Replace `HASH` with the saved manifest filename without `.json`. Set
`THRUM_DRIVE_ARCHIVE=1` for the additional private archive integration test
when the historical captures are available. Also set `THRUM_DRIVE_SCULPT=1`
to verify the exported surfaces in a temporary bank. The optional example
links appear after [rebuilding the private control](../proof/83-body/REVISED-FRONT.md#studio-replay).
