# Orla • A1 fitting study

Open [U3](u3/u3.png) first. The [selected face](A1-portrait/selected.png) and the body are separate generations. Only the face direction has been chosen. Treat the full figures as alternatives for review. After extracting this folder, open [index.html](index.html) to compare the changes in a browser. It works offline.

## Natural stance

- U3 gives the clearest overall balance in a relaxed stance. Y3 is the baseline. U3 changes the wording over the bust and seat with two soft masks. I1 and I2 tighten the masks. U8 is a fuller alternative.
- U0 and U5 use exactly the same setup apart from five extra words for the seat. The changes reached the upper body too. The sheets use a single sampler each. Their four figures can differ in anatomy, expression and stance.
- A45 is a separately prompted full-length photo using the selected facial cues. Compare the scale, eyes and mouth with A1 before inferring likeness.

## One change at a time

Open the folders starting with `dt` for separate 768 × 1152 photos. Compare the same ending in each row. The middle option is the same original in every comparison.

| Change to the 3D guide | First | Middle | Last | Camera endings |
| --- | --- | --- | --- | --- |
| Seat projection | dttrim | dta0 | dtround | rightquarter, right |
| Chest projection | dtless | dta0 | dtmore | rightquarter, right |
| Waist taper | dtrelax | dta0 | dtdraw | rightquarter, front |

Rightquarter is the 45° view. Right is a profile. Front is straight on. For difficult angles open dta0lowright, dta0topright and dta0rear. The dtword alternatives each add one sentence to the middle prompt and reuse the middle guide. A depth guide holds the pose. Krea draws the clothing and skin anew, so fingers, garment edges, gaze and facial detail can shift. A projection change in a fitted garment cannot give a physical volume, weight or compression force.

At the same camera and seed, the isolated words moved the measured edges by 0 to 1 pixel. The three guide settings moved the rear edge through 281, 273 and 265 px, and the chest through 468, 476 and 483 px in profile. The front waist width went from 157 to 144 to 135 px. The strongest seat setting adds a second line in the shorts. The strongest waist setting lifts the hem. Start with the middle controls.

## Generation and limits

Each sample has its original PNG, human-readable prompt and ComfyUI API graph. The inputs under `inputs` correspond to the graph filenames. Model records and request receipts are at the root. All new trials use vanilla Krea 2 Turbo scaled FP8, seed 707, 8 Euler steps and the simple schedule. No character LoRA or reference portrait enters these graphs. The sheets and A45 start from text and noise. The independent camera tests add Patil's public Krea 2 depth adapter and a rendered mannequin depth map. DTK1 is a separate close-up lighting test that also uses an analytic colour guide.

The two Media Lab text files preserve the original Ciara C11 and C16 wording and seeds for comparison. The archived recipes selected a different checkpoint. All images in this pack came from stock Turbo.

Keep these design tests out of texture, normal and displacement baking. The guided close-up still has eyelash detail, chin shade and a different mouth from A1. The ten-camera and lighting archives record the wider tests separately. The signed character and sculpt have not changed.
