"""One source of truth for the requested views. Never use targets as observations."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class View:
    name:str
    azimuth:int
    elevation:int
    cue:str

    @property
    def direction(self):
        # +X points to picture right in the front view, +Y up, +Z anterior.
        a,e=np.deg2rad([self.azimuth,self.elevation])
        return np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)])

    @property
    def basis(self):
        z=self.direction
        x=np.cross([0,1,0],z)
        x/=np.linalg.norm(x)
        return np.stack((x,np.cross(z,x),z))

    def record(self):
        return dict(view=self.name,azimuth=self.azimuth,elevation=self.elevation,roll=0,
                    centerDirection=self.direction.round(10).tolist(),
                    worldToCamera=self.basis.round(10).tolist())

    def instruction(self):
        return f'Azimuth {self.azimuth}°, elevation {self.elevation:+d}°, roll 0°. {self.cue}'.replace('+0°','0°')


VIEWS=(
    View('front',0,0,'Straight front. Lens level with the pupils. Equal visibility of both ears.'),
    View('left45',45,0,'Exactly halfway from front to profile. Nose points to picture LEFT. Far cheek narrow and far eye foreshortened.'),
    View('left',90,0,'True profile. Nose points to picture LEFT. Only the near eye and ear visible.'),
    View('left135',135,0,'Exactly halfway from profile to back. Near ear, back of cranium, trace of cheek on picture LEFT.'),
    View('rear',180,0,'Straight back. Nape centred. Both ears visible, no face.'),
    View('right135',225,0,'Exactly halfway from back to opposite profile. Near ear and trace of cheek on picture RIGHT.'),
    View('right',270,0,'True opposite profile. Nose points to picture RIGHT. Only the near eye and ear visible.'),
    View('right45',315,0,'Exactly halfway from opposite profile to front. Nose points to picture RIGHT. Far cheek narrow and far eye foreshortened.'),
    View('above',0,30,'Move the camera up half the orbit radius, aim down 30°. See the top plane of the skull, brows over eyes and bridge over tip.'),
    View('below',0,-30,'Move the camera down half the orbit radius, aim up 30°. Clearly expose the nostril floors, underside of the jaw and transition to the neck.'),
)
CARDINAL=VIEWS[::2][:4]


def prompt(views=VIEWS,*,guide=False):
    if views not in (VIEWS,CARDINAL):
        raise ValueError('Unknown layout')
    count,cols=(10,5) if views==VIEWS else (4,4)
    if guide and views!=VIEWS:
        raise ValueError('The two-plane diagram is for ten cameras')
    header=f"""Create one unlit diffuse base-colour sheet for 3D reconstruction of the same fictional adult in the supplied front scan. Exactly {count} simultaneous orthographic views in a {cols}-column by {count//cols}-row grid. One complete bare head and upper neck per cell.

Lock the subject in one neutral pose. Upright head, face forward, eyes open looking straight ahead relative to the skull, lips gently together. Only the cameras move. Keep all cameras aimed at one fixed point inside the skull halfway between the ears at pupil height. Parallel projection, identical magnification and framing throughout. Zero camera roll. No perspective distortion, lens changes, per-view zoom or recentering.

Azimuth 0° is directly in front. Increasing azimuth moves the CAMERA towards picture right from the front, so the nose points towards picture LEFT at 90°. Positive elevation means the camera is above the eyes looking down. All level cameras share a horizontal plane through the pupils. Use these exact camera positions in reading order."""
    if guide:
        header+="""

Image 1 is the only identity, anatomy, colour and skin reference. Image 2 describes only the camera positions. Both drawings show the same stationary head at the same scale. The red arrow is the forward direction of the face at eye level. Gold dots mark the pupils. Teal arrows point from the numbered cameras to the fixed white ring between the ears. Use cameras 1–8 on the top view and cameras 9–10 on the side view. Camera 1 is repeated for alignment. It appears only once in the output. Render only ten clean photographic views. Omit the diagram, guide colours, symbols, arrows, tick marks, text and numbers."""
    rows=[]
    for i,view in enumerate(views):
        if i%cols==0:
            rows.append(f'Row {i//cols+1}, left to right')
        rows.append(f'{i+1}. '+view.instruction())
    footer="""Centre the fixed target in each invisible cell. Size every view for the largest silhouette with clear white margins on every side. Keep the whole crown, chin, visible ears and neck through mid-neck. No shoulders, clipped heads, panels touching, borders, numbers, lines, text or diagrams.

Preserve identity, proportions, natural asymmetry, eye colour, age, pores, freckles and pigment. Keep the scalp bare, preserve eyebrows, lashes and any existing facial hair including its exact boundaries and bare areas. Pure white background. Output only intrinsic diffuse colour as a self-lit texture. Equal exposure everywhere, including temples, nose walls, ear folds, under the chin and around the scalp. Remove all directional shading, ambient occlusion, cast and contact shadows, highlights, rim light and lighting gradients. Preserve the real openings of nostrils and ear canals. No beautification, added marks or smoothing."""
    return header+'\n\n'+'\n'.join(rows)+'\n\n'+footer+'\n'
