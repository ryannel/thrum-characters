"""Core data models and canonical 10-point turntable definitions for Character Playground."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class TurnaroundViewSpec:
    id: str
    label: str
    short_label: str
    azimuth_deg: float
    elevation_deg: float
    wave: int  # 1 = cardinal anchor, 2 = bracketed oblique/pitch
    brackets: tuple[str, ...]
    needs_face_ref: bool
    nano_angle_brief: str
    h3_angle_brief: str


VIEWS_10: tuple[TurnaroundViewSpec, ...] = (
    TurnaroundViewSpec(
        id="front",
        label="Direct Front (0°)",
        short_label="Front 0°",
        azimuth_deg=0.0,
        elevation_deg=0.0,
        wave=1,
        brackets=(),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 0-DEGREE DIRECT FRONT VIEW facing straight toward the camera; symmetrical eye-level "
            "orthographic elevation with level head, open relaxed palms, and parallel hip-width feet."
        ),
        h3_angle_brief=(
            "exact orthographic direct FRONT camera angle facing straight toward the lens, body height, "
            "pose, raised bent-elbow arms, open palms with separated straight fingers, parallel hip-width feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="front_west",
        label="Front-Left ¾ (+45°)",
        short_label="Front-L +45°",
        azimuth_deg=45.0,
        elevation_deg=0.0,
        wave=2,
        brackets=("front", "west"),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 45-DEGREE FRONT-LEFT THREE-QUARTER VIEW (+45°, character rotated 45° toward IMAGE LEFT "
            "as one rigid statue so BOTH head AND torso face the exact same +45° diagonal direction; front and left side equally clear)."
        ),
        h3_angle_brief=(
            "exact orthographic front three-quarter (+45 degree) camera angle facing diagonally toward image left, "
            "exact body height, pose, raised bent-elbow arms, clearly separated five-finger hands, standing feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="front_east",
        label="Front-Right ¾ (−45°)",
        short_label="Front-R −45°",
        azimuth_deg=-45.0,
        elevation_deg=0.0,
        wave=2,
        brackets=("front", "east"),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 45-DEGREE FRONT-RIGHT THREE-QUARTER VIEW (−45°, character rotated 45° toward IMAGE RIGHT "
            "as one rigid statue so BOTH head AND torso face the exact same −45° diagonal direction; front and right side equally clear)."
        ),
        h3_angle_brief=(
            "exact orthographic front three-quarter (-45 degree) camera angle facing diagonally toward image right, "
            "exact body height, pose, raised bent-elbow arms, clearly separated five-finger hands, standing feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="west",
        label="Left Profile (+90°)",
        short_label="Left +90°",
        azimuth_deg=90.0,
        elevation_deg=0.0,
        wave=1,
        brackets=("front",),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 90-DEGREE LEFT SIDE PROFILE VIEW (+90°, pure side profile facing straight toward IMAGE LEFT; "
            "arms angled forward ahead of the upper torso so the entire lateral waist, lower ribcage, and back stay completely unobstructed)."
        ),
        h3_angle_brief=(
            "exact orthographic direct LEFT-SIDE profile camera angle (facing image left), body height, "
            "forward-raised bent-elbow arms clearing the ribcage, open fingers, standing feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="east",
        label="Right Profile (−90°)",
        short_label="Right −90°",
        azimuth_deg=-90.0,
        elevation_deg=0.0,
        wave=1,
        brackets=("front",),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 90-DEGREE RIGHT SIDE PROFILE VIEW (−90°, pure side profile facing straight toward IMAGE RIGHT; "
            "arms angled forward ahead of the upper torso so the entire lateral waist, lower ribcage, and back stay completely unobstructed)."
        ),
        h3_angle_brief=(
            "exact orthographic direct RIGHT-SIDE profile camera angle (facing image right), body height, "
            "forward-raised bent-elbow arms clearing the ribcage, open fingers, standing feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="back_west",
        label="Back-Left ¾ (+135°)",
        short_label="Back-L +135°",
        azimuth_deg=135.0,
        elevation_deg=0.0,
        wave=2,
        brackets=("back", "west"),
        needs_face_ref=False,
        nano_angle_brief=(
            "EXACT 135-DEGREE BACK-LEFT THREE-QUARTER VIEW (+135°, rotated 135° toward IMAGE LEFT showing back, "
            "left ear, left flank, and both heels as one rigid statue)."
        ),
        h3_angle_brief=(
            "exact orthographic rear three-quarter (+135 degree) camera angle facing diagonally away toward image left, "
            "showing back, left ear, left flank, and both heels, exact body height, pose, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="back_east",
        label="Back-Right ¾ (−135°)",
        short_label="Back-R −135°",
        azimuth_deg=-135.0,
        elevation_deg=0.0,
        wave=2,
        brackets=("back", "east"),
        needs_face_ref=False,
        nano_angle_brief=(
            "EXACT 135-DEGREE BACK-RIGHT THREE-QUARTER VIEW (−135°, rotated 135° toward IMAGE RIGHT showing back, "
            "right ear, right flank, and both heels as one rigid statue)."
        ),
        h3_angle_brief=(
            "exact orthographic rear three-quarter (-135 degree) camera angle facing diagonally away toward image right, "
            "showing back, right ear, right flank, and both heels, exact body height, pose, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="back",
        label="Direct Back (180°)",
        short_label="Back 180°",
        azimuth_deg=180.0,
        elevation_deg=0.0,
        wave=1,
        brackets=("front",),
        needs_face_ref=False,
        nano_angle_brief=(
            "EXACT 180-DEGREE DIRECT BACK VIEW facing directly away from the camera; symmetrical rear elevation "
            "showing back of head, both ears, shoulder blades, elbows, and both heels."
        ),
        h3_angle_brief=(
            "exact orthographic direct-BACK camera angle facing 180 degrees away from the camera, exact body height, "
            "pose, raised bent-elbow arms, open palms, parallel hip-width feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="above",
        label="High-Angle Front (+28°)",
        short_label="Above +28°",
        azimuth_deg=0.0,
        elevation_deg=28.0,
        wave=2,
        brackets=("front",),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT HIGH-ANGLE FRONT-ABOVE VIEW (0° azimuth, camera pitched +28° downward from above looking down at "
            "crown of head, tops of shoulders, arms, and tops of feet; keep head level looking straight ahead)."
        ),
        h3_angle_brief=(
            "exact orthographic high-angle front camera pitched 28 degrees ABOVE horizontal looking downward at the figure, "
            "showing crown of head, tops of shoulders, raised bent-elbow arms, open five-finger hands, and tops of feet"
        ),
    ),
    TurnaroundViewSpec(
        id="below",
        label="Low-Angle Front (−22°)",
        short_label="Below −22°",
        azimuth_deg=0.0,
        elevation_deg=-22.0,
        wave=2,
        brackets=("front",),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT LOW-ANGLE FRONT-BELOW VIEW (0° azimuth, camera pitched −22° upward from below showing cleanly "
            "under the chin/jawline, neck, raised arms, and open palms; keep head level looking straight ahead)."
        ),
        h3_angle_brief=(
            "exact orthographic low-angle front camera pitched 22 degrees BELOW horizontal looking upward at the figure, "
            "showing underside of chin and jaw, raised bent-elbow arms, open five-finger palms, and undersides of soles"
        ),
    ),
)

VIEW_BY_ID: dict[str, TurnaroundViewSpec] = {v.id: v for v in VIEWS_10}

# Ordered rotation ring for the interactive turntable scrubber (counter-clockwise around subject)
ORBIT_RING_ORDER: tuple[str, ...] = (
    "front",
    "front_west",
    "west",
    "back_west",
    "back",
    "back_east",
    "east",
    "front_east",
)

POSE_PRESETS: dict[str, dict[str, Any]] = {
    "makehuman_forward_w": {
        "id": "makehuman_forward_w",
        "label": "MakeHuman Forward-W Scan Pose (Recommended)",
        "short_label": "Forward-W Scan",
        "description": (
            "Thrum's validated 10-view sculpting pose: elbows bent gently forward so side profiles keep the "
            "entire ribcage, waist, and back unobstructed, with open splayed five-finger palms."
        ),
        "has_10view_guides": True,
        "prompt_phrase": (
            "standing straight in a symmetric neutral scanning pose with upper arms angled slightly outward and forward, "
            "elbows gently bent forward clearing the ribcage, open palms facing forward with all five fingers clearly separated, "
            "and parallel hip-width bare feet"
        ),
    },
    "relaxed_a_pose": {
        "id": "relaxed_a_pose",
        "label": "Relaxed Neutral A-Pose",
        "short_label": "Relaxed A-Pose",
        "description": "Classic 3D character A-pose with arms resting ~30° away from torso and palms facing inward/forward.",
        "has_10view_guides": False,
        "prompt_phrase": (
            "standing straight in a symmetrical relaxed neutral A-pose, arms extended downward at a 30-degree angle clear of the hips, "
            "open hands with naturally separated fingers, straight legs hip-width apart"
        ),
    },
    "neutral_t_pose": {
        "id": "neutral_t_pose",
        "label": "Neutral T-Pose",
        "short_label": "T-Pose",
        "description": "Horizontal extended arms for clean underarm rigging clearance.",
        "has_10view_guides": False,
        "prompt_phrase": (
            "standing straight in a symmetrical neutral T-pose with arms extended horizontally out to the sides, "
            "palms facing forward with straight separated fingers, feet parallel hip-width apart"
        ),
    },
    "portrait_bust": {
        "id": "portrait_bust",
        "label": "Casting Portrait (Head & Shoulders)",
        "short_label": "Casting Portrait",
        "description": "105mm nearly orthographic head-and-shoulders casting still for fast likeness exploration.",
        "has_10view_guides": False,
        "prompt_phrase": (
            "front-facing head and tops of shoulders casting photograph, looking directly at camera, "
            "head level and centered, neutral mouth gently closed, relaxed natural posture"
        ),
    },
}

COVERAGE_MODES: dict[str, dict[str, Any]] = {
    "feathered_blue_pigment": {
        "id": "feathered_blue_pigment",
        "label": "Feathered Cobalt-Blue Privacy Pigment (Production Safe)",
        "short_label": "Cobalt Pigment",
        "production_safe": True,
        "prompt_phrase": (
            "completely smooth bald hairless scalp with both ears fully visible, natural bare skin across the body "
            "with a zero-thickness opaque matte cobalt-blue feathered body-pigment privacy mask over intimate zones "
            "(soft airbrushed feathered edges, zero straps, zero fabric thickness, zero waistband, bare feet)"
        ),
    },
    "minimal_neutral_cover": {
        "id": "minimal_neutral_cover",
        "label": "Minimal Fitted Studio Underwear (Neutral Grey)",
        "short_label": "Minimal Cover",
        "production_safe": True,
        "prompt_phrase": (
            "completely smooth bald hairless scalp with both ears fully visible, wearing ultra-thin matte neutral-grey "
            "seamless skin-tight studio compression briefs and matching minimal top with zero loose folds, bare feet"
        ),
    },
    "unobstructed_anatomy": {
        "id": "unobstructed_anatomy",
        "label": "Unobstructed Anatomical Reference (Private R&D / H3)",
        "short_label": "Unobstructed R&D",
        "production_safe": False,
        "prompt_phrase": (
            "completely smooth bald hairless scalp with both ears visible, and natural unobstructed anatomical skin "
            "across the entire body for 3D sculpting reference (no clothing, no underwear, no privacy patches, no blue paint, no jewelry, bare feet)"
        ),
    },
    "clothed_turnaround": {
        "id": "clothed_turnaround",
        "label": "Full Wardrobe & Hair Turnaround (Lookbook)",
        "short_label": "Clothed + Hair",
        "production_safe": True,
        "prompt_phrase": "",  # Uses active hair + outfit from CharacterDNA / LookPreset
    },
}

REFERENCE_ROLES: tuple[str, ...] = (
    "face",
    "body",
    "pose",
    "outfit",
    "hair",
    "style",
)


@dataclass
class CharacterDNA:
    name: str = "New Character"
    age: str = "29"
    gender_presentation: str = "adult woman"
    frame: str = "female"  # female | male (for Thrum recipe.json)
    height_cm: int = 171
    ancestry_complexion: str = "warm rich brown skin with subtle natural tonal variation"
    build: str = "athletic, sturdy natural proportions with defined shoulders and realistic soft tissue"
    face_structure: str = "heart-shaped face, wide defined cheekbones, subtle natural left-right asymmetry"
    eyes: str = "intense amber-brown eyes, strong natural arched dark brows, lifelike wet corneas"
    nose_lips: str = "broad rounded nose with slight upturn, full sculpted lips gently closed in calm neutral expression"
    distinctive_marks: str = "scattered small freckles across nose and cheeks, natural skin pores, unretouched imperfections"
    hair_style: str = "layered dark curly bob with a left side part, loose tousled curls sweeping to the jaw"
    hair_color: str = "deep mahogany with a few fine copper-lit curls at the hairline"
    facial_hair: str = "none"
    outfit: str = "worn petrol teal technical flight suit with a vermilion red inner collar over a black base layer"
    footwear: str = "scuffed dark charcoal utility boots"
    accessories: str = "none, no jewelry or glasses"
    art_style: str = "unretouched photorealistic live-action casting photograph, tack sharp, true skin pores and fabric weave"
    lighting: str = "broad flat shadowless cross-polarized neutral diffuse studio lighting from every direction, no rim light or cast shadows"
    background: str = "pure solid white (#FFFFFF) seamless studio sweep, no floor line, no text or labels"
    default_negative: str = (
        "airbrushed skin, beauty filter, glam retouching, waxy plastic render, 3D CGI gloss, dramatic rim light, "
        "hard cast shadows, cropped limbs, extra fingers, fused webbed fingers, multiple people, text, watermark, logo, frame"
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterDNA":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ReferenceAsset:
    id: str
    filename: str
    role: str = "face"  # face | body | pose | outfit | hair | style
    label: str = ""
    enabled: bool = True
    weight: float = 1.0
    sha256: str = ""
    width: int = 0
    height: int = 0
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReferenceAsset":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class LookPreset:
    id: str
    name: str
    hair_style: str
    hair_color: str
    facial_hair: str
    outfit: str
    footwear: str
    accessories: str
    notes: str = ""
    preview_generation_id: str | None = None
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LookPreset":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class GenerationRecord:
    id: str
    character_id: str
    stage: str  # explore | confirm | wardrobe | turnaround | map
    framing: str  # portrait | full_body
    view: str  # front | front_west | ... | look
    provider: str
    model: str
    seed: int
    seed_locked: bool
    width: int
    height: int
    quality_tier: str  # draft | confirm | master
    prompt: str
    negative_prompt: str
    compiled_prompt: str
    pose_preset: str
    coverage_mode: str
    look_id: str | None
    reference_ids: list[str]
    guide_used: str | None
    image_relpath: str
    sha256: str
    duration_s: float = 0.0
    starred: bool = False
    pinned_hero: bool = False
    pinned_turnaround: bool = False
    qc: dict[str, Any] | None = None
    parent_id: str | None = None
    provider_meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationRecord":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class CharacterProject:
    id: str
    title: str
    dna: CharacterDNA = field(default_factory=CharacterDNA)
    positive_template: str = ""
    negative_prompt: str = ""
    auto_compose: bool = True
    active_provider: str = "nano_banana"
    active_pose: str = "makehuman_forward_w"
    active_coverage: str = "feathered_blue_pigment"
    guide_style: str = "auto"  # auto | stick | mono | clay | none
    seed: int = 12345
    seed_locked: bool = False
    references: list[ReferenceAsset] = field(default_factory=list)
    looks: list[LookPreset] = field(default_factory=list)
    active_look_id: str | None = None
    hero_front_id: str | None = None
    hero_portrait_id: str | None = None
    turnaround_slots: dict[str, str] = field(default_factory=dict)  # view_id -> generation_id
    turnaround_maps: dict[str, dict[str, str]] = field(default_factory=dict)  # view_id -> {"normal": relpath, "depth": relpath}
    view_prompt_overrides: dict[str, str] = field(default_factory=dict)
    generations: list[GenerationRecord] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "dna": self.dna.to_dict(),
            "positive_template": self.positive_template,
            "negative_prompt": self.negative_prompt,
            "auto_compose": self.auto_compose,
            "active_provider": self.active_provider,
            "active_pose": self.active_pose,
            "active_coverage": self.active_coverage,
            "guide_style": self.guide_style,
            "seed": self.seed,
            "seed_locked": self.seed_locked,
            "references": [r.to_dict() for r in self.references],
            "looks": [lk.to_dict() for lk in self.looks],
            "active_look_id": self.active_look_id,
            "hero_front_id": self.hero_front_id,
            "hero_portrait_id": self.hero_portrait_id,
            "turnaround_slots": dict(self.turnaround_slots),
            "turnaround_maps": {k: dict(v) for k, v in self.turnaround_maps.items()},
            "view_prompt_overrides": dict(self.view_prompt_overrides),
            "generations": [g.to_dict() for g in self.generations],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterProject":
        return cls(
            id=data["id"],
            title=data.get("title", data["id"].title()),
            dna=CharacterDNA.from_dict(data.get("dna", {})),
            positive_template=data.get("positive_template", ""),
            negative_prompt=data.get("negative_prompt", ""),
            auto_compose=bool(data.get("auto_compose", True)),
            active_provider=data.get("active_provider", "nano_banana"),
            active_pose=data.get("active_pose", "makehuman_forward_w"),
            active_coverage=data.get("active_coverage", "feathered_blue_pigment"),
            guide_style=data.get("guide_style", "auto"),
            seed=int(data.get("seed", 12345)),
            seed_locked=bool(data.get("seed_locked", False)),
            references=[ReferenceAsset.from_dict(r) for r in data.get("references", [])],
            looks=[LookPreset.from_dict(lk) for lk in data.get("looks", [])],
            active_look_id=data.get("active_look_id"),
            hero_front_id=data.get("hero_front_id"),
            hero_portrait_id=data.get("hero_portrait_id"),
            turnaround_slots=dict(data.get("turnaround_slots", {})),
            turnaround_maps={k: dict(v) for k, v in data.get("turnaround_maps", {}).items()},
            view_prompt_overrides=dict(data.get("view_prompt_overrides", {})),
            generations=[GenerationRecord.from_dict(g) for g in data.get("generations", [])],
            created_at=data.get("created_at", utc_now_iso()),
            updated_at=data.get("updated_at", utc_now_iso()),
        )


STARTER_PRESETS: dict[str, dict[str, Any]] = {
    "mara_inspired": {
        "label": "Mara-Style Hero (Athletic / Curly Bob / Flight Suit)",
        "dna": CharacterDNA().to_dict(),
        "looks": [
            {
                "name": "Signature Flight Suit",
                "hair_style": "layered dark curly bob with a left side part, dense tousled loose corkscrew curls sweeping to the jaw",
                "hair_color": "deep mahogany with fine sunlit copper curls at the hairline",
                "facial_hair": "none",
                "outfit": "worn petrol teal technical flight suit with a vermilion red inner collar over a black wetsuit",
                "footwear": "scuffed matte charcoal utility boots",
                "accessories": "none",
            },
            {
                "name": "Off-Duty Linen & Braids",
                "hair_style": "neat shoulder-length box braids pulled half-back away from both ears",
                "hair_color": "espresso black with warm bronze highlights",
                "facial_hair": "none",
                "outfit": "relaxed sand-coloured heavy linen chore jacket over a ribbed ivory tank and tailored olive cargo trousers",
                "footwear": "worn tan leather lace-up boots",
                "accessories": "thin brass wrist watch",
            },
            {
                "name": "Winter Harbor Gear (Platinum Buzz)",
                "hair_style": "close-cropped 4mm buzz cut showing clean scalp silhouette and both ears",
                "hair_color": "warm bleached platinum blonde with dark roots",
                "facial_hair": "none",
                "outfit": "weathered ochre waterproof parka unzipped over a charcoal heavy fisherman rib-knit turtleneck and dark navy work trousers",
                "footwear": "heavy-lugged black weather boots",
                "accessories": "none",
            },
        ],
    },
    "ren_inspired": {
        "label": "Ren-Style Diver (Compact / Low Knot / Immersion Suit)",
        "dna": CharacterDNA(
            name="Kira",
            age="36",
            gender_presentation="adult Japanese woman",
            frame="female",
            height_cm=164,
            ancestry_complexion="light golden-olive sun-touched skin with wind-pink cheeks",
            build="compact, wiry athletic swimmer's build with lean shoulders and strong forearms",
            face_structure="broad compact square face, wide high cheekbones, flared jaw tapering to a gently recessed dimpled chin",
            eyes="long softly hooded almond eyes with epicanthic folds, one lid slightly more unfolded, warm dark amber irises, straight black brows",
            nose_lips="short nose with low bridge and softly modelled tip, crisp cupid's bow with subtle restrained closed-mouth expression",
            distinctive_marks="small distinctive dark mole beneath left eye, natural pores and fine outdoor skin texture",
            hair_style="glossy hair brushed back in a practical low knot behind both exposed ears, a few loose damp strands",
            hair_color="blue-black",
            facial_hair="none",
            outfit="worn vivid signal vermilion immersion suit open over a dark navy ribbed collar with pale reflective piping",
            footwear="matte black neoprene deck boots",
            accessories="none",
        ).to_dict(),
        "looks": [
            {
                "name": "Signal Immersion Suit",
                "hair_style": "brushed back in a practical low knot behind both exposed ears, a few loose damp strands",
                "hair_color": "glossy blue-black",
                "facial_hair": "none",
                "outfit": "worn vivid signal vermilion immersion suit open over a dark navy ribbed collar with pale reflective piping",
                "footwear": "matte black neoprene deck boots",
                "accessories": "none",
            },
            {
                "name": "Dockside Wool Coat & Bob",
                "hair_style": "sleek chin-length blunt bob tucked behind left ear",
                "hair_color": "natural ink black with subtle steel sheen",
                "facial_hair": "none",
                "outfit": "structured dark slate boiled-wool peacoat over a heather grey merino crewneck and straight indigo denim",
                "footwear": "scuffed dark leather Chelsea boots",
                "accessories": "none",
            },
        ],
    },
    "ivar_inspired": {
        "label": "Ivar-Style Mariner (67 / Weathered / Deck Jacket)",
        "dna": CharacterDNA(
            name="Torsten",
            age="67",
            gender_presentation="older adult man",
            frame="male",
            height_cm=181,
            ancestry_complexion="windburnt fair weathered skin with broken capillaries and fine sun spots",
            build="tall, broad-shouldered sinewy weathered build with long forearms and working hands",
            face_structure="long rectangular gaunt face with broad craggy cheekbones and strong angular jaw",
            eyes="pale grey-blue deep-set eyes, thick greying salt-and-pepper eyebrows, pronounced crow's feet",
            nose_lips="strong broken Roman nose, thin weathered upper lip, firm neutral closed mouth",
            distinctive_marks="deep forehead wrinkles, short old diagonal healed scar high on left cheek",
            hair_style="receding and cropped windswept hair brushed back with tight short sides",
            hair_color="silver-grey with dark roots",
            facial_hair="coarse silver-grey 2mm stubble over jaw and chin",
            outfit="worn ochre yellow waterproof deck jacket unzipped at the raised collar over a charcoal rib-knit high-neck sweater and heavy canvas trousers",
            footwear="salt-stained dark brown leather work boots",
            accessories="none",
        ).to_dict(),
        "looks": [
            {
                "name": "Ochre Deck Jacket",
                "hair_style": "receding and cropped windswept hair brushed back with tight short sides",
                "hair_color": "silver-grey with dark roots",
                "facial_hair": "coarse silver-grey 2mm stubble over jaw and chin",
                "outfit": "worn ochre yellow waterproof deck jacket unzipped at the raised collar over a charcoal rib-knit high-neck sweater",
                "footwear": "salt-stained dark brown leather work boots",
                "accessories": "none",
            },
            {
                "name": "Harbor Workshop (Full Beard)",
                "hair_style": "short swept-back silver hair",
                "hair_color": "weathered white-silver",
                "facial_hair": "trimmed full salt-and-pepper mariner beard (12mm)",
                "outfit": "oil-stained dark olive waxed canvas apron over a faded chambray work shirt with rolled sleeves",
                "footwear": "heavy steel-toe brown boots",
                "accessories": "none",
            },
        ],
    },
    "blank_slate": {
        "label": "Blank Custom Character",
        "dna": CharacterDNA(
            name="Avery",
            age="32",
            gender_presentation="adult person",
            frame="female",
            height_cm=173,
            ancestry_complexion="natural olive skin with subtle freckles",
            build="balanced athletic build, natural proportions",
            face_structure="oval face with defined jawline and subtle natural asymmetry",
            eyes="clear hazel eyes, natural expressive brows",
            nose_lips="straight nose, relaxed neutral closed lips",
            distinctive_marks="subtle beauty mark near right cheekbone, natural skin pores",
            hair_style="medium layered wavy hair swept cleanly off the forehead",
            hair_color="warm chestnut brown",
            facial_hair="none",
            outfit="structured slate utility jacket over a dark charcoal knit tee and fitted dark trousers",
            footwear="matte black leather boots",
            accessories="none",
        ).to_dict(),
        "looks": [],
    },
}
