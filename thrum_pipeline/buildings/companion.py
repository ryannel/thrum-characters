"""Gameplay geometry and authoring metadata. Coordinates are Blender world metres."""

from .hall import THICKNESS


def companion(s):
    portals = []
    colliders = []
    for side, openings in s.spec["walls"].items():
        s.side = side
        colliders.append(
            dict(
                node=f"Shell.{side}",
                shape="mesh",
                surface="timber" if s.timber else "masonry",
            )
        )
        for index, o in enumerate(openings):
            name = f"{side}.{o['kind']}.{index}"
            if o["kind"] != "door":
                colliders.append(
                    dict(node=name + ".Glass", shape="two_sided_mesh", surface="glass")
                )
                continue
            center = o["center"]
            floor = s.world(center, THICKNESS / 2, s.floor)
            outside = s.world(center, -1.15, s.floor)
            inside = s.world(center, THICKNESS + 0.5, s.floor)
            portals.append(
                dict(
                    id=name,
                    threshold=floor,
                    approach=[outside, inside],
                    entry_rise=s.floor,
                    target_width=1.0,
                    target_height=2.1,
                    leaves=[
                        n for n, door in s.doors.items() if door["opening"] == name
                    ],
                )
            )
            colliders.append(
                dict(node=name + ".Threshold", shape="mesh", surface="stone")
            )
    for name in s.parts:
        if name in s.doors:
            colliders.append(
                dict(node=name, shape="convex_hull", surface="timber", dynamic=True)
            )
        elif name.startswith(
            (
                "Structure.Deck",
                "Studio.Bench",
                "Studio.Shelf",
                "Studio.Stool",
                "Hearth.Stack",
                "Roof.Slates",
            )
        ):
            colliders.append(
                dict(
                    node=name,
                    shape="mesh",
                    surface="stone"
                    if name.startswith("Hearth")
                    else "roof"
                    if name.startswith("Roof")
                    else "timber",
                )
            )
    s.side = None
    return dict(
        units="metres",
        up="Z",
        to_gltf=["x", "z", "-y"],
        doors=s.doors,
        portals=portals,
        collision=colliders,
        parts=list(s.parts),
    )
