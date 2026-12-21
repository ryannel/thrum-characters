"""Pairs of half-resolution field grids and original colour sheets."""

FIELD_PARENTS = {
    "contourmaps": "contour",
    "half": "fine",
    "core": "multi",
    "scanmaps": "scan",
    "zonemaps": "zones",
    "localmaps": "local",
    "beachmaps": "beach",
    "recutmaps": "recut",
}

SLOPES = {
    "contourslope": "contourmaps",
    "zoneslope": "zonemaps",
    "recutslope": "recutmaps",
    "halfslope": "half",
}
PLANE_ROLES = {
    "coreplane": "core",
    "contourplane": "contourmaps",
    "halfplane": "half",
    "zoneplane": "zonemaps",
    "recutplane": "recutmaps",
}
SLOPES.update(PLANE_ROLES)
PARENTS = {**FIELD_PARENTS, **{k: FIELD_PARENTS[r] for k, r in SLOPES.items()}}
