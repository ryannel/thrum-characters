"""One acquisition contract, shared by the online and offline entry points."""

VERSION = "opaque-v1"
BODY = "contour"
MAPS = "contourmaps"
PLANE = "contourplane"
DETAIL = "contour-detail"
DEVELOPMENT = ("orla", "arun", "mara", "ivar", "ren")
TEST = ("sanaa", "lev")
# Each slot is immutable. No alternates or extra calls after a refusal.
SLOTS = {
    BODY: "head",
    MAPS + "-depth": BODY,
    MAPS + "-normal": BODY,
    DETAIL: BODY,
    DETAIL + "-depth": DETAIL,
    DETAIL + "-normal": DETAIL,
}
OPTIONAL = MAPS + "-normal"
BUDGET = {role: 0.5 if role == BODY else 0.25 for role in SLOTS}
