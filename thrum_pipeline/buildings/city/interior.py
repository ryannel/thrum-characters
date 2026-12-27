"""Interior zoning and circulation for a shop with a private residential stair."""

from .plan import STAIR_Y, STAIR_BACK, SLAB

FRONT = 3.12
DIVIDE = 5.98
THICK = 0.06


def slab(s, i, z):
    p = s.plan
    s.select("Slab")
    # Keep a finished common datum on both sides of each interior door.
    outer = p.w - 0.22
    a = p.stair_x + THICK
    boxes = [
        (0.22, outer, 0.26, STAIR_Y),
        (0.22, a, STAIR_Y, STAIR_BACK - THICK),
        (0.22, outer, STAIR_BACK - THICK, p.depth - 0.22),
        (0.22, p.elbow - 0.22, p.depth - 0.22, p.depth + p.extra - 0.22),
    ]
    if not i:
        # Keep identical ground polygons through a lot promotion. Splitting the
        # entrance tread at the stair changed a grazing depth by one float ULP.
        s.block("Floor", 0.22, outer, 0.26, p.depth - 0.22, 0, z)
        s.block(
            "Floor",
            0.22,
            p.elbow - 0.22,
            p.depth - 0.22,
            p.depth + p.extra - 0.22,
            0,
            z,
        )
        return
    for x0, x1, y0, y1 in boxes:
        s.block("Stucco", x0, x1, y0, y1, max(0, z - SLAB), z - 0.022)
        s.block("Floor", x0, x1, y0, y1, z - 0.022, z)


def flight(s, stair):
    """Two side-by-side flights. A complete return shares the same shaft on every floor."""
    p = s.plan
    start, top = stair["from_m"], stair["to_m"]
    mid = (start + top) * 0.5
    n = stair["risers"] // 2
    rise, going, run = stair["rise"], stair["going"], stair["run"]
    gap = 0.11
    west, east = p.stair_x + THICK, p.w - 0.22
    center = (west + east) / 2
    turn = STAIR_Y + run
    s.select("Stair")
    s.block("Oak", west, east, turn, STAIR_BACK - THICK, mid - 0.225, mid)
    for sign, x0, x1, z0, y0, edge in [
        (1, center + gap / 2, east, start, STAIR_Y, center + gap / 2 + 0.065),
        (-1, west, center - gap / 2, mid, turn, center - gap / 2 - 0.065),
    ]:
        s.select("Stair")
        with s.along((x1, 0), (x1, 1)):
            # Local X reads along the stair, depth across the tread.
            profile = []
            for j in range(n):
                y = y0 + sign * j * going
                z = z0 + j * rise
                if j < n - 1:
                    profile.extend(
                        [(y, z + rise - 0.032), (y + going * sign, z + rise - 0.032)]
                    )
            profile.extend([(y, z - 0.162), (y0, z0 - 0.162)])
            s.prism("Stucco", profile, 0, x1 - x0)
            s.select("Stringers", 0.003)
            for x in (0.035, x1 - x0 - 0.035):
                s.bar("Marine", (y0, z0 + 0.025), (y, z + 0.025), x, 0.232, 0.068)
        for j in range(n - 1):
            y = y0 + sign * j * going
            z = z0 + (j + 1) * rise
            s.select("Treads", 0.004)
            s.box(
                "Oak",
                (x0 + x1) / 2,
                y + sign * (going / 2 - 0.012),
                z - 0.023,
                x1 - x0,
                going + 0.024,
                0.046,
            )
            s.box(
                "Brass",
                (x0 + x1) / 2,
                y + sign * 0.026,
                z + 0.001,
                x1 - x0 - 0.1,
                0.024,
                0.002,
            )
        s.select("Rail")
        for j in range(2 * n - 1):
            y = y0 + sign * j * going / 2
            base = z0 + (j // 2 + 1) * rise
            cap = z0 + (j / 2 + 1) * rise + 0.898
            if j in (0, 2 * n - 2):
                s.box(
                    "Marine",
                    edge,
                    y,
                    (base + cap) / 2 - 0.051,
                    0.104,
                    0.104,
                    cap - base + 0.243,
                )
                s.box("Oak", edge, y, cap + 0.103, 0.146, 0.146, 0.075)
            else:
                s.rod("Iron", (edge, y, base - 0.024), (edge, y, cap), 0.015, 8)
                if j % 2 == 1:
                    s.rod(
                        "Brass", (edge, y, cap - 0.27), (edge, y, cap - 0.2), 0.027, 8
                    )
        s.rod(
            "Oak",
            (edge, y0, z0 + rise + 0.898),
            (edge, y0 + sign * run, z0 + n * rise + 0.898),
            0.047,
        )
    if stair["floor"] == len(p.stairs) - 1:
        s.level = f"F{stair['floor'] + 1}"
        s.select("Rail")
        for j in range(10):
            x = center + 0.04 + (east - center - 0.08) * j / 9
            y = STAIR_Y - 0.07
            s.box("Marine", x, y, top + 0.48, 0.039, 0.039, 0.96)
        s.rod("Oak", (center, y, top + 0.97), (east, y, top + 0.97), 0.051)


def partition(s, start, end, z, ceiling, door=None, material="Stucco"):
    with s.along(start, end) as length:
        stop = 0
        spans = []
        if door:
            center, width, sign, role = door
            lo, hi = center - width / 2, center + width / 2
            if lo < 0.06 or hi > length - 0.06:
                raise ValueError(f"{role} does not fit partition")
            spans.append((0, lo))
            stop = hi
            head = z + 2.17
            s.select("Partitions")
            s.block(material, lo, hi, -THICK, THICK, head, ceiling)
            s.select("Linings", 0.003)
            for u in (lo + 0.032, hi - 0.032):
                s.box("Ivory", u, 0, z + 1.085, 0.064, 0.148, 2.17)
            s.box("Ivory", center, 0, head - 0.03, width, 0.15, 0.06)
            for side in (-1, 1):
                for u in (lo - 0.009, hi + 0.009):
                    s.box("Ivory", u, side * 0.08, z + 1.082, 0.083, 0.045, 2.164)
                s.box(
                    "Ivory",
                    center,
                    side * 0.08,
                    head + 0.023,
                    width + 0.103,
                    0.045,
                    0.099,
                )
            s.openings.append(
                dict(
                    name=role,
                    level=s.level,
                    center=s.world(center, 0, z),
                    clear_width=width - 0.128,
                    axis=s.axis,
                )
            )
            if sign:
                leaf(s, lo + 0.064, hi - 0.064, z, sign, role)
        spans.append((stop, length))
        for a, b in spans:
            s.select("Partitions")
            s.block(material, a, b, -THICK, THICK, z, ceiling)
            s.select("Linings", 0.003)
            for side in (-1, 1):
                s.box(
                    "Ivory", (a + b) * 0.5, side * 0.073, z + 0.074, b - a, 0.026, 0.148
                )
                s.box(
                    "Ivory",
                    (a + b) * 0.5,
                    side * 0.079,
                    ceiling - 0.064,
                    b - a,
                    0.042,
                    0.128,
                )


def leaf(s, lo, hi, z, sign, role):
    span = hi - lo
    s.select(role, 0.002, (lo, 0.029 * sign, z))
    s.doors[s.key] = dict(
        origin=s.part.pivot,
        axis=[0, 0, 1],
        degrees=90 * sign,
        role=role,
        clear_width=span - 0.089,
        level=s.level,
    )
    x = (lo + hi) / 2
    s.box("Marine", x, 0, z + 1.062, span - 0.024, 0.053, 2.066)
    for side in (-1, 1):
        for h, size in ((0.535, 0.703), (1.528, 0.894)):
            for sign_x in (-1, 1):
                u = x + sign_x * span * 0.217
                s.box("Marine", u, side * 0.032, z + h, span * 0.349, 0.013, size)
                s.box("Sage", u, side * 0.04, z + h, span * 0.28, 0.012, size - 0.094)
        xh = hi - 0.1
        s.rod(
            "Brass", (xh, 0.022 * side, z + 0.968), (xh, 0.083 * side, z + 0.968), 0.024
        )
        s.rod(
            "Gold",
            (xh - 0.111, 0.085 * side, z + 0.968),
            (xh + 0.02, 0.085 * side, z + 0.968),
            0.02,
        )


def room(s, name, x, y, z):
    s.rooms.append(dict(name=name, level=s.level, target=[x, y, z]))


def zones(s, i, z, top):
    p = s.plan
    c, x, w, d = p.inner, p.stair_x, p.w - 0.22, p.depth

    def wall(a, b, door=None, finish="Stucco"):
        partition(s, a, b, z, top, door, finish)

    link = x - 0.74
    if not i:
        side_door = None
        if p.side_lobby:
            wall((x, 2.08), (w, 2.08), finish="Sage")
            side_door = (p.side_lobby - 2.06, 1.17, -1, "StairDoor")
        elif p.through_shop:
            wall((x, 2.06), (w, 2.06), (p.w - 1.03 - x, 1.17, 1, "StairDoor"), "Sage")
        else:
            lead = p.w - 1.75
            wall((lead, 0.265), (lead, 2.06), finish="Sage")
            wall((x, 2.06), (lead, 2.06), finish="Sage")
        wall((x, 2.06), (x, STAIR_BACK - 0.06), side_door, "Sage")
        wall((0.22, STAIR_BACK), (w, STAIR_BACK), (link - 0.22, 1.14, 1, "StockDoor"))
        wall((x, STAIR_BACK + 0.06), (x, d - 0.22), (1.41, 1.058, -1, "StaffDoor"))
        if p.through_shop:
            room(s, p.shop_name, (x + 0.22) / 2, 2.70, z)
            room(s, "Stair lobby", p.w - 1.0, p.side_lobby or 2.76, z)
        else:
            room(s, p.shop_name, 1.24, 2.81, z)
            room(s, "Private entrance", p.w - 1.0, 2.46, z)
        room(s, "Stockroom", link, 9.52, z)
        room(s, "Staff washroom", x + 0.92, 10.31, z)
    else:
        wall((0.22, FRONT), (w, FRONT), (link - 0.22, 1.14, -1, "FrontDoor"), "Sage")
        wall((x, FRONT + 0.06), (x, STAIR_BACK - 0.06), (0.76, 1.234, 0, "Landing"))
        wall((c, FRONT + 0.06), (c, DIVIDE), (1.43, 1.074, 1, "StudyDoor"))
        wall((c, DIVIDE), (c, STAIR_BACK - 0.06), (1.21, 1.074, 1, "BathDoor"), "Tile")
        wall((0.22, DIVIDE), (c - 0.06, DIVIDE), finish="Tile")
        wall((0.22, STAIR_BACK), (w, STAIR_BACK), (link - 0.22, 1.14, 1, "RearDoor"))
        room(
            s, ["", "Sitting room", "Main bedroom", "Artist's studio"][i], link, 1.97, z
        )
        room(s, ["", "Music room", "Dressing room", "Print room"][i], c - 0.74, 4.64, z)
        room(s, "Bathroom", c - 1.29, 7.21, z)
        room(s, ["", "Dining room", "Guest bedroom", "Loft bedroom"][i], link, 9.99, z)
    wall(
        (0.22, d - 0.22),
        (p.elbow - 0.22, d - 0.22),
        ((p.elbow - 0.44) / 2, 1.16, 0 if i == 1 else 1, "ReturnDoor"),
    )
    work = {
        "Books": "Bindery",
        "Tea": "Tea kitchen",
        "Bakery": "Bakehouse",
        "General": "Workshop",
        "Produce": "Packing room",
        "Draper": "Sewing room",
    }[p.lot["shop"]]
    room(s, [work, "Kitchen", "Library", "Workroom"][i], p.elbow / 2, d + 1.3, z)


def furnish(s):
    from .interior_fit import fit_out

    p = s.plan
    for i, z in enumerate(p.levels):
        top = (p.levels + [p.height])[i + 1] - SLAB
        s.level = f"F{i}"
        slab(s, i, z)
        zones(s, i, z, top)
        fit_out(s, i, z, top)
        if i < len(p.stairs):
            flight(s, p.stairs[i])
