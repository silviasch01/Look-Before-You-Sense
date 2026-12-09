"""
Generate furniture PLY meshes for rectroom_furnished.

Room geometry (from Piano_*.ply analysis):
  Total:          x=[-4.55, 4.55], y=[-2.0, 2.0], z=[0, 3] m
  Partition wall: x=[1.45, 1.65], y=[-2.0, 1.0]   (20 cm thick)
  Large room:     x=[-4.55, 1.45], y=[-2.0, 2.0]  (~6 m × 4 m)
  Small room:     x=[1.65, 4.55],  y=[-2.0, 2.0]  (~2.9 m × 4 m)

Layout:
  Small room — 3 workstations (1 column × 3 rows)
  Large room — 8 workstations (2 columns × 4 rows)
"""

import struct
import os
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "meshes")


def _box_parts(x, y, z, w, d, h):
    """Return (vertices, faces) for a box with corner at (x,y,z), size w×d×h."""
    verts = np.array([
        [x,     y,     z    ],
        [x + w, y,     z    ],
        [x + w, y + d, z    ],
        [x,     y + d, z    ],
        [x,     y,     z + h],
        [x + w, y,     z + h],
        [x + w, y + d, z + h],
        [x,     y + d, z + h],
    ], dtype=np.float32)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],   # bottom
        [4, 5, 6], [4, 6, 7],   # top
        [0, 1, 5], [0, 5, 4],   # front
        [2, 3, 7], [2, 7, 6],   # back
        [0, 4, 7], [0, 7, 3],   # left
        [1, 2, 6], [1, 6, 5],   # right
    ], dtype=np.int32)
    return verts, faces


def write_ply(path, parts):
    """Write a binary PLY file merging multiple (verts, faces) parts."""
    all_v, all_f, offset = [], [], 0
    for v, f in parts:
        all_v.append(v)
        all_f.append(f + offset)
        offset += len(v)
    verts = np.concatenate(all_v)
    faces = np.concatenate(all_f)

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(verts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    with open(path, "wb") as f:
        f.write(header)
        f.write(verts.tobytes())
        for tri in faces:
            f.write(struct.pack("<B3i", 3, int(tri[0]), int(tri[1]), int(tri[2])))


def make_scrivania(path, desk_x, desk_y, w=0.6, d=1.0, h_top=0.05, h_leg=0.75):
    """Desk: tabletop + 4 legs. desk_x/desk_y are the back-left corner."""
    lw = 0.05  # leg width
    parts = [
        _box_parts(desk_x,         desk_y,         h_leg, w,  d,   h_top),  # tabletop
        _box_parts(desk_x,         desk_y,         0,     lw, lw,  h_leg),  # leg BL
        _box_parts(desk_x + w - lw, desk_y,        0,     lw, lw,  h_leg),  # leg BR
        _box_parts(desk_x,         desk_y + d - lw, 0,    lw, lw,  h_leg),  # leg FL
        _box_parts(desk_x + w - lw, desk_y + d - lw, 0,  lw, lw,  h_leg),  # leg FR
    ]
    write_ply(path, parts)


def make_sedia(path, seat_x, seat_y, sw=0.45, sd=0.45, seat_z=0.45,
               seat_h=0.05, back_h=0.40):
    """Chair: seat + backrest."""
    parts = [
        _box_parts(seat_x, seat_y,          seat_z,          sw, sd,   seat_h),
        _box_parts(seat_x, seat_y + sd - 0.05, seat_z + seat_h, sw, 0.05, back_h),
    ]
    write_ply(path, parts)


# ── layout parameters ─────────────────────────────────────────────────────────

DESK_W  = 1.0   # desk width along y
DESK_D  = 0.6   # desk depth along x
CHAIR_W = 0.45
CHAIR_OFFSET_X = 0.10  # gap between desk front and chair back

# Small room workstations (x=[1.65,4.55], usable x=[1.95,4.25], y=[-1.7,1.7])
# Desk back-left corner: x=2.5, centered on y-axis
SMALL_DESK_X   = 2.5
SMALL_CHAIR_X  = SMALL_DESK_X + DESK_D + CHAIR_OFFSET_X   # 3.2
SMALL_ROW_Y    = [-1.5, -0.5, 0.5]   # y of desk back-left corner (width=1.0 → centers at -1.0, 0.0, 1.0)

# Large room workstations (x=[-4.55,1.45], usable x=[-4.25,1.15], y=[-1.7,1.7])
# Column A (left)
COL_A_DESK_X  = -4.0
COL_A_CHAIR_X = COL_A_DESK_X + DESK_D + CHAIR_OFFSET_X   # -3.3

# Column B (right, central aisle)
COL_B_DESK_X  = -1.5
COL_B_CHAIR_X = COL_B_DESK_X + DESK_D + CHAIR_OFFSET_X   # -0.8

LARGE_ROW_Y = [-1.7, -0.7, 0.3, 1.3]   # y of desk back-left corner (4 rows, width=1.0 → centers at -1.2,-0.2,0.8,1.8... hmm)

# Actually let me center them nicely: centers at -1.2, -0.4, 0.4, 1.2 → back-left = center - 0.5
LARGE_ROW_Y = [-1.7, -0.9, -0.1, 0.7]   # back-left corners → centers at -1.2, -0.4, 0.4, 1.2


# ── generate ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Small room: 3 workstations ---
    print("Small room (3 workstations):")
    for i, row_y in enumerate(SMALL_ROW_Y, start=1):
        desk_path  = os.path.join(OUTPUT_DIR, f"scrivania_p{i}.ply")
        chair_path = os.path.join(OUTPUT_DIR, f"sedia_p{i}.ply")
        # desk back-left corner at (SMALL_DESK_X, row_y)
        make_scrivania(desk_path,  SMALL_DESK_X,  row_y)
        # chair centered on row (row_y + DESK_W/2 - CHAIR_W/2)
        chair_y = row_y + (DESK_W - CHAIR_W) / 2
        make_sedia(chair_path, SMALL_CHAIR_X, chair_y)
        print(f"  S{i}: desk x=[{SMALL_DESK_X:.2f},{SMALL_DESK_X+DESK_D:.2f}]"
              f" y=[{row_y:.2f},{row_y+DESK_W:.2f}]"
              f"  chair x=[{SMALL_CHAIR_X:.2f},{SMALL_CHAIR_X+CHAIR_W:.2f}]"
              f" y=[{chair_y:.2f},{chair_y+CHAIR_W:.2f}]")

    # --- Large room: 8 workstations (4 per column) ---
    print("\nLarge room (8 workstations):")
    station = 1
    for col_label, desk_x, chair_x in [
        ("A", COL_A_DESK_X, COL_A_CHAIR_X),
        ("B", COL_B_DESK_X, COL_B_CHAIR_X),
    ]:
        for row_y in LARGE_ROW_Y:
            desk_path  = os.path.join(OUTPUT_DIR, f"scrivania_g{station}.ply")
            chair_path = os.path.join(OUTPUT_DIR, f"sedia_g{station}.ply")
            make_scrivania(desk_path,  desk_x, row_y)
            chair_y = row_y + (DESK_W - CHAIR_W) / 2
            make_sedia(chair_path, chair_x, chair_y)
            print(f"  G{station} (col {col_label}): desk x=[{desk_x:.2f},{desk_x+DESK_D:.2f}]"
                  f" y=[{row_y:.2f},{row_y+DESK_W:.2f}]"
                  f"  chair x=[{chair_x:.2f},{chair_x+CHAIR_W:.2f}]"
                  f" y=[{chair_y:.2f},{chair_y+CHAIR_W:.2f}]")
            station += 1

    print(f"\nDone: 11 scrivanie + 11 sedie in {OUTPUT_DIR}")
