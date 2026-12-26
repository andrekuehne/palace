"""Unit cell of a coax-fed patch antenna in an array, 10 GHz. Needs the Gmsh Python package. Units mm.

    python patch_mesh.py patch.msh

The origin is on the ground plane under the middle of the patch, the feed at x = -FEED, y = 0.
Volumes: 1 air, 2 substrate, 3 filling of the coax. Faces: 11 coax port, 12 top, 13 metal, 21/22 walls at -x/+x, 23/24 walls at -y/+y."""
import sys

import gmsh
import numpy as np

D = 14.99                           # cell, half a wavelength
H = 1.524                           # substrate, relative permittivity 3.6
LENGTH, W, FEED = 6.92, 9.0, 2.2    # patch along x and y, feed off its middle
A, B, DEPTH = 0.635, 2.126, 6.0     # radius of the pin and of the bore, 50 ohm with permittivity 2.1, length of the coax
TOP = 12.0

gmsh.initialize()
o, m = gmsh.model.occ, gmsh.model.mesh
air = o.addBox(-D / 2, -D / 2, H, D, D, TOP - H)
substrate = o.addBox(-D / 2, -D / 2, 0, D, D, H)
line = o.addCylinder(-FEED, 0, -DEPTH, 0, 0, DEPTH, B)
pin = o.addCylinder(-FEED, 0, -DEPTH, 0, 0, DEPTH + H, A)
patch = o.addRectangle(-LENGTH / 2, -W / 2, H, LENGTH, W)
filled, _ = o.cut([(3, substrate), (3, line)], [(3, pin)])
_, parts = o.fragment([(3, air)] + filled, [(2, patch)])
o.synchronize()
sheet = {t for d, t in parts[-1] if d == 2}

groups = {k: [] for k in (11, 12, 13, 21, 22, 23, 24)}
for _, t in gmsh.model.getEntities(2):
    x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(2, t)
    e = 1e-3
    if len(gmsh.model.getAdjacencies(2, t)[0]) == 2:
        k = 13 if t in sheet else None
    else:
        k = (11 if z1 < -DEPTH + e else 12 if z0 > TOP - e else 21 if x1 < -D / 2 + e else 22 if x0 > D / 2 - e
             else 23 if y1 < -D / 2 + e else 24 if y0 > D / 2 - e else 13)
    if k:
        groups[k].append(t)
for low, high, shift in ((21, 22, (D, 0, 0)), (23, 24, (0, D, 0))):
    move = np.eye(4)
    move[:3, 3] = shift
    for r in groups[high]:
        c = np.array(o.getCenterOfMass(2, r)) - shift
        d = min(groups[low], key=lambda t: np.linalg.norm(np.array(o.getCenterOfMass(2, t)) - c))
        m.setPeriodic(2, [r], [d], move.ravel().tolist())
for _, t in gmsh.model.getEntities(3):
    z = o.getCenterOfMass(3, t)[2]
    gmsh.model.addPhysicalGroup(3, [t], 1 if z > H else 2 if z > 0 else 3)
for k, faces in groups.items():
    gmsh.model.addPhysicalGroup(2, faces, k)

# fine at the edges of the patch and near the port: a lumped port takes the field as exactly 1/r
f = m.field
distance, edges, box, size = f.add("Distance"), f.add("Threshold"), f.add("Box"), f.add("Min")
f.setNumbers(distance, "CurvesList", sorted({abs(c) for t in sheet for _, c in gmsh.model.getBoundary([(2, t)], oriented=False)}))
f.setNumber(distance, "Sampling", 60)
for k, v in dict(InField=distance, SizeMin=0.35, SizeMax=2.6, DistMin=0, DistMax=5).items():
    f.setNumber(edges, k, v)
for k, v in dict(VIn=0.5, VOut=1e22, XMin=-FEED - B - 0.01, XMax=-FEED + B + 0.01, YMin=-B - 0.01, YMax=B + 0.01, ZMin=-DEPTH - 0.01,
                 ZMax=-DEPTH + 1.5).items():
    f.setNumber(box, k, v)
f.setNumbers(size, "FieldsList", [edges, box])
f.setAsBackgroundMesh(size)
for k, v in {"MeshSizeFromCurvature": 14, "MeshSizeExtendFromBoundary": 0, "MeshSizeFromPoints": 0, "ElementOrder": 2, "HighOrderOptimize": 1,
             "MshFileVersion": 2.2}.items():
    gmsh.option.setNumber(f"Mesh.{k}", v)
m.generate(3)
gmsh.write(sys.argv[1])
gmsh.finalize()
text = open(sys.argv[1]).read()     # Palace takes the pairs of walls from its configuration and refuses to be told twice
if "$Periodic" in text:
    with open(sys.argv[1], "w", newline="\n") as file:
        file.write(text[:text.index("$Periodic")] + text.split("$EndPeriodic\n", 1)[1])
