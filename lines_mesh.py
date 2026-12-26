"""Meshes of a generic coax (pin 1.0 mm, bore 2.3 mm), straight or with a 90 deg bend; units mm.

    python lines_mesh.py straight.msh bend.msh

Attributes: 11 port 1 (z = -5), 12 port 2 (z = 5, or x = 5 behind the bend), 13 metal. The axis of the straight line and of port 1 is x = y = 0."""
import sys

import gmsh

r, R, L = 0.5, 1.15, 5.0


def line(rad, bend):
    o = gmsh.model.occ
    a = o.addCylinder(0, 0, -L, 0, 0, L if bend else 2 * L, rad)
    return o.fuse([(3, a)], [(3, o.addCylinder(0, 0, 0, L, 0, 0, rad)), (3, o.addSphere(0, 0, 0, rad))])[0] if bend else [(3, a)]


for file, bend in zip(sys.argv[1:], (False, True)):
    gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.model.occ.cut(line(R, bend), line(r, bend)); gmsh.model.occ.synchronize()
    faces = {11: [], 12: [], 13: []}
    for _, t in gmsh.model.getEntities(2):
        b = gmsh.model.getBoundingBox(2, t)
        faces[11 if b[5] < -L + 1e-3 else 12 if (b[0] if bend else b[2]) > L - 1e-3 else 13].append(t)
    assert len(faces[11]) == len(faces[12]) == 1, faces
    gmsh.model.addPhysicalGroup(3, [t for _, t in gmsh.model.getEntities(3)], 1)
    for tag, some in faces.items():
        gmsh.model.addPhysicalGroup(2, some, tag)
    for key, value in {"MeshSizeMax": 0.45, "MeshSizeFromCurvature": 14, "ElementOrder": 2, "HighOrderOptimize": 2, "MshFileVersion": 2.2}.items():
        gmsh.option.setNumber(f"Mesh.{key}", value)
    gmsh.model.mesh.generate(3); print(file, len(gmsh.model.mesh.getElementsByType(11)[0]), "tets"); gmsh.write(file); gmsh.finalize()
