"""Prepare the shipped collision hulls with the same loader and triangulation as the Python scene."""
import sys
from pathlib import Path

import coal
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def write_array(stream, dtype, name, data):
    values = (float(x).hex() if dtype == "double" else str(int(x)) for x in data.ravel())
    stream.write(f"static constexpr {dtype} {name}[] = {{")
    for i, value in enumerate(values):
        if i % 12 == 0:
            stream.write("\n")
        stream.write(value + ",")
    stream.write("\n};\n")


def prepare(stream, meshes):
    entries = []
    for i, path in enumerate(meshes):
        mesh = coal.MeshLoader().load(str(path), np.ones(3))
        points = np.asarray(mesh.vertices(), float)
        write_array(stream, "double", f"points{i}", points)
        # URDF parts in metres or millimetres. Coplanar facets can triangulate
        # differently after scaling, so prepare both from the exact coordinates.
        for unit, scale in enumerate((1., .001)):
            try:
                hull = ConvexHull(points * scale)
            except QhullError:
                continue  # no precomputed hull, use the normal loader at scene construction
            remap = np.empty(len(points), dtype=int)
            remap[hull.vertices] = np.arange(len(hull.vertices))
            name = f"mesh{i}_{unit}"
            write_array(stream, "int", name + "_vertices", hull.vertices)
            write_array(stream, "int", name + "_faces", remap[hull.simplices])
            entries.append(f"  {{{scale}, points{i}, {len(points)}, {name}_vertices, {len(hull.vertices)}, "
                           f"{name}_faces, {len(hull.simplices)}}},")
    stream.write(f"static constexpr std::array<PreparedHull, {len(entries)}> prepared = {{{{\n")
    stream.write("\n".join(entries))
    stream.write("\n}};\n")


if __name__ == "__main__":
    output = Path(sys.argv[1])
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="ascii") as stream:
        prepare(stream, sorted(sys.argv[2:]))
    temporary.replace(output)
