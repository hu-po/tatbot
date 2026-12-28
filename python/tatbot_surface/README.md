# tatbot_surface

Torch-free readers for the one reference body surface and the records placed on
it. numpy and scipy only, plus `tatbot-contracts`; no torch, shapely, physics
engine, renderer or Node bridge.

| Module | Reads |
|---|---|
| `gltf_surface` | the checked-in SOMA mid GLB as canonical faces and vertices, digest-checked |
| `rig` | `load_body_rig()` reads the rest surface, then hashes and decodes the named poses from a single read of the pose cache |
| `anatomy` | `load_anatomy_field()`: the hash-bound per-face tissue prior (`web/inkmap/public/bodies/anatomy/mhr-soma-v1.anatomy.{json,bin}`), checks the declared 0.1 mm encoding and payload digest, returns SI metres with `prior_only` authority |
| `tracked` | `read_body_pose()` poses visible limb faces from one body observation and looks up their tissue priors at a world point within a caller-supplied distance |
| `lod` | `refine_surface_longest_edge()`, `save_lod_bundle()`, `load_lod_bundle()`: derived conforming Rivara longest-edge LoD within the selected faces with `parent_face`/`parent_bary` point correspondence and linear `pose_vertices` transfer without changing `topology_sha256` |
| `surface_trace` | unfolds a patch around an anchor, checks a design footprint, compiles metric strokes to face/barycentric anchors |
| `contracts` | the v7 placement file: body binding, anchors, embedded art and site/language checks |
| `developable` | the half-skin mount's cone surface (`cad/half-skin-mount-*/design.json`), shared by its CAD build and the simulator fixture |

A v7 language resolution carries the placement's model ID and five digests.
The placement also names the GLB in `body.asset_path`. Resolution and placement
anchors must match numerically, so a resolved face of `1.0` matches placement
face `1`. A file holds up to 100 placements. Each needs its own placement ID,
and multiple placements may share a design ID. Boolean coordinates, oversized
integers, invalid embedded designs and out-of-range site UVs raise a placement
`ContractError`.

The rig loader resolves `TATBOT_REPO` at each call (defaulting to this
checkout) and caches the most recently loaded root. The pose catalog must name
the same rest GLB path and SHA-256 as the placement file. The loader also checks
the catalog's identity digest and declared face count against the reference body.
A posed body owns its world transform. The GLB reader copies packed or interleaved accessors from
their declared view of the BIN chunk and refuses sparse or normalized accessors.
Both index accessors must have one scalar per triangle corner. `_SOMA_VERTEX`
values must be finite integers, and primitive indices must enumerate the corners in order.

The chart places each triangle's third corner from its rest edge lengths.
The anchor frame orients the seed triangle. Each neighbor unfolds onto the
opposite side of its shared edge from the current triangle.
For a footprint that intersects the chart, validation first rejects overlap
with a mesh boundary face, even if the rectangle stops short of the open edge.
It then checks area coverage and checks seam closure where both faces overlap
the rectangle.

Clipping keeps a vertex on a box plane once. A triangle touching the box
along an edge or at a single vertex has zero clipped area. Trace compilation
resamples strokes in the rest-surface chart at a maximum step of
`min(0.9 * max_step_m, 0.00045)` metres. Pose deformation can stretch the
distance between adjacent anchors beyond `max_step_m`. The compiler promotes
half-precision strokes to float32 for submillimetre spacing and integer strokes
to float64 to avoid wraparound. Floating-point strokes at float32 or higher
retain their input precision.

A trace placement takes an integer face, three normalized finite numeric weights
and a finite rotation in radians. Optional `size_mm` gives width and height in
that order. Both dimensions and the trace step must be positive and finite.
Boolean values in a placement's coordinates or dimensions raise
`SurfaceTraceError`. The face, weights and rotation are checked before the
patch cache is read, so a boolean or non-integer face is not served the chart
of the integer it truncates to, and an oversized rotation is still
`SurfaceTraceError` after that anchor has been unfolded.
`Developable.rays` evaluates section coordinates in float64
and `Developable.curvature` accepts array-like offsets alongside `wrap`.

The ten-byte anatomy record stores inward-ray depth in `depth_to_bone_ray_01mm`
and nearest sampled bone distance in `dist_to_bone_3d_01mm`. Both use 0.1 mm units.
On distal arm (`forearm` through `thumb`) and distal leg/foot (`ankle` through
`toes`) faces, a ray beyond twice the nearest distance or a clamped-zero hit
stores 65535 in the ray slot and retains the nearest distance. On thoracic/back
torso faces, a ray hit whose 3D distance from the face's nearest bone sample
exceeds 25% of the opposing-skin thickness (`||p_hit - p_near|| > 0.25 * skin_exit`),
a hit past half the opposing-skin thickness (`ray > 0.50 * skin_exit`), or a
clamped-zero hit uses the same fallback. If the ray has no finite skin exit,
the torso guard falls back to the twice-nearest-distance and clamped-zero tests.
A guarded face sets `mapped` and `low_confidence` and clears both `depth_to_bone_valid`
and `interosseous_gap`. A ray miss sets `interosseous_gap`. The reader exposes
guarded hits through `field.nearest_bone_fallback` and `field.face(i).nearest_bone_fallback`.
Read `dist_to_bone_3d_m` for their local prior.

The 25% cutoff was selected on the registered reference torso. A retained
inward ray can pass beside the closest bone. For example, face 4329 hits the
first rib at 18.8 mm while its nearest bone sample is on the clavicle at
7.8 mm. The sampled point can change with the seed and sample count, which
can change the validity of a borderline ray. Both distances are rest-pose priors.

The anatomy writer encodes missing distances from NaN. It checks distance
arrays and integer backing codes and flags before narrowing them to the wire
format. `dist_to_cutaneous_nerve_01mm` (when `cutaneous_nerve_valid` is set)
stores distance in bits 0–14 (`0.1 mm` units, `0..3276.6 mm`) to authored
surface-anatomy nerve corridors anchored to registered bone landmarks and an
independent per-face `cutaneous_nerve_low_confidence` bit in bit 15 (leaving
bone/registration `low_confidence` untouched); `field.cutaneous_nerves` exposes
the authored-prior provenance, textbook citations, and stated corridor
half-widths (faces inside any corridor's stated tapered half-width set
`cutaneous_nerve_low_confidence`). After any change to `anatomy.py`, rebuild
both the canonical SOMA anatomy bundle and the fine LoD bundle so their builder
source digests and the fine manifest’s `canonical_manifest_sha256` stay in sync.
`uv run --no-project --with numpy --with scipy python scripts/build_body_anatomy.py --check --archive <zip>`
compares the manifest, binary and notice with a fresh build.

Tests: `python/tatbot_surface/tests`, run by `scripts/check surface` (fast
tier, numpy and scipy only) and the `surface` CI suite.

`lod.py` refines the selected canonical faces by longest-edge bisection.
Refinement raises `SurfaceLodError` if a midpoint rounds to an endpoint.
The patch is conforming internally. Its boundary can acquire midpoints along
edges shared with unrefined neighbours. Each fine face stores its canonical
`parent_face` and its three corners’ `parent_bary` weights. An edge or vertex
can belong to several children, so an address round trip preserves the surface
point and can return a different child.

`pose_vertices` takes coordinates in canonical vertex order. It selects the
patch’s `base_vertex_indices`, then evaluates each split using two previously
created vertices. The reader and pose evaluator reject negative, self and
forward split references. Bundles store `<stem>.lod.json`, `<stem>.lod.npz`
(pickle-free), and a ten-byte-per-face `<stem>.anatomy.bin`. The manifest
records the canonical body identity, the SHA-256 of the exact little-endian
float64 base coordinates in patch order, and the SHA-256 of each payload.
The shared browser body digest quantizes in float32 even when a caller supplies
the same GLB positions in float64.

The whole-body sidecar in `python/tatbot_surface/data/anatomy/fine/` refines
all 36,108 canonical triangles together to a maximum rest edge of 8 mm; keeping
it outside `web/inkmap/public/` prevents the browser bundle from shipping unused
offline assets. Its 194,584 triangles share midpoints across site and exclusion
boundaries. The NPZ stores only the topology and split schedule
(`base_vertex_indices`, `split_edges`, `faces`, `parent_face`); the loader
reconstructs exact float64 rest vertices and `parent_bary` weights from the
canonical rest surface while checking split order, uniqueness, winding, parent
coverage, edge length and edge incidence. On an open patch, the exposed fine
edges must match its subdivided canonical perimeter. It raises `SurfaceLodError` for a corrupt compressed member, an unexpected
array, or an edge bound outside the positive finite float64 range. It decodes
the verified mesh bytes in memory and delegates the packed records to the public `load_anatomy_field`
decoder with the child face count.

The offline builder fits BodyParts3D to the same canonical skin and samples
new rays at child centroids along interpolated canonical vertex normals.
Children inherit site and side from their parents. The compact manifest binds
the canonical anatomy manifest, canonical and LoD builder source digests,
source license metadata, per-segment validation thresholds and authored nerve
corridor provenance, omitting bulk digests, polyline coordinates and width-model
parameters already recorded in the canonical manifest. Before dropping corridor
geometry, the builder compares every named corridor and the width model with
the canonical bake. The reader checks the canonical anatomy manifest’s bytes
against `builder.canonical_manifest_sha256` before returning the compact field.
Both builder source hashes cover whole files, so reader-only edits to `lod.py`
also require refreshing the fine manifest. Both the
canonical and fine assets live in the checkout. A wheel installation reads
them from the checkout specified by `TATBOT_REPO`. Attribution accompanies
the asset in `NOTICE`.

```bash
uv run --no-project --python 3.12 --with numpy --with scipy python scripts/build_body_lod.py --fetch
uv run --no-project --python 3.12 --with numpy --with scipy python scripts/build_body_lod.py --check --archive /path/to/isa_BP3D_4.0_obj_99.zip
```

`load_lod_bundle()` reads the committed sidecar. `coarse_to_fine` clips and
normalizes parent input within its floating-point tolerance before searching.
It selects the child with the largest minimum barycentric weight and breaks
ties by child order. On a shared edge or vertex, the canonical point has
several valid child addresses. Placements and episode rows retain canonical
addresses. Inkmap uses the mid surface. Adopting the finer priors in
`BodyBacking` is separate work that needs simulation pin
and planner validation.
