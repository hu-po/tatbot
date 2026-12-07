---
summary: InkLang tattoo-placement language and body-surface grounding
tags: [inklang, inkmap, placement, schema]
updated: 2026-11-23
audience: [artist, dev, contributor]
---

# InkLang

InkLang is Tatbot's system for turning a human description of a tattoo-site
placement into an actual location on Tatbot's fixed MHR-through-SOMA body. The
location is a face index plus barycentric coordinates on its canonical
rest surface; a surface digest identifies exactly which geometry those
coordinates mean.

InkLang is placement-only. Motif, visual style, color, SVG generation, body
pose, world and robot transforms, reachability, inverse kinematics, contact,
and robot motion belong to other contracts. There is no body selector;
identity variation is an explicit `BodyIdentity/1`, never inferred from
anatomy words.

```text
placement description
        |
        v
body-independent intent -- needs_choice / rejected
        |
        | + fixed model/identity digests and versioned region atlas
        v
rest-surface resolution = face + barycentric coordinates
        |
        +--> Inkmap preview / manual adjustment
        +--> PlacementFile v7 (pose is downstream)
```

## Examples

| Kind | Input or action | Result |
| --- | --- | --- |
| plain | `on the left forearm` | one default anchor inside `forearm:left` |
| refined | `left upper inner forearm` | one anchor inside the requested level and aspect partition |
| relative | `two inches below the left collarbone` | a bounded two-inch surface walk from the collarbone anchor |
| ambiguous | `forearm` | `needs_choice` with left and right candidates; nothing is placed yet |
| rejected | `on the left sternum` | `INKLANG_INVALID_LATERALITY`; the midline site cannot be left-sided |
| reverse | manually click a labeled face | an actual leaf site, region UV, and canonical placement phrase for that anchor |

The older full tattoo sentence remains compatible, for example “a fine line
octopus on the left knee ditch.” Only its placement clause is InkLang. The
motif and style fields are handled by the surrounding legacy full-sentence
adapter (`parseSentence` in `web/inkmap/src/core/lang.ts`, which returns that
file's own `TattooProgram` record, not the `TattooProgram/1` artwork contract)
and may feed Inkgen; they never change how the location is grounded.
The adapter uses the rightmost placement marker. In “a skull on the throne on
the left forearm,” the motif is “skull on the throne.”

On a fresh checkout, run `npm ci --prefix web/inkmap` from the repository root
to install the resolver's dependencies. Then resolve a description offline.

```bash
scripts/tatbot inkmap resolve \
  --prompt "left upper inner forearm"
```

The default `interactive` policy returns JSON without prompting. It resolves
an unambiguous site and returns `needs_choice` with candidates when a side,
zone member, or `beside` direction needs a choice. For a deterministic choice
with `--prompt`, pass `--policy seeded-v1 --seed N`. Unknown or impossible
descriptions return `rejected`.

For a batch, use `--input FILE` or pipe JSON to `--input -`. Put the policy
and seed in each request that needs a deterministic choice. Results come
back in input order. For example, this prints `needs_choice` then `resolved`.

```sh
printf '%s\n' '[{"prompt":"forearm"},{"prompt":"forearm","policy":"seeded-v1","seed":7}]' |
  scripts/tatbot inkmap resolve --input - | jq -r '.[].status'
```

## Intent, atlas, and resolution

A successful path records three independently versioned contracts:

- The **intent** preserves the exact input in `description`, its normalized
  `canonical_phrase`, the structured site/laterality/aspect/level/relation,
  and any ambiguities, unknown terms, or parse issues.
- The **region atlas** binds InkLang vocabulary to the fixed model-spec,
  identity, topology, rest-surface, and browser-asset digests. It contains
  every face label, per-region chart, and reviewed default anchor.
- The **resolution** records resolver name/version/policy, body and surface,
  the concrete `anchor.face` and three barycentric weights, actual leaf site
  and `region_uv`, any explicit `choice`, and — for a relative placement — the
  `relative` walk record. An unresolved result carries candidates or named
  issues instead of an invented anchor.

`actual.site_id` and `actual.laterality` describe where the anchor landed.
`actual.canonical_phrase` can name a chosen side or leaf site, but a seeded
choice of either direction for “beside the sternum” gives the same phrase.
To preserve the exact point, save the resolution with its `body` and `anchor`.
`intent.description` keeps the original wording and `intent.canonical_phrase`
its normalized form.

Versions have separate meanings:

- InkLang lexicon 0.4 defines 59 stable leaf sites plus 9 zones, aliases,
  laterality, 6 aspects, 3 levels, and 6 relative relation kinds.
- intent schema 1 describes body-independent meaning.
- atlas schema 2 describes the sole SOMA-specific grounding dataset.
- resolver version 3 grounds arm sites against the registered hand and shoulder
  landmarks. Resolution schema 2 carries the optional `relative` walk record.
- PlacementFile version 7 stores all model, identity, topology, and
  rest-surface bindings with canonical rest-surface anchors;
  pose does not belong in a PlacementFile.

Changing a body mesh, vocabulary, atlas representation, resolver algorithm,
or placement format is therefore a different change and must not be hidden
under another component's version.

## The arm

The rest surface is a T-pose with the palms down, so an arm lies along x and its
words cannot be read from the body's frame. Grounding takes them from the limb,
as a person holding that arm at their side would mean them:

- **Inner and outer** lie round the limb. The upper arm's outer side faces +z, and
  so does the forearm's back, the side a palm-down hand shows. Inner is -z. Legs
  keep the body's rule: outer faces away from the midline. `bicep` and `tricep`
  meet along the outer line, so the outer arm is the outer bicep in front of it and
  the outer tricep behind.
- **Upper and lower** follow a region's chart, whose `u` runs proximal to distal:
  down the body, and out along an arm.
- **Above and below** walk along the limb, toward the shoulder and the wrist.
- **Up on the skin** (`AtlasIndex.upAt`) is the body's up, and on an arm toward the
  shoulder. The two blend over the shoulder.

`arm` is a zone of the bicep, tricep and forearm, so `left arm` asks which. A side
can sit inside a compound, as in `the back of the left arm`.

## Relative placement

The resolver starts at the anchor for the reference site, including any
requested aspect or level. It measures shortest paths across adjacent,
eligible labeled faces by summing the distances between their centroids.
For a directional offset, it considers endpoints within a band around the
requested path length that lie in the requested direction from the anchor.
It weighs distance error, sideways displacement and shortfall along that
direction. If no endpoint qualifies, it returns `INKLANG_OFFSET_OUT_OF_BOUNDS`.
For an interactive request such as `beside the sternum`, the left and right
choices follow the person's own left (+x) and right (−x) in the rest pose.
Naming the center explicitly, as in `beside the center chest`, also offers both directions.

For `between`, the resolver picks the face on the shortest path nearest its
halfway distance. The result records `requested_m` as `null` and `achieved_m`
as the distance from the first anchor to that face.

When both endpoints need a side, the intent lists the four ordered side pairs
under `laterality`. For example, `left:right` means the first site is on the
left and the second is on the right. The interactive labels name both endpoints,
including when two pairs reach the same face.

To inspect the two-inch example on the current atlas, use `jq` to select the
resolver's `relative` record.

```sh
scripts/tatbot inkmap resolve --prompt "two inches below the left collarbone" | jq -e '.relative'
```

`reference_face` is the left collarbone face where the walk starts. The
resolution's `anchor.face` is where it ends. Compare `requested_m` (0.0508 m)
with `achieved_m` to see how far the walk went on this mesh.

`achieved_m` is surface path length, not straight-line distance, so it exceeds
the chord between the two anchors wherever the body curves. The walk cannot
land between faces, so its accuracy is bounded by the mesh: across every leaf
site, all five directional kinds, and offsets from 1 cm to 30 cm on the fixed
MHR-through-SOMA body, `|achieved_m - requested_m|` stays within twice the
atlas's longest centroid-to-centroid step (`AtlasIndex.surfaceStepLimit()`). A
requested offset near or below that step is therefore satisfied only coarsely
— check `achieved_m` and the atlas's reported step limit rather than assuming
the request was met exactly.

## Anchor precision

An anchor is a face index plus barycentric weights, but the resolver only ever
places anchors at the face centroid, `[1/3, 1/3, 1/3]`. Placement precision
from a description is therefore quantized to one face. Interior barycentric
weights are reserved for manual placement in Inkmap, where a person positions
the design directly. A consumer must accept any valid barycentric triple, and
must not assume a resolved anchor is finer than its face.

## Responsibilities

| Component | Owns | Does not own |
| --- | --- | --- |
| InkLang | placement parsing, normalization, grounding, reverse description, and semantic validation | artwork, pose, robot transforms, reach, or motion |
| Inkmap | browser preview/editor, ambiguity confirmation, manual placement, and PlacementFile authoring | another grammar or resolver |
| Inkgen | motif/style prompt to a source image for DBV3 acquisition | body location |
| PlacementFile | design plus canonical rest-surface anchor and provenance | pose or executable behavior |

Every consumer invokes the same TypeScript resolver and consumes its complete
JSON; there is no Python grammar or competing semantic face chooser. A
downstream sampling policy may filter canonically resolved region-UV
candidates for a pose, but it cannot redefine the requested site.

## Vocabulary and extension rules

The vocabulary source is
[`config/inkmap/sites.json`](../config/inkmap/sites.json). Site identifiers are
stable machine keys, cross-referenced to the Foundational Model of Anatomy
(FMA 5.1.0, Structural Informatics Group, University of Washington, CC BY 4.0)
and Uberon (CC BY 3.0) where a body/surface/skin region class exists (omitted
where an ontology only models an underlying bone, muscle, tendon, or joint). Add
colloquial or clinical wording as an alias when
meaning is unchanged; add a leaf only when it represents a distinct commercial
placement, and bump the lexicon version when the accepted meaning changes.
Aspects and levels refine an existing leaf instead of multiplying near-duplicate
site ids. A zone is explicitly non-unique and therefore resolves to candidates
or a named deterministic policy.

Every vocabulary or geometry change must regenerate the normative corpus and
the SOMA atlas, pass exhaustive containment and determinism checks, and receive a
visual anchor review. The checked-in
[`config/inkmap/examples/inklang/corpus-v1.json`](../config/inkmap/examples/inklang/corpus-v1.json) contains
168 cases covering the fixed body and all grounding axes. Structured issue meanings are in
[`config/inkmap/inklang-errors.json`](../config/inkmap/inklang-errors.json).

## Schemas, implementation, and checks

- [`config/inkmap/inklang-intent.schema.json`](../config/inkmap/inklang-intent.schema.json)
- [`config/inkmap/region-atlas.schema.json`](../config/inkmap/region-atlas.schema.json)
- [`config/inkmap/inklang-resolution.schema.json`](../config/inkmap/inklang-resolution.schema.json)
- reference core: `web/inkmap/src/core/inklang/`
- legacy full-sentence adapter: `web/inkmap/src/core/lang.ts`
- offline CLI: `web/inkmap/tools/resolve.ts`
- generated atlases: `web/inkmap/public/bodies/*.regions.json`

```bash
npm --prefix web/inkmap run check
uvx pytest -q scripts/tests/test_inklang.py
```

InkLang and Inkmap are design tools. A valid resolution does not
demonstrate physical reachability or model deformable tissue; the drawing stack
measures the surface it draws on.
