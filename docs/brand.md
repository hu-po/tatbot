# Brand and visual system

Tatbot uses one dual-polarity visual system across `tatbot.ai`, browser apps
(`inkmap`, `kiosk`, and scan reports), documentation, and printed reports.
Machine-readable tokens live in `config/brand.json` and `web/shared/palette.ts`.

## Mark and wordmark

- **Mark:** the 7-circle Seed of Life in a `36x36` viewBox (center circle at
  `(18, 18)` with radius `6`, surrounded by six tangent circles of radius `6`).
- **Wordmark:** lowercase **`tatbot`** set in Manrope Bold (`700`), tracking
  `-0.03em`. Prose references use capitalized **Tatbot**.
- **Lockups:**
  - Dark surfaces (`docs/logos/dark.svg`): unboxed `#c7b4fb` Seed of Life
    (`stroke-width="1.65"`) beside `#f4f2ec` lowercase `tatbot`.
  - Light surfaces (`docs/logos/light.svg`): unboxed `#6534c7` Seed of Life
    (`stroke-width="1.65"`) beside `#191626` lowercase `tatbot`.
  - App icon and favicon (`docs/logos/favicon.svg`, `mark.svg`): `#0c1016`
    rounded square (`rx="8"`) with `#c7b4fb` Seed of Life (`stroke-width="1.2"`).

## Color palette

Two linked polarities share the same purple-and-teal DNA:

### Dark digital (Mineral Slate)

Used by `tatbot.ai`, the operator kiosk, Inkmap, HTML scan reports, and dark-mode docs.

| Token | Hex / Value | Role |
| --- | --- | --- |
| `deep` | `#080b10` | Footers, 3D viewport wells |
| `bg` | `#0c1016` | Page ground |
| `surface` | `#141a23` | Cards, panels, topbars |
| `surfaceElevated` | `#1c2431` | Raised controls, active pills, inputs |
| `line` / `lineStrong` | `rgba(226, 234, 248, 0.09)` / `0.17` | Hairline borders |
| `ink` | `#f4f2ec` | Primary headings and UI labels |
| `reading` | `#dfe3ec` | Long-form body prose |
| `muted` / `dim` | `#97a1b2` / `#6f7a8b` | Secondary metadata and disabled text |
| `accent` / `accentHover` | `#c7b4fb` / `#ddd1fd` | Primary brand lavender, actions, links |
| `accentInk` | `#0e1118` | Text on lavender fills |
| `secondary` / `secondaryHover` | `#58d5c9` / `#a6e8e1` | Clinical mint-teal, live/ok indicators |
| `warn` / `warnHi` | `#f59e0b` / `#fcd98a` | Advisory warning and hold states |
| `err` / `errHi` | `#ef4444` / `#f39a9a` | Stop, error, and fault states |

### Light print and documents (Print Paper)

Used by PDF ultrasound reports, investor documents, decks, and light-mode docs.

| Token | Hex | Role |
| --- | --- | --- |
| `paper` | `#ffffff` | Sheet ground |
| `tint` | `#f3f0fc` | Callout boxes and light lavender fills |
| `darkBand` | `#0c1016` | Dark cover bands, footers, and divider slides |
| `line` / `lineStrong` | `#ded6ed` / `#c6b3e5` | Rules and table borders |
| `ink` / `muted` | `#191626` / `#554f66` | Primary and secondary ink |
| `accent` / `accentHover` | `#6534c7` / `#5126a8` | High-contrast print purple |
| `secondary` | `#14847c` | High-contrast clinical teal |
| `warn` / `warnTint` | `#b45309` / `#fef3c7` | Caution labels and callout fills |
| `err` / `errTint` | `#dc2626` / `#fee2e2` | Error states |

Avoid uncoordinated blue or cyan UI accents (`#5b7cff`, `#61e8ff`, `#22d3ee`)
and retired stencil-purple `#7653ba`. Clinical and anatomical color coding
(bone amber, arterial/venous Doppler, and 3D tissue backing maps) remains
explicit where domain conventions require it.

## Typography

Self-hosted SIL OFL 1.1 fonts live in `web/shared/fonts/`:

- **Display, headings, wordmark:** `Manrope` (weights 400 to 700, tight negative tracking).
- **Body and UI:** `Inter` (weights 400 to 700).
- **Technical labels, code, telemetry, tables:** `IBM Plex Mono` (weights 400 and 700).

## Editorial artwork and charts

- **Web charts and diagrams:** render directly on Mineral Slate (`#141a23` panel,
  `#0c1016` plot well) using `#f4f2ec` labels, `#c7b4fb` primary series,
  `#58d5c9` secondary series, `#f59e0b` tertiary or caution marks, and `#ef4444`
  fault or reference dots.
- **Editorial illustrations:** flat-shaded technical and anatomical ink linework
  on `#0c1016` (16:9 covers) or `#141a23` (card thumbnails), using `#f4f2ec`
  outlines, slate fills (`#141a23`, `#1c2431`), and restrained `#c7b4fb` and
  `#58d5c9` accents.
