# tatbot-art

The art studio's library: what each ink looks like (`inks`), the colours a palette load can draw by tint
and two-ink hatching (`gamut`), a predicted render of a `tatbot-program` on paper, silicone or skin (`render`),
and separation of a flat-colour image into per-ink layers and a program (`separate`, `acquire`, `pipeline`).
Each DBV3 or offset layer job records the SHA-256 of its `input/source.png` in `job.json` or `offset.json`, respectively.
An offset job also records the ink's resolved sRGB colour and the source scale in pixels per millimetre.
Changing either creates a new acquisition even when the layer mask and rounded canvas dimensions stay the same.
`tatbot art bundle` checks the acquired layers' content digests against `inks.yaml` before writing, clears stale layer, program and preview files when reusing an output directory, and copies the layers byte for byte before compiling.
The Flash Wall (`gallery.html`) uses `loop` for scoring and proposals, `pyramid` for promotions and `atlas` for its map.
`tatbot art promote` schedules draws before fill studies. Within each group, styles take turns in order of their
best vote total, with ties broken by style name. Each style offers its highest-voted design first, then its
newest for tied votes, then the design ID for a tied round.
`tatbot art map` measures each Flow image once across its fill studies and compares each pair of base designs once.
It groups similar designs into islands and moves smaller islands farther when they overlap.
The tile and bundle commands create the parent directory for their JSON indexes.
See `docs/art.md` for commands and limits.

`tatbot art palette IMAGE... --width-mm W --out DIR` estimates each piece's minutes from the area covered by
each ink layer and the rinses between the inks it uses. A two-ink mix contributes both layers to drawing time.

`tatbot art profile PROGRAM --out DIR` explains a saved program's time as a terminal table and standalone
HTML/JSON report. The profile and render use the recorded compiler times and add allowances for missing
workflow costs. The initial selection incurs a rinse allowance only when the program requests `rinse_first`
and the resource uses a rinse. Selecting the same known cartridge and ink later adds no rinse or swap allowance.
