---
summary: Tracker catalog, context profiles, reading records, and how a drawing follows the skin
tags: [tracking, vision, ros, filters]
updated: 2026-12-30
audience: [dev, contributor]
---

# Tracking

Tatbot separates **what** a tracking method measures from **when** it may steer the arm. Each tracker is cataloged with its measured error per context and given a mode (`off`, `shadow` or `fused`) by context-matched profiles. The replay tools write every method's readings in one schema, so they are scored alike.

A drawing follows the skin with its own reader of stickers and wrist depth ([below](#how-a-drawing-follows-the-skin)). It reads neither the catalog nor the profiles.

## Catalog and evidence rules

`config/trackers.yaml` lists every tracking method (`constellation`, `wrist_tags`, `overhead_tags`, `skin_dense`, `tattoo_ink_dense`, `skin_sift`, `body_pose`, `head_pose`), what it measures (`print_pose`, `print_motion`, `skin_motion`, `limb_pose`), its reference frame, its failure modes (`wrong_when`) and gates, and the contexts where its error was measured (`measured_on`).

Each `measured_on` entry names an `evidence` kind:

- `rig`: measured in live sessions on the arm.
- `replay`: measured on recorded rig frames.
- `sim`: measured in the simulator only.

`scripts/lib/tracker_catalogue.py` `Tracker.sigma_m` returns `None` when that context was never measured, when the method records a median and no sigma, or when the reading's count is under the count the number holds from. It does not raise. On the physical rig, resolving a profile refuses to fuse a tracker with no measurement for that exact context, or whose evidence there is only `sim`. A tracker whose catalog status is already `fused` may still fuse when one admissible measurement shares the surface and one shares the contact; admissible evidence excludes `sim` unless the profiles were loaded for the simulator (`simulator=True`), which is also what lets `sim` evidence authorize `fused`.

## Context profiles and modes

`config/tracking-profiles.yaml` maps a run's context (`surface`, `site`, `stencil`, `tool`, `contact`) to per-tracker modes using first-match ordered rules:

- `off`: not used.
- `shadow`: read to be scored, never to steer.
- `fused`: measured well enough in this context to steer.

The profiles are the record of what has been shown to work where. `tatbot track status` resolves them; no program that moves the arm does.

Inspect the active workspace's resolved context, profile rule, modes, and evidence provenance with:

```bash
tatbot track status
tatbot track status --json
```

## Reading record (`tatbot.track-reading/1`)

The replay tools write `readings.jsonl` in the `tatbot.track-reading/1` schema (`config/schemas.json`, `scripts/lib/track_reading.py`). Each row records the timestamp, tracker name, active mode, measurement and reference kind, value, stated uncertainty (`sigma_m`, `sigma_rad`), feature count, and context.

## How a drawing follows the skin

`ros/tatbot_session/native/follow.cpp` compares every reading with the page's own set-up, never with the reading before it. Each one is a row of the run's `track.jsonl`: `sheet_moved_m` is how far the sheet under the pen went since the set-up as that picture has it, `stickers` are the ones that say so, and `overhead` and `wrist` are what each camera says by itself.

- **Before a stroke** the arm hovers and takes one wrist picture. A sheet that slid, rose or turned past the pace's limits is set up again. Under them the stroke moves along in the page's plane, which on a slope is not the design's flat print, and rides as high as the skin stands. What the depth keys raised the pen by is taken off how high the skin reads there, as in the stroke. On every leg of the way there the skin is watched too, also on one over the top of a limb or after a dip: the way ends when skin that no stroke may be drawn on has come up to 5 mm under the pen, or under where the way ends. Two pictures from above that see it risen end the wait for a wrist picture.
- **In a stroke** every picture is judged as it comes: the wrist camera's, five a second, and one from above when the last wrist picture that said anything is 0.5 s old, which a healthy camera's hardly ever is. The stroke ends when the sheet moved away from where that stroke was planned, when the skin leaves its fit, or when neither stickers nor skin are seen for 1.3 s (for 3.7 s in a program of markers alone). That is time, not a number of pictures: a wrist camera may send one in two seconds. It also ends when the tip is deeper in the skin than `safety.max_depth_below_surface_m` allows: that counts the skin as it stands now and how far the depth keys took the pen down.
- **One picture is enough to take the pen up**, and it leaves skin that came up without the slow first 3 mm of other lifts. One picture alone can be wrong, so with the pen up new ones are asked. When they show the sheet and the skin where they were, the line goes on where it ended. When they do not, or it happens a second time at one place, the page is set up again. A needle's limit on the skin is 2.5 mm; over 41 minutes of real drawings no single picture from above was more than 1.7 mm off at the pen. On the steep side of a forearm, where it saw two stickers, it was up to 5.1 mm off and one picture in three was past that limit: there a needle would come up for nothing whenever a wrist picture is missing, which it was about once an hour.
- **A wrist camera that sends nothing** is not a picture that shows nothing. When its newest picture is 2.5 s old the pen comes up, at every pace: in a night of ten hours the one that steers a stroke never let it get older than 1.7 s. The pen waits off the skin, the overhead camera watching. The line goes on by itself when pictures are back. After 30 s the arm moves out of the way, and after a minute more without a picture a person is asked.
- **When the two cameras contradict each other**, each sure of its own stickers, nobody peeled a sticker. Where the tool leans, the wrist camera reads a sheet that lies still up to 8 mm away. So while the overhead camera sees two stickers or more within 2 mm of where they lay at the set-up, the sheet lies still. Over the skin the program then takes the wrist camera's reading off as that camera's own error, and in the stroke it judges what changes from there. From then on a smaller change moves the next stroke only when the overhead camera, by its pictures of the last five seconds, has its stickers nearer to there than to where they lay, or has not seen two of them. A wrist camera with no error taken off is followed at once. How high the skin stands under the pen is still read from the wrist camera's depth. When the overhead sees the stickers elsewhere and the wrist camera does not agree, the pen comes up and both are asked again. If they still disagree, the log says what each one sees, and the page is set up again. In a stroke that the wrist camera sees go another way than the overhead, nothing is learnt for the next one: the pen comes up in between and both are asked.
- **A sticker came loose** when it lies elsewhere than the others say in two pictures. One that the overhead camera still sees where it lay at the set-up did not.
- **The wrist cameras alone** can be millimetres off, so for 10 s after the overhead last saw two stickers they stop a stroke only for a jump: more than the limit within 1.25 s. After that their word counts alone.
- **How high the skin stands** is said by whoever sees it: the wrist camera's depth, else the stickers in its picture, else the overhead. The stickers take the whole fitted curve along: a limb pushed sideways brings its crown under the pen, and a sheet that leans stands higher at one end of a stroke. The same limit holds for all three, and the pen is lifted off the height last seen before it goes anywhere sideways: 20 mm over skin that came up, because it may go on rising. The overhead is asked again after each lift.
- **A drift** is followed by the filter in `native/drift.hpp`: the sheet's slide and turn, and how the arm's own error leans over the page. A single reading that jumps is doubted until others agree.
- **For a new set-up** the arm clears the view and waits until pictures agree that the sheet lies still. When no way out is clear it says why and waits 20 mm over the skin. There, and while a way is planned, the skin is watched as on the way to a stroke, and the pen goes up before it. Nothing measured before the move is used again.
- **When the overhead camera itself was moved**, no page is placed by it: a person is asked to register it again, or to go on with it as it stands. Then the wrist cameras have to read the sheet's stickers before the pen goes down, and the camera only says whether the sheet still lies where it saw it at the set-up.

## Two readers of one sticker

The overhead camera's stickers are read twice. The tag detector finds a flat square's corners. The curved-sticker model (`scripts/vision/curved_overhead.py`; its weights and training code are not public) also reads a sticker bent round a limb or turned away. It takes about a tenth of a second a sticker, so it runs on a thread of its own and its readings follow a turn or two behind, each stamped with its own picture's time and carried for 1.5 s at most.

The session merges the two in every reading from above. `page.track.curved_weight` (`ros/tatbot_bringup/config/stack.yaml`) is the model's weight against the detector's: 1 weighs them alike, 0 leaves the model's out. Below 1, a sticker the model alone read adds to where the sheet is, but does not count as one the overhead holds in a stroke. A page set-up, and whether the sheet moved or lies still while it is set up, counts a sticker either one read, since the wrist cameras then look at each from close by. The model also reports each sticker's bend, which is on the bus and which the session does not use.

The model file is not in the repository. Install it on the overhead camera's node at `~/.local/share/tatbot/models/curved-sticker-v3/curved_sticker.onnx`; `config/pose-models/curved-sticker-v3.json` holds its sha256, and other bytes are refused. Without it the detector goes on alone.

## Replay scoring

`tatbot track replay` (`scripts/vision/track_replay.py`) runs dense and feature matchers over wrist frames in a run copy's `track/` folder, and emits `tatbot.track-reading/1` rows and a scoreboard. The session stores no wrist frames, so a run it made has none to replay.

See [Vision](vision.md) for camera ingestion, synchronization, calibration, and coordinate conventions, and [Fiducials](fiducials.md) for marker families and inventory.
