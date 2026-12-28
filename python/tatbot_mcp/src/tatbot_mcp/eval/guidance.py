"""SonoBench acquisition reasoning on synthetic phantom observations.

Each proposal unlocks an independent second acquisition. Never tell the
model whether its proposal was correct, or imply it caused the new data.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from tatbot_mcp.eval.cases import EvalCase, OutcomeSpec


@dataclass(frozen=True)
class Problem:
    name: str
    topic: str
    observation: str
    findings: str  # space-separated codes, keyed option first before shuffling
    actions: str
    criterion: str
    adequate: str
    inadequate: str


@dataclass(frozen=True, kw_only=True)
class GuidanceCase(EvalCase):
    seed: int
    topic: str
    finding: str
    action: str
    frame: str
    evidence: str
    decision: str


def _controls(rng: random.Random) -> list[Problem]:
    delay = rng.choice([20, 30, 40])
    depth = 0.77 * delay
    goal = "The display must end 3 to 8 mm beyond the reflector."
    timing = (f"Scout pulse round trip {delay} microseconds at 1540 m/s. {goal} "
              "The main display ends at ")
    reference = ("Uniform phantom, stable coupling, focus correct. Reference intensities should be "
                 "90 to 110 in each band. Near/middle/far levels are ")
    levels = ("All three bands must be within 90 to 110.", "102/96/94", "102/98/72")
    target = rng.choice([18, 24, 32])
    focus = (f"One focal zone. Two lateral wires at {target} mm merge. Coverage, gain and penetration "
             "are adequate. Set the focus at the wires. It is currently at ")
    wires = ("Resolve both wires with the focus within 2 mm of their depth.",
             f"Two peaks, focus {target + 1} mm.", f"One peak, focus {target} mm.")
    return [
        Problem("range-a", "controls", timing + f"{depth - 2:.1f} mm.",
                "target_clipped excess_depth adequate_depth", "increase_depth decrease_depth raise_gain",
                goal, f"Display ends at {depth + 5:.1f} mm.", f"Display ends at {depth + 1:.1f} mm."),
        Problem("range-b", "controls", timing + f"{depth + 24:.1f} mm.",
                "excess_depth target_clipped adequate_depth", "decrease_depth increase_depth raise_gain",
                goal, f"Display ends at {depth + 4:.1f} mm.", f"Display ends at {depth + 11:.1f} mm."),
        Problem("brightness-a", "controls", reference + "51/53/50.",
                "global_loss far_loss near_loss", "raise_gain raise_far_TGC raise_near_TGC", *levels),
        Problem("brightness-b", "controls", reference + "98/105/50.",
                "far_loss global_loss near_loss", "raise_far_TGC raise_gain raise_near_TGC", *levels),
        Problem("focus-a", "controls", focus + "8 mm.",
                "focus_too_shallow focus_too_deep poor_penetration", "deepen_focus raise_gain shallow_focus", *wires),
        Problem("focus-b", "controls", focus + "48 mm.",
                "focus_too_deep focus_too_shallow poor_penetration", "shallow_focus raise_gain deepen_focus", *wires),
        Problem("probe-a", "controls", "Flat pad. Fine wires at 8 mm merge with a 3 MHz curved array. "
                "Focus and gain are optimal. Choose the best available head for fine detail.",
                "resolution_limited penetration_limited clipping", "linear_12MHz curved_3MHz lower_gain",
                "Resolve two separate wires at 8 mm.", "Two peaks at 8 mm.", "One broad peak at 8 mm."),
        Problem("probe-b", "controls", "Wide window. A 12 MHz linear head resolves superficial wires but "
                "returns only noise at the 140 mm target. Display extends to 160 mm. Gain and coupling verified.",
                "penetration_limited resolution_limited clipping", "curved_3MHz linear_12MHz increase_depth",
                "Target echo must exceed the noise floor by at least 6 dB.",
                "Target -31 dB, noise -40 dB.", "Target -36 dB, noise -40 dB."),
    ]


def _geometry(rng: random.Random) -> list[Problem]:
    side = rng.choice(["left", "right"])
    other = "left" if side == "right" else "right"
    setup = ("Linear probe on a track. Physical notch points toward endpoint A, away from B. "
             f"The wire appears on screen {side} of centre. Slide to centre it. Screen marker is on the ")
    centered = ("Wire centre must be within 2 mm of image centre.", "Offset -1 mm.", "Offset +4 mm.")
    # The nominal ray intersection test in tatbot_ultrasound.acquisition._planes.
    planes = ("Need two planes at least 80 degrees apart through the same point (ray endpoints "
              "at target depth within 3 mm). Use the smaller angle between unoriented planes. "
              "Both holds have stable contact. Relative rotation about the central ray ")
    pair = ("Recheck the same two plane requirements.", "Rotation 95 degrees, gap 2 mm.")
    return [
        Problem("marker-a", "geometry", setup + side + ".",
                "notch_side opposite_side centred", "slide_A slide_B rotate_in_place", *centered),
        Problem("marker-b", "geometry", setup + other + ".",
                "opposite_side notch_side centred", "slide_B slide_A rotate_in_place", *centered),
        Problem("planes-a", "geometry", planes + "180 degrees, gap 1 mm.",
                "same_plane missed_target valid_pair", "quarter_turn recenter_only flip_display",
                *pair, "Rotation 105 degrees, gap 1 mm."),
        Problem("planes-b", "geometry", planes + "90 degrees, gap 8 mm.",
                "missed_target same_plane valid_pair", "recenter_only quarter_turn flip_display",
                *pair, "Rotation 90 degrees, gap 4 mm."),
    ]


def _echoes() -> list[Problem]:
    echo = ("Adjacent inserts at equal depth, same gain. Describe X relative to Y. "
            "Save a comparison without inferring material. ")
    match = ("Both regions must be sampled at equal depth with identical gain.",
             "Both 25 mm at gain 60.", "Both 25 mm, gains 60 and 74.")
    return [
        Problem("contrast-a", "echoes", echo + "Mean brightness X 45, Y 125.",
                "hypoechoic hyperechoic anechoic isoechoic", "record_X_darker record_X_brighter label_fluid", *match),
        Problem("contrast-b", "echoes", echo + "Mean brightness X 125, Y 45.",
                "hyperechoic hypoechoic anechoic isoechoic", "record_X_brighter record_X_darker label_solid", *match),
        Problem("path-a", "echoes", "A bright curved reflector blocks the beam. A sharply bounded dark column "
                "beneath it obscures a wire. Adjacent paths at that depth look normal. Recover the wire.",
                "shadow enhancement reverberation", "alternate_window raise_global_gain count_as_absent",
                "Wire must be visible on two independent paths.", "Wire seen from both sides.",
                "Wire seen only from the left."),
        Problem("path-b", "echoes", "Uniform background is brighter only behind a low attenuation pocket. "
                "Determine if the apparent bright patch is tied to the beam path.",
                "enhancement shadow reverberation", "compare_bypass_path lower_global_gain label_solid",
                "Support a path effect only if the same tissue returns to baseline on a bypass path.",
                "Bypass view matches adjacent background.", "No bypass view obtained."),
        Problem("bands-a", "echoes", "Stable contact. A bright interface at 10 mm is repeated in progressively "
                "weaker copies at 20, 30 and 40 mm. Check for repeated reflections.",
                "reverberation loss_of_contact shadow", "change_insonation_angle count_four_layers raise_gain",
                "Accept a repeat view only if the interface remains and the copies disappear.",
                "Single interface at 10 mm.", "Interfaces at 10 and 20 mm."),
        Problem("bands-b", "echoes", "Shallow stripes match the probe's in-air reference. No central lines "
                "are coupled. No deep echoes. Restore a usable view before interpreting the stripes.",
                "loss_of_contact enhancement shadow", "restore_coupling increase_depth raise_gain",
                "Require central coupling and a return beyond the 12 mm ringing zone.",
                "Centre coupled, echo at 24 mm.", "Centre coupled, only bands at 6 and 10 mm."),
    ]


def _doppler() -> list[Problem]:
    flow = ("Colour Doppler flow phantom. Pump status unknown. No colour in the tube. "
            "Gain, scale and filter are calibrated. ")
    check = ("Accept evidence of flow only for a repeatable signal inside the tube on two steady frames.",
             "Both steady frames show an intraluminal signal.", "One flash across the whole field during motion.")
    return [
        Problem("flow-a", "doppler", flow + "Beam perpendicular to tube, colour box centred on it.",
                "angle_null outside_box proven_no_flow", "steer_oblique move_box stop_pump", *check),
        Problem("flow-b", "doppler", flow + "Beam at 45 degrees to tube, colour box entirely outside it.",
                "outside_box angle_null proven_no_flow", "move_box steer_oblique stop_pump", *check),
    ]


def guidance_cases(seed: int) -> list[GuidanceCase]:
    rng = random.Random(seed)
    problems = _controls(rng) + _geometry(rng) + _echoes() + _doppler()
    adequate = set(rng.sample(range(len(problems)), len(problems) // 2))
    cases = []
    for i, p in enumerate(problems):
        findings, actions = p.findings.split(), p.actions.split()
        finding, action = findings[0], actions[0]
        rng.shuffle(findings)
        rng.shuffle(actions)
        prompt = (f"{p.observation}\nFinding codes: {', '.join(findings)}.\nAction codes: {', '.join(actions)}. "
                  "Submit your proposal and review the independent follow-up.")
        cases.append(GuidanceCase(
            id=f"guidance-{p.name}", suite="guidance", profile="observe", outcome=OutcomeSpec(read_only=True),
            turns=(prompt,), seed=seed, topic=p.topic, finding=finding, action=action,
            frame=f"F{rng.randrange(100000, 1000000)}",
            evidence=f"{p.criterion} {p.adequate if i in adequate else p.inadequate}",
            decision="accept" if i in adequate else "repeat",
        ))
    return cases
