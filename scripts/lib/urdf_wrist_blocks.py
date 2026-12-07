"""Generated wrist-fiducial blocks in the arm URDF, as text: stdlib only.

The xArm target sits in urdf/xarm7.urdf between marker comments.
export_wrist_tags.py renders a block from a layout and splices it into the
URDF, leaving the rest byte for byte, and gen_arm_urdf.py carries the blocks
over when it regenerates its URDF. Both use these helpers.
"""
from __future__ import annotations

DEFAULT_TARGET = "xarm_cube"
BEGIN_PREFIX = "  <!-- BEGIN GENERATED WRIST FIDUCIALS"
END_MARKER = "  <!-- END GENERATED WRIST FIDUCIALS -->"


def block_begin(target: str) -> str:
    return f"{BEGIN_PREFIX} target={target}"


def find_urdf_block(text: str, target: str) -> tuple[int, int] | None:
    """Span of this target's generated block, or None when it was never generated."""
    marker = block_begin(target) + " layout_sha256="
    search = 0
    while (begin := text.find(BEGIN_PREFIX, search)) >= 0:
        head = text[begin:text.find("\n", begin)]
        if head.startswith(marker):
            end = text.find(END_MARKER, begin)
            if end < 0:
                raise ValueError("URDF generated wrist block has no end marker")
            end += len(END_MARKER)
            if end < len(text) and text[end] == "\n":
                end += 1
            return begin, end
        search = begin + len(BEGIN_PREFIX)
    return None


def replace_urdf_block(text: str, block: str, target: str = DEFAULT_TARGET) -> str:
    span = find_urdf_block(text, target)
    if span is not None:
        begin, end = span
        return text[:begin] + block + text[end:]
    end = text.rfind("</robot>")   # a target's first block closes the robot
    if end < 0:
        raise ValueError(f"URDF has no </robot> to close with the {target} target's block")
    return text[:end] + block + text[end:]


def urdf_blocks(text: str) -> str:
    """Every generated block in a URDF's text, in order, each with its closing newline."""
    blocks, at = [], 0
    while (begin := text.find(BEGIN_PREFIX, at)) >= 0:
        end = text.find(END_MARKER, begin)
        if end < 0:
            raise ValueError("URDF generated wrist block has no end marker")
        at = end + len(END_MARKER) + 1
        blocks.append(text[begin:at])
    return "".join(blocks)
