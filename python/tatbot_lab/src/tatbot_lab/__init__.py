"""The lab: studies of what the rig can tattoo, run as trials in cells and read with the rig's own cameras.

Records are tatbot_contracts.lab's; everything else is numpy, PyYAML and, for reading frames, OpenCV and SciPy. Only
`capture` and `run` touch the rig (through `tatbot ros views` and `tatbot ros draw`); the rest is offline. See
docs/lab.md.
"""
