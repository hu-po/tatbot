---
summary: Public Tatbot developer and artist documentation
tags: [index, public]
updated: 2026-12-28
audience: [dev, artist, contributor]
---

# Tatbot

![Cross-section of skin under a tattoo needle and an ultrasound probe](images/banner.jpg)

Tatbot builds robot arms that work on human skin: ultrasound, tattooing and
drawing. These pages document the software: the ROS 2 stack that moves the arm,
the cameras that track the skin, and the tools that turn artwork into robot paths.

```{list-table}
:widths: 1 1 1
:width: 100%
:header-rows: 0

* - [![A robot arm scanning a human neck with ultrasound](images/ultrasound.webp)](https://tatbot.ai/robotic-ultrasound/)
  - [![A robot arm tattooing a tiger on a forearm](images/tattooing.webp)](https://tatbot.ai/tattoo-robot/)
  - [![A robot arm drawing on a forearm with UV markers, then the drawing glowing in the dark](images/drawing.webp)](https://tatbot.ai/robot-drawing-on-skin/)
* - [Ultrasound](https://tatbot.ai/robotic-ultrasound/)
  - [Tattooing](https://tatbot.ai/tattoo-robot/)
  - [Drawing](https://tatbot.ai/robot-drawing-on-skin/)
```

To place a design without a robot, open
[Inkmap](https://huggingface.co/spaces/tatbot/inkmap) in a browser. To build or
test any part of the code, start with [development](development.md).

```{toctree}
:maxdepth: 1
:caption: Start here

development
architecture
contributing
safety
```

```{toctree}
:maxdepth: 1
:caption: Robot

robot
tools
palette
estop
bill-of-materials
```

```{toctree}
:maxdepth: 1
:caption: Cameras and tracking

vision
tracking
fiducials
```

```{toctree}
:maxdepth: 1
:caption: Designs and artwork

inkmap
inklang
art
design-format
```

```{toctree}
:maxdepth: 1
:caption: Reference

Command reference <cli>
brand
release-notes
```
