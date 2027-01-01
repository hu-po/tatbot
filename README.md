<div align="center">
  <a href="https://tatbot.ai/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/logos/dark.svg">
      <img src="docs/logos/light.svg" alt="tatbot" width="220">
    </picture>
  </a>
</div>
<div align="center">
  <a href="https://github.com/hu-po/tatbot/blob/main/LICENSE"><img src="https://img.shields.io/github/license/hu-po/tatbot.svg?color=6534c7&style=flat" alt="license"></a>
  <a href="https://hu-po.github.io/tatbot/"><img src="https://img.shields.io/badge/docs-6534c7.svg?style=flat" alt="documentation"></a>
  <a href="https://poly.cam/capture/89a7df7a-9871-493c-aed9-289028c1e38e" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/Polycam-v6%20splat-14847c.svg?style=flat" alt="Polycam v6 splat">
  </a>
  <a href="https://huggingface.co/tatbot/datasets">
    <img alt="Datasets" src="https://img.shields.io/badge/HF-Datasets-6534c7.svg?style=flat">
  </a>
  <a href="https://huggingface.co/spaces/tatbot/inkmap">
    <img alt="Inkmap" src="https://img.shields.io/badge/HF-Inkmap-14847c.svg?style=flat">
  </a>
  <br>
  <a href="https://x.com/tatbots">
    <img src="https://img.shields.io/badge/x.com-%40tatbots-0c1016.svg?logo=x&logoColor=c7b4fb&style=flat" alt="X @tatbots">
  </a>
  <a href="https://www.tiktok.com/@tatbottok">
    <img src="https://img.shields.io/badge/TikTok-%40tatbottok-0c1016.svg?logo=tiktok&logoColor=c7b4fb&style=flat" alt="TikTok @tatbottok">
  </a>
  <a href="https://www.instagram.com/tatbots/">
    <img src="https://img.shields.io/badge/Insta-%40tatbots-0c1016.svg?logo=instagram&logoColor=c7b4fb&style=flat" alt="Instagram @tatbots">
  </a>
  <a href="https://www.youtube.com/@tatbot">
    <img src="https://img.shields.io/badge/YouTube-%40tatbot-0c1016.svg?logo=youtube&logoColor=c7b4fb&style=flat" alt="YouTube @tatbot">
  </a>
  <a href="https://www.linkedin.com/company/tatbot/">
    <img src="https://img.shields.io/badge/LinkedIn-tatbot-0c1016.svg?logo=linkedin&logoColor=c7b4fb&style=flat" alt="LinkedIn tatbot">
  </a>
</div>

# **tatbot**: robots for ultrasound, tattooing and drawing on skin

Tatbot builds robot arms that work on human skin. This is the software: the ROS 2
stack that moves the arm, the cameras that track the skin, and the tools that turn
artwork into robot paths.

<table>
  <tr>
    <td width="33%" valign="top">
      <a href="https://www.youtube.com/shorts/Y3yMgmE01iQ"><img src="docs/images/ultrasound.webp" width="100%" alt="A robot arm scanning a human neck with ultrasound"></a>
      <br><b>Ultrasound</b><br>Robotic ultrasound on a human neck.<br><a href="https://www.youtube.com/shorts/Y3yMgmE01iQ">Video</a> · <a href="https://tatbot.ai/robotic-ultrasound/">More</a>
    </td>
    <td width="33%" valign="top">
      <a href="https://www.youtube.com/shorts/Eo6UW7Bo-1E"><img src="docs/images/tattooing.webp" width="100%" alt="A robot arm tattooing a tiger on a forearm"></a>
      <br><b>Tattooing</b><br>A tiger tattooed on a forearm.<br><a href="https://www.youtube.com/shorts/Eo6UW7Bo-1E">Video</a> · <a href="https://tatbot.ai/tattoo-robot/">More</a>
    </td>
    <td width="33%" valign="top">
      <a href="https://www.youtube.com/shorts/YmeS-2lmfWM"><img src="docs/images/drawing.webp" width="100%" alt="A robot arm drawing on a forearm with UV markers, then the drawing glowing in the dark"></a>
      <br><b>Drawing</b><br>A holiday robot in UV marker.<br><a href="https://www.youtube.com/shorts/YmeS-2lmfWM">Video</a> · <a href="https://tatbot.ai/robot-drawing-on-skin/">More</a>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <a href="https://www.youtube.com/shorts/K2LQl9A2tEE"><img src="docs/images/sonobench.webp" width="100%" alt="AI models driving an ultrasound robot in simulation"></a>
      <br><b>SonoBench</b><br>AI models run an ultrasound robot in simulation.<br><a href="https://www.youtube.com/shorts/K2LQl9A2tEE">Video</a> · <a href="https://tatbot.ai/sonobench">Article</a>
    </td>
    <td width="33%" valign="top">
      <a href="https://huggingface.co/spaces/tatbot/inkmap"><img src="docs/images/inkmap.webp" width="100%" alt="A stag design placed on the left calf of a 3D body, then moved, resized and turned"></a>
      <br><b>Inkmap</b><br>Say where a tattoo goes and see it on a 3D body.<br><a href="https://huggingface.co/spaces/tatbot/inkmap">Try it</a> · <a href="https://hu-po.github.io/tatbot/inkmap.html">Docs</a>
    </td>
    <td width="33%" valign="top">
      <a href="https://www.youtube.com/shorts/3pO1PB8ULAE"><img src="docs/images/datasets.webp" width="100%" alt="A wall of recordings of the robot tattooing a stag, a tiger and an eagle"></a>
      <br><b>Datasets</b><br>Recordings of the robot drawing and tattooing.<br><a href="https://www.youtube.com/shorts/3pO1PB8ULAE">Video</a> · <a href="https://huggingface.co/tatbot/datasets">Download</a>
    </td>
  </tr>
</table>

**Read:** [documentation](https://hu-po.github.io/tatbot/) ·
[tracking skin](https://tatbot.ai/updates/2026-11-26/) ·
[what a robot has to measure on skin](https://tatbot.ai/updates/2026-11-24/) ·
[ultrasound](https://tatbot.ai/updates/2026-12-21/) ·
[all articles](https://tatbot.ai/updates/)

**See it in person:** [request a demo](https://tatbot.ai/demo/)

## Citation

```
@misc{tatbot-2025,
  title={tatbot},
  author={Hugo Ponte},
  year={2025},
  url={https://github.com/hu-po/tatbot}
}
```
