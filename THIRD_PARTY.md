# Third-party notices

Tatbot code is MIT licensed; the following bundled assets retain their upstream
licenses. Package dependencies are declared in their respective lockfiles.

| Bundled content | Source and license |
| --- | --- |
| `urdf/meshes/wxai/camera_mount_d405.stl`, `urdf/meshes/cameras/d405.stl` | [Trossen arm description](https://github.com/TrossenRobotics/trossen_arm_description/tree/21d8b360c211c2ad8a065d8f462cbec0207626e7), BSD-3-Clause. Camera case and D405 body meshes match upstream bytes. |
| `urdf/xarm7.urdf`, `urdf/meshes/xarm7_1305/` | [UFACTORY xarm_ros2 description](https://github.com/xArm-Developer/xarm_ros2/tree/d837f2e17f7f36043103b367fca3af8172626245/xarm_description), BSD-3-Clause. The xArm 7 (1305 series) xacro expanded by `scripts/gen_arm_urdf.py`, with its collision and visual meshes byte-identical; the mount, tool block and frame names are Tatbot's. |
| `urdf/meshes/tags/` | Generated AprilTag 16h5 and 36h11 imagery, [AprilRobotics/apriltag](https://github.com/AprilRobotics/apriltag), BSD-2-Clause. |
| `web/inkmap/public/bodies/mhr-soma-v1.*`, `config/body-models/mhr-soma-v1/bodies/` | Derived nominal geometry, poses and region data from [SOMA-X v0.3.0](https://github.com/NVlabs/SOMA-X/tree/v0.3.0) and [MHR v1.0.1](https://github.com/facebookresearch/MHR/tree/v1.0.1), Apache-2.0. Exported by `python/tatbot_sim2/bake_env/bake_bodies.py`; topology and UVs are retained, the nominal and catalog identities and the browser buffers are generated. Source revisions and hashes: [model specification](config/body-models/mhr-soma-v1.json). |
| `web/inkmap/public/bodies/anatomy/mhr-soma-v1.anatomy.*`, `python/tatbot_surface/data/anatomy/fine/mhr-soma-v1.lod-8mm.*` | Derived per-face tissue prior (depth to bone, backing class, superficial vein distance, plus authored surface-anatomy cutaneous nerve corridors anchored to those registered bone landmarks with no third-party nerve meshes) computed from [BodyParts3D 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html) (`isa_BP3D_4.0_obj_99.zip`), CC BY 4.0; the 8 mm fine sidecar subdivides the Apache-2.0 SOMA rest surface. Built by `scripts/build_body_anatomy.py` and `scripts/build_body_lod.py`; attribution notices, textbook citations, and source SHA-256s in [anatomy NOTICE](web/inkmap/public/bodies/anatomy/NOTICE), [fine NOTICE](python/tatbot_surface/data/anatomy/fine/NOTICE), and the manifests. |
| Body observer model (not bundled) | [GEM-X](https://github.com/NVlabs/GEM-X/tree/4aef1452e5df171deff4f293c08e643eb450981e) code, Apache-2.0 (its hand utilities OpenMDW-1.1), installed into the observer's environment; its Body Pose weights, NVIDIA Open Model License; SOMA-X v0.3.3 geometry, Apache-2.0; and the YOLOX-HumanArt person detector published by OpenMMLab MMPose, whose weight license is unreviewed. No model byte is in this repository: [the specification](config/pose-models/gem-x-v1.json) pins each file by size and hash for a node to install. |
| `rust/vendor/realsense-rust/` | [realsense-rust](https://gitlab.com/tangram-vision/oss/realsense-rust), Apache-2.0; [license](rust/vendor/realsense-rust/LICENSE) and [upstream record](rust/vendor/realsense-rust/UPSTREAM.md) in that directory. |
| Two `dbv3-acquired-v1` examples (sprout, ridges) | Original Tatbot raster sources and native acquired outputs, CC0-1.0; [dedication](config/sim2/acquired/LICENSE.txt), recipes and per-design source metadata. |
| The `dbv3-acquired-v1` triskele and mini triskele | Generated with Google Flow (Nano Banana Pro) from a Tatbot prompt, and Tatbot's own drawing; not dedicated to the public domain and no license granted ([notice](config/sim2/acquired/LICENSE.txt)). |
| Three `flash-art-v1` images in `web/inkmap/public/designs/` | Generated with Google Flow (Nano Banana Pro) from Tatbot prompts; not dedicated to the public domain and no license granted ([notice](web/inkmap/public/designs/LICENSE.txt)). |

UFACTORY's
[xArm-CPLUS-SDK](https://github.com/xArm-Developer/xArm-CPLUS-SDK/tree/f36794320a285c0b4bf1cd8ef181cbff6e3b794a)
(1.18.2, BSD-3-Clause, notice below) is fetched at CMake configure time and linked
into `tatbot_hardware`, not vendored. DrawingBotV3 is not bundled; its acquisition tools expect a
licensed installation supplied by the user. Other end-effector, frame and camera meshes are Tatbot's MIT work.
The nominal body is synthetic, not a participant scan; model weights are not
bundled in this repository.

## Trossen Robotics (BSD-3-Clause)

```text
BSD 3-Clause License

Copyright (c) 2025, Trossen Robotics
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## UFACTORY (BSD-3-Clause)

```text
Copyright (c) 2018, UFACTORY Inc.

All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.
    * Neither the name of the copyright holder nor the names of its contributors
      may be used to endorse or promote products derived from this software
      without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## AprilTag (BSD-2-Clause)

```text
BSD 2-Clause License

Copyright (C) 2013-2016, The Regents of The University of Michigan.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The views and conclusions contained in the software and documentation are those
of the authors and should not be interpreted as representing official policies,
either expressed or implied, of the Regents of The University of Michigan.
```

## SOMA-X / MHR (Apache-2.0)

SOMA-X: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
MHR: Copyright (c) Meta Platforms, Inc. and affiliates.

The following text is copied from the pinned SOMA-X model distribution's
`LICENSE` (its SHA-256 matches the model specification).

```text
Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

## BodyParts3D 4.0 (CC BY 4.0)

Derived per-face body tissue fields (both arms, both legs and feet, and the
thoracic/back torso) in `web/inkmap/public/bodies/anatomy/`
(`mhr-soma-v1.anatomy.bin`, `mhr-soma-v1.anatomy.json`) are computed from
BodyParts3D 4.0 (`isa_BP3D_4.0_obj_99.zip`, SHA-256
`ac7d9ab0b3d75b4c75445f0f39e3782f309bbb321d2191f449773107ae504793`; raw atlas
meshes are not committed). The 8 mm derivative in
`python/tatbot_surface/data/anatomy/fine/` resamples the same source.
`web/inkmap/tools/build_atlas.ts` uses registered deltoid insertions
and simplified scapula and sacrum outlines to generate the corresponding
skin regions in `web/inkmap/public/bodies/mhr-soma-v1.regions.json`.

Cutaneous nerve distances (`dist_to_cutaneous_nerve_01mm`)
are authored surface-anatomy corridors anchored to those registered BodyParts3D 4.0
bone landmarks (no third-party nerve meshes, no Share-Alike datasets). Individual
source element SHA-256 digests are recorded in
`web/inkmap/public/bodies/anatomy/mhr-soma-v1.anatomy.json` and summarized in
`web/inkmap/public/bodies/anatomy/NOTICE`.

Required upstream attribution (license page
`https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html`, verified
2026-12-13):

```text
BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International
```

## Self-hosted typography (SIL OFL 1.1)

Self-hosted font subsets in `web/shared/fonts/` and `docs/_static/fonts/` bundle
three SIL Open Font License 1.1 typefaces (full license texts in
`web/shared/fonts/OFL-LICENSE.txt`):

- **Manrope** — Copyright 2018 The Manrope Project Authors (Mikhail Sharanda)
- **Inter** — Copyright 2020 The Inter Project Authors (Rasmus Andersson)
- **IBM Plex Mono** — Copyright 2017 IBM Corp.

