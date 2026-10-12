# Third-party notices

occfill calls the following projects. Only the files marked "adapted code in this repository" contain code derived from
them; everything else is used through its installed package or its own repository checkout. No model weights are
included in this repository.

| Project | Licence | Use in occfill |
|---|---|---|
| SynergyAmodal (imlixinyang/SynergyAmodal) | CC BY-NC-SA 4.0 (code, academic research use only) | adapted code in this repository: `third_party/synergyamodal/synergy_worker.py` (see the LICENSE.md next to it) |
| OMNI-DC (princeton-vl/OMNI-DC) | BSD 3-Clause, Copyright (c) 2024 Princeton University | adapted code in this repository: `workers/omnidc_worker.py` (model config of `demo.sh`, inference call); the model code itself is imported from the OMNI-DC checkout |
| LaMa (advimman/lama) via simple-lama-inpainting (enesmsahin/simple-lama-inpainting) | Apache-2.0 / Apache-2.0 | called through the installed package |
| MoGe (microsoft/MoGe) | MIT | called through the installed package |
| GroundingDINO, SAM 2 | Apache-2.0 | called through the installed packages (fallback detector, team Step 1) |
| team pipeline (real2sim2real_pipeline, Step 1) | as set by its authors | imported read-only at run time, not included |

Model weights (downloaded separately, not redistributed): DeoccAnything (cloudyfall/DeoccAnything, Apache-2.0 per its
model card), Stable Diffusion 2 inpainting (CreativeML Open RAIL++-M, with use restrictions), OMNI-DC (BSD), MoGe ViT-L
(MIT), big-lama (Apache-2.0), GroundingDINO / SAM 2 checkpoints (Apache-2.0).

## OMNI-DC — BSD 3-Clause License

BSD 3-Clause License

Copyright (c) 2024, Princeton University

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
