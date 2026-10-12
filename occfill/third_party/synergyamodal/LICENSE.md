# synergy_worker.py — CC BY-NC-SA 4.0

`synergy_worker.py` in this folder is adapted from **SynergyAmodal** (Xinyang Li et al.,
https://github.com/imlixinyang/SynergyAmodal), whose code is released under the
**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** licence
(CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/), for academic research use only.

Changes made here: headless use of the two-stage `deocclude()` inference of `app.py` with given masks (no UI / clicks),
fp16 models, memory-mapped checkpoint loading on the CPU, redirect of the SD2-inpainting id to a local mirror, a
configurable seed, and a stage-1 fallback check (stage 2 losing the completion -> stage-1 result used).

Under the ShareAlike term this file (and only this folder) is distributed under CC BY-NC-SA 4.0:
- **Attribution**: keep this notice and the header of the file;
- **NonCommercial**: no commercial use;
- **ShareAlike**: changes to this file must be shared under the same licence.
The rest of the occfill repository is not covered by this licence. The file is used by occfill as a separate
subprocess; the SynergyAmodal repository itself (and its weights, cloudyfall/DeoccAnything) must be obtained from the
original sources.
No warranties are given; see the licence text at the link above.
