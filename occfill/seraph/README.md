# SERAPH-only part

SAM3 is not installed on the local machine, so SAM3 text masks are computed on the SERAPH cluster and read back with
`occfill --masks-npz <dir>`. Nothing in `occfill/` depends on this folder.

1. Copy the image to the cluster work dir as `image.png`.
2. Fill the placeholders of `sam3_job.sbatch.template` (partition, QOS, node, conda root, env, model dir, prompts) and
   submit it after checking `squeue`.
3. Copy `<work>/sam3/*.npz` back and run, e.g.
   `python -m occfill --rgb ... --depth ... --camera ... --out out --masks-npz sam3_dir --remove "robot arm"`
   (object instances with score >= 0.5 are used, as in the robot-removal experiments).

Verified offline: the SAM3 instances of the robot-removal scene (saved earlier) give a removal mask identical to the
earlier v1 mask (IoU 1.000).
