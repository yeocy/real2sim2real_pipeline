# Scene appearance updates

- Apply segmentation-based texture color matching to **every reconstructed object** by default. Restrict it to a subset only when the user explicitly requests that subset.
- After changing object appearance, refresh all final scene renders, orbit images/video, background composites, comparison images, asset previews, and delivery ZIP contents. Keep original input/reference images unchanged.
- For LIBERO deliveries, preserve the original evaluation camera settings and 256×256 metadata. Do not add explicit focus-distance or focal-length fields to LIBERO.json.
- For scene reconstruction, do not inspect or use native LIBERO task/object definitions, ground-truth identity lists, or native mesh assets. Use the supplied Agentview RGB, depth, calibration, and image-derived masks only. Keep uncertain hidden geometry identified as an estimate.

# LIBERO milk policy evaluation

- The training panda_hand reference frame is mandatory for every pi0.5 and GR00T evaluation. Reuse the fixed helper in experiments/libero_object_milk_iter0_handframe_eval; policy inputs must use panda_hand position/orientation and positive finger openings, and hand action targets must be converted to the OSC grip site with the rotation lever arm.
- Use g nodes for pi0.5 and v nodes for GR00T unless the user explicitly changes placement.
- Batch1 means F1_01 through F4_01 (40 scenes); Batch2 means F1_02 through F4_02. There is no Batch0.
