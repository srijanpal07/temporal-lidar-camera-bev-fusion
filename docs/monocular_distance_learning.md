# Monocular Distance Learning From Projected nuScenes Boxes

## Direction

The active pipeline is:

```
nuScenes annotations + calibration
→ LOS-filtered 2D camera boxes
→ class-conditioned box feature regressor
→ distance estimate in metres
```

The model does not consume image pixels. Its intended runtime input is the same
interface a detector would provide: 2D box, class, and camera.

## Research Takeaways

- The supplied monocular velocity papers support separating perception from
  metric regression: first map images to object boxes, then learn from the box
  sequence or box statistics.
- Bounding box geometry is a useful mid-level representation because it carries
  perspective cues: apparent height, width, bottom image coordinate, and area
  change strongly with distance.
- Predicting metric distance from monocular cues is class-dependent because
  apparent size only makes sense relative to object-size priors. This is why the
  first model uses a learned class embedding.
- Log-distance regression is a better first target than raw metres because
  monocular box cues scale roughly inversely with distance and far objects would
  otherwise dominate the loss.
- Context and cross-object consistency can help later, but the first milestone
  should keep the interface simple and verifiable: independent object boxes in,
  distance out.

## Current Implementation

- `src/nuscenes_projection.py`: projects raw nuScenes annotations into cameras
  and applies LOS filtering.
- `src/distance_dataset.py`: builds box-only distance-learning records.
- `src/distance_model.py`: class-conditioned MLP that predicts log-distance.
- `src/distance_video.py`: renders model-prediction videos with predicted and
  ground-truth distances.
- `scripts/train_distance.py`: trains the regressor.
- `scripts/eval_distance.py`: reports overall and per-class metrics.
- `scripts/render_distance_video.py`: writes a 15 second MP4 result.

## References

- <https://arxiv.org/pdf/2006.04082>
- <https://arxiv.org/pdf/2109.07957>
- <https://ar5iv.labs.arxiv.org/html/1802.07094>
- <https://arxiv.org/pdf/2110.11608>
