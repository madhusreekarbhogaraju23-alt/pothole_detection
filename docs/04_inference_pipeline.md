# Inference pipeline

Final implementation: `scripts/combined_inference.py`; backup: `backups/combined_inference_final.py`. Video wrapper: `scripts/video_inference.py`.

Models: custom (`models/final/pothole.pt`, pothole class 0), RDD (`models/final/rdd.pt`, pothole class 3), mine (`runs/pothole/weights/best.pt`). Class selection uses pothole-related names. Inference passes use 640 and 960 resolutions, original and horizontally flipped frames. Candidate confidence 0.10, retained confidence 0.25, normalized area bounds 0.00005–0.60, fusion IoU 0.45, NMS IoU 0.40. Flipped coordinates are mapped back to original orientation. Overlapping boxes are grouped and coordinates averaged using confidence weights; cluster score is the maximum member confidence, not a calibrated probability. NMS removes remaining duplicates.

Earlier experiments included adaptive thresholds, slicing, multiscale and alternative fusion. A prior averaging scheme diluted confidence when detections were absent in other passes; the final approach avoids that denominator. No controlled ablation study was completed.

```bash
python scripts/combined_inference.py --device mps --models custom rdd mine --conf 0.25
python scripts/video_inference.py --device mps --stride 1 --conf 0.25
```
Image outputs: `outputs/final/improved_fusion` (eight images). Video outputs: `outputs/final/video_detection` (annotated MP4 and frame metrics CSV); earlier version retained in `video_detection_backup`. The original clip was 1005 frames at 25 FPS (40.2 s); an earlier stride-10 output had 101 frames at 2.5 FPS. Final output FPS has not been independently confirmed. Stride 1 is the recommended demonstration command, not a measured real-time claim.
