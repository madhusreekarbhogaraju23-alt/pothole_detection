# Model training

All three runs used pretrained YOLO weights, MPS, batch 8, image size 640, automatic optimizer and validation enabled.

| Run | Model | Dataset | Planned / recorded epochs | Patience | Seed | AMP | Workers |
|---|---|---|---|---:|---:|---|---:|
| outputs/training/yolov8n_pothole_v1 | YOLOv8n | BharatPotHole_clean | 50 / 45 | 15 | 42 | false | 0 |
| runs/detect/train | YOLOv8s | pothole_india | 3 / 3 | 100 | 0 | true | 8 |
| runs/pothole | YOLOv8s | pothole_india | 100 / 100 | 20 | 0 | true | 8 |

Best recorded epoch by validation mAP50–95:

| Run | Epoch | Precision | Recall | mAP50 | mAP50–95 | Final elapsed seconds |
|---|---:|---:|---:|---:|---:|---:|
| v8n | 30 | .32548 | .20723 | .19496 | .06251 | 11000.5 |
| v8s trial | 3 | .00493 | .60891 | .01875 | .00755 | 1090.02 |
| v8s final | 92 | .44859 | .35149 | .36380 | .18556 | 36880.6 |

Final epoch mAP50 / mAP50–95: v8n .13881 / .04732; trial .01875 / .00755; v8s final .35813 / .18104. The v8n stopped after 45 epochs, consistent with its patience setting. Different datasets prevent a controlled comparison. These are validation metrics, not independent test or ensemble metrics.

Full configurations and epoch histories are in each run's `args.yaml` and `results.csv`. The best mAP50–95 row is not necessarily the exact checkpoint selected by the trainer's fitness function.

## Checkpoints
Inference uses `models/final/pothole.pt`, `models/final/rdd.pt` and `runs/pothole/weights/best.pt`. The RDD model is external; original provenance and license require verification. A separate `models/final/pothole_v8s.pt` exists; see local checksum check below.

Local SHA-256 comparison: the two v8s files are byte-identical. The inference path remains unchanged.
