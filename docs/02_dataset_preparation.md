# Dataset preparation

## BharatPotHole
Source export: Roboflow workspace `yolo-ewrwa`, project `dashcam-mg6en`, version 14. Export metadata indicates CC BY 4.0; verify original attribution and redistribution terms before publication. Raw data retained at `datasets/raw/BharatPotHole/BharatPotHole`.

| Split | Original images | Clean images | Clean boxes |
|---|---:|---:|---:|
| Train | 5067 | 4891 | 9340 |
| Validation | 1345 | 1397 | 1134 |
| Test | 662 | 699 | 1065 |
| Total | 7074 | 6987 | 11539 |

## Processing
1. Validate image/label pairing and normalized YOLO coordinates.
2. Convert 371 polygon annotations to enclosing axis-aligned boxes; 11850 existing boxes retained at this stage, yielding 12221 boxes before deduplication.
3. Identify recording groups from filenames; 111 groups originally crossed splits.
4. Remove 86 duplicate copies using SHA-256; resolve eight minor annotation conflicts using tolerance 0.001 and quarantine one unique image with contradictory annotations.
5. Rebuild splits by recording group; validate the resulting dataset.

Final audit: 6987 unique image hashes, 161 recording groups, zero identified cross-split group overlaps, zero structural errors, 4110 annotated images and 2877 empty-label images. Manual review of 45 samples passed. Near-duplicates across different recordings and annotation completeness were not exhaustively verified.

Clean YAML: `datasets/processed/BharatPotHole_clean/data.yaml`.

Relevant scripts: `validate_dataset.py`, `inspect_annotations.py`, `convert_annotations.py`, `check_data_leakage.py`, `inspect_conflicts.py`, `rebuild_dataset.py`, `final_validation.py`, `visualize_annotations.py` (under `scripts/`). Review their current arguments before rerunning; raw data should remain unchanged.

## Separate Indian roads dataset
`datasets/pothole_india/data.yaml` was used for the YOLOv8s runs. Its source, split counts, license and leakage audit are not established by the available logs. Do not attribute BharatPotHole audit results to this dataset.
