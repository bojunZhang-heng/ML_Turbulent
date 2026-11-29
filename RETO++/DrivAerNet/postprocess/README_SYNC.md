# DrivAerNet model comparison

This directory is synchronized from the DrivAerStar postprocessing framework
and adapted to DrivAerNet pressure PKLs and multi-vehicle datasets.

Edit `postprocess/runs.example.yml`, then run from `RETO++/DrivAerNet`:

```bash
python postprocess/evaluate_models.py \
  --runs-file postprocess/runs.example.yml \
  --data-path /data/zhangbojun/DrivAerNet/pklFile \
  --output-dir postprocess_results/all_models \
  --device cuda --amp \
  2>&1 | tee postprocess_all_models.log
```

All YAML files must reconstruct the same test split. Repeated `--run` remains
available for quick comparisons.

## Coordinate scale

DrivAerNet postprocessing uses normalized model-input coordinates without
additional enlargement by default (`coordinate_scale: 1.0`). Existing YAML
files do not need to be changed. A checkpoint trained with coordinates enlarged
by 1000 can opt in through its model YAML:

```yaml
postprocess:
  coordinate_scale: 1000.0
```

The selected value is printed and stored as `input_coordinate_scale` in the
result JSON. It changes only the main model input; physical `raw_coords` used
by relative-position models remain unchanged. The value must match the scale
used to train that checkpoint.

