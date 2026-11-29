# DrivAerML model comparison

This directory is synchronized from the DrivAerStar postprocessing framework
and supports `surface_pressure`, `surface_wss`, and `volume_velocity`.

Edit `postprocess/runs.example.yml`, then run from `RETO++/DrivAerML`:

```bash
python postprocess/evaluate_models.py \
  --runs-file postprocess/runs.example.yml \
  --data-path /data/zhangbojun/DrivAerML/pklFile_10k \
  --output-dir postprocess_results/all_models \
  --device cuda --amp \
  2>&1 | tee postprocess_all_models.log
```

All models in one comparison must predict the same field and use the same test
cases. Use separate output directories when comparing pressure and velocity.

The final `summary.json` contains `final_test_metrics`, which lists the
physical-unit, equal-case mean relative L2 and R2 for every compared model.
The raincloud and efficiency bubble figures use Times New Roman; publication
font sizes and layout parameters are grouped at the top of their plot files.

Current DrivAerML training multiplies normalized model-input coordinates by
`1000` immediately before the forward pass. Postprocessing uses the same
default and records it as `input_coordinate_scale` in each model result.
Checkpoints trained before this scaling change can opt out by adding the
following top-level or `data` YAML setting:

```yaml
coordinate_scale: 1.0
```

This setting changes only the main model input. SATO serialization always uses
the original normalized `[0, 1]` coordinates so its integer spatial encoding
does not exceed the supported depth. Physical `raw_coords` used by the
relative-position branch also remain unscaled, matching the training code.

