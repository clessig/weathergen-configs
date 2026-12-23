# Improved sdnbfpve

The sdnbfpve training chain ([../reproduce-sdnbfpve](../reproduce-sdnbfpve)) with config fixes and newer, larger observation data. Model size, stages, dates, losses and learning rates are as in sdnbfpve, so results can be compared with it directly. The configs are for the merged develop code, `sophiex/merge-develop-into-v2` (checked at commit `37977f7e`).

**Status: data ready, not yet trained.** Every store is built and reader-checked. Before the first run, check memory and step time on AG; see [Before training](#before-training).

**Settings-only run.** The config fixes alone (group 1 below), on sdnbfpve's original data, are being trained on AG as `rimprv01`–`rimprv04`, from `config/repro_sdnbfpve/improved/` on the merge branch. Its settings are the same as here, including the 1979 start of stage 2 and the `2t` ×20 channel weights in stages 2–4. Its data is sdnbfpve's: SurfaceCombined instead of GHCNh, sdnbfpve's five GEO streams (no GOES-West or SEVIRI IODC), the three MetOp IASI stores with sdnbfpve's channels and no `cos_sza`, AVHRR v4, the ERA5 store up to 2024 with `q_10`, and the v1 operational analysis. The fully improved chain configured here, with the new data as well, is a separate later run.

Changes are in two independent groups, so their effects can be separated:

1. **Config fixes**: marked `improved:`. Those in `stage1_jepa_pretrain.yml` are the same as in `config/repro_sdnbfpve/improved/` on the merge branch. `stage2_forecast_2step.yml` starts training in 1979.
2. **Data**: `streams/`, including an ERA5 target without `q_10`. Apart from the 1979 start, stage files 2–4 are sdnbfpve's, with `streams_directory` changed.

| Stage | Config | sdnbfpve's run | Nodes (GPUs) | Starts from | Steps |
|---|---|---|---|---|---|
| 1. Temporal JEPA pre-train | `stage1_jepa_pretrain.yml` (base config) | wduc34ev | 2 (8) | scratch | 44,880 (44 mini-epochs) |
| 2. 2-step forecast | `stage2_forecast_2step.yml` | rrvj7vjv | 2 (8) | stage 1 `chkpt00044` | 24,480 (24) |
| 3. 8-step rollout, encoder frozen | `stage3_rollout_8step.yml` | nhv6tkln | 8 (32) | stage 2 `chkpt00024` | 2,048 (8) |
| 4. Operational-analysis fine-tune | `stage4_operan_finetune.yml` | sdnbfpve | 8 (32) | stage 3 `chkpt00008` | 1,024 (4) |

A mini-epoch is 8,192 samples, rounded down to a multiple of the loader workers per GPU: 1,020 steps on 8 GPUs with 12 workers, and 256 steps on 32 GPUs with 8 workers.

## Config fixes

| Setting | sdnbfpve | Improved | Why |
|---|---|---|---|
| `rope_2D_coord_scale` | 1.0 | 30.0 | Neighbouring cells are about 1 apart in 2D RoPE, instead of 0.03. |
| `pe_global_latlon` | False | True | `pe_global` is computed from cell lat/lon. With cell indices, the code repeats every 1,024 cells. |
| All dropout | 0.1 | 0.0 | Covers the encoder, forecast engine, prediction heads and JEPA predictor. This includes `pred_dropout_rate` and `embed_final_dropout_rate`, which default to 0.1 when unset. |
| Stage 1 `num_mini_epochs` | 96, cut off at step 44,300 | 44, ends at step 44,880 | The schedule finishes with its 1,024-step cooldown, near sdnbfpve's hand-over step. In sdnbfpve, training was cut off at constant learning rate. |
| Stage 2 length | cut off at step 23,920 | full 24 mini-epochs | Includes the 512-step cooldown, which sdnbfpve missed by 48 steps. |
| Stages 2–3 training start | 1980-01-01 | 1979-01-01, as in stage 1 | No reason for 1980 was found. The sampler never reads data before the start date, and the first 1979 windows read correctly. This adds 1 year to the 43 years of training data. Each mini-epoch is still 8,192 samples, so the number of steps does not change. |
| ERA5 `channel_weights` | stage 2: none; stages 3–4: `2t` and every `z` level ×10, every `t` level ×5, `10u`/`10v` ×2, others ×1 | stages 2–4: the same block with `2t` ×20 | 2t is the main target of the improved run. The loss is the plain mean over the 80 ERA5 channels, so 2t's share goes from 10/273 (3.7%) in sdnbfpve's block to 20/283 (7%). Validation losses are unweighted. |

`cycle_momentum: True` is kept on purpose, so beta1 behaves as in sdnbfpve. Changing the optimiser as well would confound the effect of the other fixes. It can be tested on its own later.

The validation EMA (`validate_with_ema` in stage 2, inherited by stages 3–4) is also kept as in sdnbfpve, but it does less than its name says. The code reads `ema_halflife_in_thousands: 600` as 600 samples, not 600,000: a half-life of 75 steps in stage 2 and 19 steps in stages 3–4, so the EMA weights are close to the raw ones. A longer half-life is not safe with the current code. Checkpoints hold only the EMA weights, and a resumed run starts from them. A half-life of thousands of steps would undo the cooldowns and replace the weights at every restart. Fix the units in the code, and save the raw weights as well, before changing it.

## Data

| Stream | sdnbfpve | Improved |
|---|---|---|
| ERA5 (analysis input in stages 1–3, target in 2–4) | `aifs-ea-an-oper-0001-mars-n320-1979-2024-1h-v2-with-era51` | `aifs-ea-an-oper-0001-mars-n320-1979-2026-1h-v2-with-era51` |
| Operational analysis (stage 4 input) | `aifs-od-an-oper-0001-mars-n320-2016-2025-6h-v1-for-single-v2` | `aifs-od-an-oper-0001-mars-n320-2016-2026-6h-v4-for-single-v3` |
| Geostationary | 5 o256 streams: SEVIRI IR, GOES-16 IR/VIS, Himawari IR/VIS | 5 N320 hourly streams, one per satellite, all channels: SEVIRI 0° `observations-file-2014-2026-seviri-n320-1h-v1`, GOES-East `observations-file-2017-2026-abi-goes-n320-1h-v1`, Himawari `observations-file-2015-2026-combined-himawari-n320-1h-v1`, **SEVIRI IODC** `observations-file-2017-2026-seviri-iodc-n320-1h-v2`, **GOES-West** `observations-file-2018-2026-abi-goes-west-n320-1h-v2` |
| IASI | 17 channels from 3 ea-ofb stores (`…-iasi-radiances-v1`) | 19 channels from `observations-od-ai-0001-2007-2025-combined-iasi-n320-v3` |
| AVHRR | `observations-file-2001-2023-eumetsat-avhrr-o256-v4` | `observations-file-2001-2023-eumetsat-avhrr-o256-v5` |
| Surface stations | SurfaceCombined (SYNOP, ships, buoys) `observations-ea-ofb-0001-1979-2025-combined-surface-v5` | **GHCNh** land stations, `observations-noaa-ghcnh-1979-2025-qc-v2.1-uv-clean`, all stations (see [Before training](#before-training)). |

The new GEO streams keep sdnbfpve's GEO architecture and geoinfos (local time, Julian day, zenith, `cos_sza`). Visible channels are about 0 at night, not missing. The IASI, AVHRR and GHCNh streams keep the architecture of the streams they replace. IASI adds `cos_sza` to sdnbfpve's IASI geoinfos (local time, Julian day). Like the GEO streams' `cos_sza`, it is 0 at night and never missing. In a 6 h window the GEO streams have about twice as many points as sdnbfpve's: about 1.1–1.2 million per satellite. IASI has about the same, and GHCNh has about 60,000 reports in recent years against SurfaceCombined's 100,000. SurfaceCombined is left out on purpose, so that the training observations are open data; this gives up its ships and buoys, and most surface pressure reports.

GHCNh wind is given as u, v and speed, like sdnbfpve's surface stream, which used `u10m`/`v10m`. Direction is not used: in degrees it wraps at north, and calm reports have no direction. Speed is kept because 1–4% of reports have a speed but no direction, mostly light, variable winds.

**ERA5 target without `q_10`.** sdnbfpve's ERA5 target in stages 2–4 had 81 channels, including `q_10`, which is never an input in any stage, and is missing from the operational analysis. The model cannot infer stratospheric humidity from the other variables. In nhv6tkln's validation, its error was 0.12 from 6 h to 48 h, 8 times that of persistence (0.015). For every other variable, the error grows with lead time and is well below persistence's. As 1 of 81 channels it took 6–8% of the ERA5 loss. The target here has the other 80 channels. Removing it lowers the mean ERA5 loss by about 7% without any change in skill, so compare with sdnbfpve per channel, or averaged over the channels both runs share.

Other ERA5 channels were checked and kept:
- **Cloud cover** (`tcc`, `lcc`, `mcc`, `hcc`): learned well (0.16 at 6 h against persistence's 0.68), but these 4 channels take about 35% of the ERA5 loss. Down-weighting them is a separate choice.
- **Radiation** (`ssrd`, `strd`): learned well.
- **Upper-level humidity** (`q_150` to `q_400`): the store's extremes are a handful of points. In 24 random hours, less than one point per million was beyond 10 standard deviations.
- **Operational analysis** (stage 4 input): its statistics agree with ERA5's within 0.1 standard deviations, except for the orography inputs `sdor` and `slor`. The operational model's orography is different, and `sdor`'s spread is about half of ERA5's. Stage 4 trains the encoder, so it can adapt.

ERA5's hour-to-hour changes in upper-level humidity, cloud cover and `t_500` are about twice as large at 09 and 21 UTC, where its 12-hour assimilation windows meet. The configs cannot change this.

The training dates are sdnbfpve's, except that stages 2–3 start in 1979. Observation streams start in their own years: AVHRR 2001, IASI 2007, SEVIRI 2014, Himawari 2015, GOES-East and IODC 2017, GOES-West 2018. GHCNh starts in 1979.

### `data_paths`

At ECMWF, add these to `data_paths` in your private config. The first entry that holds a file wins.

```yaml
- /home/mlx/ai-ml/datasets              # ERA5, operational analysis
- /ec/weathergen/geos/geos_n320_1h      # GEO streams
- /ec/project/dop/dop-zarrs             # IASI
- /ec/weathergen/ghcnh                  # GHCNh
- /ec/weathergen/avhrr                  # AVHRR
```

All are visible from the AG GPU nodes. Elsewhere, for example on JUPITER, check that the stores have been copied.

## Running the chain

As for the reproduction: clone (or link) this repository inside your WeatherGenerator checkout as `weathergen-configs`, then launch from the WeatherGenerator directory:

```bash
uv run ../WeatherGenerator-private/hpc/launch-slurm.py \
  --config-dir weathergen-configs/improved-sdnbfpve \
  --pipeline weathergen-configs/improved-sdnbfpve/improved_sdnbfpve_pipeline.yml
```

`--config-dir` is required: each run gets a copy of the code with only git-tracked files plus the YAML files under `--config-dir`. Each stage starts from the previous stage's final checkpoint. If a stage does not finish within its chained jobs, the next stage stops at start-up because the checkpoint is missing. See the pipeline file for job lengths.

## Before training

- **GOES-West v2** finished building on 2026-12-18 (launcher log `_geo-hourly-work/launch-logs/observations-file-2018-2026-abi-goes-west-n320-1h-v2.log`: "Final processing completed successfully"). It covers 2018-11-13 12:00 to 2026-07-10 18:00 and is indexed `[h, h+1)`. Never rebuild it with `+overwrite=true`: that erases the store. Checked on 2026-12-23 with the merged reader in all four stages: 11 channels and 6 geoinfos, and all six hourly scans in each of a 2019 and a 2022 training window and a 2023 validation window (229,170 points per scan, about 1.38 million per window; at most 0.4% missing in any channel). Also compared with GOES-West v1 on 2026-12-23 (`/ec/weathergen/geos/_geo-hourly-work/validation/`): the hourly index is right in 400/400 sampled hours; all 66,729 shared hours have identical row counts; 301 of 302 sampled hours are identical in every column and the other differs only in `zenith` (at most 0.19°); and the 181 hours v2 lacks are exactly the hours with an empty GOES-17/18 archive folder, which v1 filled with an earlier scan from the hour before (the 10-minute guard working as intended).
- **GHCNh with u/v**: the streams use `observations-noaa-ghcnh-1979-2025-qc-v2.1-uv-clean`, our cleaned and re-indexed copy of ecme5485's build `observations-noaa-ghcnh-1979-2025-qc-v2.1-uv` (2026-12-18). It is a full copy (125 GB), so it does not depend on the source store. Its u/v columns are `obsvalue_u` and `obsvalue_v`.
  - **Stations.** The store has every station: 6.44 billion rows, the same as the unsplit v2.1 store. The `-train` split has 1.81 billion and `-holdout` 0.51 billion (both also drop empty rows). Decided (2026-12-23): train on all stations, with no train/holdout split. The `-holdout` stations are then in training and cannot be used as independent verification for this model. 
  - **Empty rows (removed 2026-12-23).** 64% of the source's rows (53–61% in windows since 2015, more in early years) have none of the 5 channels. The reader keeps such rows, and a missing value reaches the model as 0, the channel mean, so they look like stations reporting average weather. The `-clean` store drops rows with all 5 channels missing and copies the others bit for bit, with the source's statistics (which ignore missing values). In 8 windows from 1979 to 2023, the reader returns exactly the source's non-empty rows. Built by `build_ghcnh_clean.py`, which is kept in the store.
  - **Wind speed.** The store has no speed column (the build drops speed and direction after computing u and v), so `obsvalue_wind_speed` matches nothing and the stream reads 5 channels, not 6. Reports with a speed but no direction lose their wind.
  - **Hour indexing (fixed 2026-12-23).** The source store is indexed `(h, h+1]`, so the reports stamped at a window start were not read. The `-clean` store is indexed `[h, h+1)`: about 5,000 more reports per window in recent years.
- **Hour indexing (fixed 2026-12-17 for the GEO stores).** WeatherGenerator reads a window's rows through the store's hourly index, then keeps rows timed in `[window start, window end)`. ai-obs used to bin hour h as `(h, h+1]`, so a row stamped exactly at a window start was never read: GOES-East, GOES-West and Himawari lost the scan at 00, 06, 12 and 18 UTC (1 in 6), and GHCNh v2.1, with 47% of reports on the hour, lost the window-start reports (4,310 of 44,823 in the 2020-07-15 00Z window). The Himawari, GOES-East and GOES-West v1 stores have been re-indexed `[h, h+1)` with `obsdata/tools/reindex_hourly.py` (old indexes in `/hpcperm/ecm8347/work/data/zattrs_backups/2026-12-17/`), and the merged reader now returns all six scans in every window checked. SEVIRI, IODC (stamped HH:55), AVHRR v5 and IASI were not affected. ai-obs' `save_time_index` now writes `[h, h+1)`, in both the `processing/ai-obs-experimental-data` and `ai-obs-oct-26` checkouts, and GOES-West v2 (built from `ai-obs-oct-26`) is indexed `[h, h+1)`. The GHCNh `-clean` store is indexed `[h, h+1)` (previous item). A store that is right carries `time_index_convention: '[h, h+1)'` in its `.zattrs`, or has no rows stamped exactly on the hour. Separately, the reader drops the last row of every window (`indices_end` is one less than the slice end it is used as), which is negligible.
- **Memory and speed.** The GEO input is about twice sdnbfpve's, so check memory and step time in a short run of stages 1, 2 and 4 first. Set `start_date` to 2019 or later for the check: GOES-West only starts in November 2018, so most random windows since 1979 do not have all five satellites. With sdnbfpve's data on a GH200 (95 GiB usable), stage 2 peaked at 69 GiB allocated (80 GiB reserved), and stage 4 at 82 GiB allocated (92 GiB reserved). Stage 4 is the tight one, and may need FSDP.

## Open choices

None at present.

## Checks

- Stage 1 equals `config/repro_sdnbfpve/improved/stage1_jepa_pretrain.yml` on the merge branch, and stages 2–4 equal `../reproduce-sdnbfpve`, except for `streams_directory` and the stage 2 start date. Compared key by key with OmegaConf.
- The merged code builds all four stage configs from these files, from the launcher's copy of this directory.
- Every stream opens with the merged code's readers and returns data for a training and a validation window in each stage. GOES-West v2 was checked after it was built (2026-12-23). The GHCNh `-clean` store was checked on 2026-12-23: 5 channels and 6 geoinfos in all four stages, no empty rows, and the window-start reports are read.
- `launch-slurm.py` parses and validates the pipeline.
