# Reproducing sdnbfpve with the merged develop code

sdnbfpve is an 8-step (48 h) forecast model, fine-tuned on operational IFS analysis inputs with ERA5 targets. It is the last of four training stages. This directory holds the config of each stage, the stream definitions, and a pipeline that runs the whole chain. The configs are for the merged develop code, `sophiex/merge-develop-into-v2`, and were checked at its commit `37977f7e`, which also holds them under `config/repro_sdnbfpve/`.

The stage configs were copied from WeatherGenerator commit `1298747f`, the code all four original stages ran. Launch-time `--options` of the original runs are written into the stage files. Each stage was checked against the config saved in its run's checkpoint. Two settings were added so that the merged code trains as the original code did (see [Merged code](#merged-code)):

- `cycle_momentum: True` in every stage's learning-rate schedule.
- `rope_2D_coord_scale: 1.0` in stage 1.

| Stage | Config | Original run | Nodes (GPUs) | Starts from | Handed over at step |
|---|---|---|---|---|---|
| 1. Temporal JEPA pre-train | `stage1_jepa_pretrain.yml` (base config) | wduc34ev | 2 (8) | scratch | 44,300 (cut off by time limit) |
| 2. 2-step forecast | `stage2_forecast_2step.yml` | rrvj7vjv | 2 (8) | stage 1 `latest` | 23,920 (cut off by time limit) |
| 3. 8-step rollout, encoder frozen | `stage3_rollout_8step.yml` | nhv6tkln | 8 (32) | stage 2 `latest` | 2,048 (finished) |
| 4. Operational-analysis fine-tune | `stage4_operan_finetune.yml` | sdnbfpve | 8 (32) | stage 3 `chkpt00008` | 1,224 (see below) |

Batch size is 1 per GPU on GH200 (JUPITER), so keep the GPU counts. Stages 1–2 scale the learning rate with sqrt(#GPUs), and stages 3–4 need a global batch of 32. Stages 2–4 are overlays applied with `train_continue` on top of the previous stage's saved config.

Files:

- `stage*.yml`: the four stage configs.
- `sdnbfpve_pipeline.yml`: the whole chain for `launch-slurm.py --pipeline`.
- `streams/`: stream definitions for each stage, referenced by `streams_directory` in the stage files.
- `resolved/`: the full config each original run trained with, as saved in its checkpoint. Use these as the reference when checking a refactored code base. They include values the code fills in at runtime, such as the per-channel `target_channel_weights` list derived from `channel_weights`.

## Running the chain

Clone (or link) this repository inside your WeatherGenerator checkout as `weathergen-configs`, check out the merged code, and launch the pipeline from the WeatherGenerator directory:

```bash
uv run ../WeatherGenerator-private/hpc/launch-slurm.py \
  --config-dir weathergen-configs/reproduce-sdnbfpve \
  --pipeline weathergen-configs/reproduce-sdnbfpve/sdnbfpve_pipeline.yml
```

`--config-dir` is required. Each run trains in a copy of the code, which gets only git-tracked files plus the YAML files under `--config-dir`. Without it, the jobs cannot find `./weathergen-configs/reproduce-sdnbfpve/streams/`. The launcher submits immediately; it has no dry-run mode.

The pipeline chains 4, 4, 1 and 2 jobs, as the original runs did. With 12 h jobs (the JUPITER default) the hand-overs match the original ones (next section). On other systems, set `chain_jobs` or the job length (`slurm_args: ["--time=..."]`) so that:

- stage 1 runs about 44,300 steps (about 48 h on 8 GH200s);
- stage 2 runs about 23,920 steps, and stops before step 23,968, where its cooldown starts;
- stage 3 finishes its 2,048 steps in one job: stage 4 needs `chkpt00008`.

To run the stages one at a time instead:

```bash
L=../WeatherGenerator-private/hpc/launch-slurm.py
C=weathergen-configs/reproduce-sdnbfpve
O="--config-dir $C"

uv run $L $O --base-config $C/stage1_jepa_pretrain.yml --nodes 2 --chain-jobs 4
uv run $L $O --from-run-id <S1> --mini-epoch <N1> --config $C/stage2_forecast_2step.yml --nodes 2 --chain-jobs 4
uv run $L $O --from-run-id <S2> --mini-epoch <N2> --config $C/stage3_rollout_8step.yml --nodes 8 --chain-jobs 1
uv run $L $O --from-run-id <S3> --mini-epoch 8    --config $C/stage4_operan_finetune.yml --nodes 8 --chain-jobs 2
```

`<N1>` and `<N2>` are `-1` (the `latest` checkpoint, as in the original runs) or the mini-epoch checkpoint closest to steps 44,300 and 23,920. Read the step from `general.istep` in `models/<id>/model_<id>_chkptNNNNN.json`. Choose by step, not by mini-epoch number: after a resume, the partial mini-epoch is redone and `istep` keeps counting.

## Hand-overs between stages

- **Stages 1 and 2 did not finish their schedules.** They were configured for 96 and 24 mini-epochs. Each ran 4 chained 12 h jobs and was cut off by the time limit, and the next stage started from the `latest` checkpoint at that point: step 44,300 for stage 1 and step 23,920 for stage 2. Both hand-overs fall in the constant-learning-rate phase. Stage 2 stopped 48 steps before its 512-step cooldown would have started, so neither model was cooled down.
- **`latest`** is overwritten every `train_logging.checkpoint` steps (500 in stages 1–2) within a mini-epoch, and is not written at the end of training. `chkptNNNNN` is written at the end of each mini-epoch, and the final one is `chkpt{num_mini_epochs}`.
- **Stage 3** finished its 8 mini-epochs (2,048 steps), and stage 4 started from its final checkpoint, `chkpt00008`.
- **Stage 4** finished its 4 mini-epochs (1,024 steps) in its first job. The second chained job resumed from the step-968 `latest` checkpoint and ran the last 256-step mini-epoch again at lr ≈ 4e-9, ending at step 1,224. Those are the published weights. The pipeline reproduces this with `chain_jobs: 2`. The difference from the 1,024-step model is negligible.

## Merged code

Checked with the merged code: for every stage, the config it builds from these files equals the saved `resolved/` config. The only differences are the two settings below, the `streams_directory` paths, and an IASI `target` list that the code does not use. Two old behaviours have to be requested explicitly, and the stage files do so:

- **`cycle_momentum: True`.** The old code let `OneCycleLR` overwrite AdamW's beta1. For stages 1–2, beta1 went from 0.95 to 0.85 during warm-up and then stayed at 0.85. For stages 3–4, it went 0.95 → 0.85 → 0.95. The merged code keeps the configured betas unless `cycle_momentum` is True.
- **`rope_2D_coord_scale: 1.0`.** This is sdnbfpve's value. The merged `default_config.yml` uses 30.

Other differences in the merged code that change training slightly but are intended:

- The final `embed_aux` layer of AdaLayerNorm is zero-initialised (#2848).
- The stream-id (#2872) and corner-order (#3033) inputs to the decoder are fixed.
- Data-loader seeding has changed (#2976, #2977).

**Memory.** Stage 2 decodes 542,080 ERA5 targets per step, and stages 3–4 roll out 8 steps. These need GH200-class memory (96 GB): on 40 GB A100s they run out of memory even with FSDP.

## Data

The streams read these datasets, found through `data_paths` in your private config (the first entry that has the file wins):

- ERA5: `aifs-ea-an-oper-0001-mars-n320-1979-2024-1h-v2-with-era51.zarr`
- Operational analysis (stage 4 input): `aifs-od-an-oper-0001-mars-n320-2016-2025-6h-v1-for-single-v2.zarr`
- SYNOP: `observations-ea-ofb-0001-1979-2025-combined-surface-v5.zarr`
- IASI: `observations-ea-ofb-0001-{2007-2021-metop-a,2013-2023-metop-b,2019-2023-metop-c}-iasi-radiances-v1.zarr`
- AVHRR: `observations-file-2001-2023-eumetsat-avhrr-o256-v4.zarr`
- SEVIRI: `observations-file-2014-2024-seviri-o256-wegen-v3.zarr`
- GOES-16 ABI: `observations-file-2017-2024-abi-goes16-{IR,VIS}-o256-v2.zarr`
- Himawari AHI: `observations-file-{2015-2022-himawari8,2022-2024-himawari9}-{IR,VIS}-o256-v1.zarr`
