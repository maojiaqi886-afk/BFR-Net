# Release readiness and reproducibility

This file separates implementation completion from validation of historical results.

## Implemented

- Shared training entry for two datasets, with explicit paper training settings.
- BFSA + FAR and baseline/BFSA-only/FAR-only model definitions.
- FAR schedule at every epoch; scalar auxiliary loss added once, errors fail visibly.
- Training-only FAR, inference branch bypass, stable import paths for checkpoints.
- Standard/class-wise AP, COCO scale AP, three-seed summary/permutation test.
- GPU benchmark, ONNX export, environment recording, smoke test and basic checks.
- Dependency constraints, license, source attribution, Git ignore rules.

## Still required from the authors/server

1. **Complete framework source or exact server revision.** The supplied 12 server files
   reference support code not included in that upload. Local 8.3.218-identifying source
   supplies those dependencies for this candidate. Full compatibility requires testing
   and/or replacement by the actual server source.
2. **Actual data YAMLs and original split lists**, with confirmed class ID order.
   The templates use manuscript category order, not recovered server ID mappings.
   Record original-image -> crop -> subset mapping to verify leakage prevention.
3. **Pretrained checkpoint identity** (file/hash/source) and final result checkpoints,
   args.yaml, results.csv and console logs for both datasets. Checkpoints may be used
   privately for verification; their public distribution is a separate choice.
4. **Actual environment export** (Python, pip freeze, PyTorch/torchvision/CUDA/cuDNN).
   The manuscript runtime and installation constraints do not replace a lockfile.
5. **Historical evaluation scripts/settings**, particularly standard AP confidence/NMS,
   optimizer selection, effective learning rate, benchmark inputs, and the original
   scale-AP conversion. Code here implements a documented protocol; it cannot prove
   what was used in earlier experiments.
6. **Verification in the original server environment**, including real-data training
   comparison as necessary and GPU measurements. Local CPU smoke, synthetic short
   train/val, checkpoint reload, evaluation and ONNX export/inference passed (see
   VALIDATION.md); these do not validate paper accuracy or hardware timing. Current
   code changes affect optimization and inference behavior.

## Important correspondence issues

- Supplied FAR scheduler used 30/300 and peak ratio 0.7, unlike the manuscript's
  20/200 and peak 1.0. Its update was outside the parent's epoch loop.
- Supplied DetectFR executed FAR during inference; this candidate bypasses it.
- Supplied loss added one scalar to a multi-component detection loss vector and
  silently dropped FAR on exceptions. This candidate sums detection components first
  and adds FAR once, with explicit failure on a broken auxiliary path.
- The server script specifies optimizer=auto. In the included trainer, automatic
  optimizer selection may override lr0/momentum. Verify the actual training logs before
  equating configured lr0 with the effective optimizer learning rate.
- Current measured inference GFLOPs for six classes are 6.6371968 (rounded 6.6)
  for BFR-Net, with FAR bypassed. This does not equal the manuscript's self-built
  table value 6.7. The baseline measures 6.325248 (rounded 6.3). Check the original
  profiling script/version and whether the auxiliary branch was included; do not
  force a reported GFLOPs value by changing an implementation or hardcoding output.

Do not describe these corrections as proof that old runs used the revised behavior.
Do not present old reported scores as freshly reproduced scores.

## Before publishing

- Complete the required server verification; record the results, do not mark them passed by assumption.
- Resolve class order and provide exact split lists where sharing is authorized.
- Add publication title/authors/citation and real code/data availability statements.
- Decide whether checkpoints/data will be shared and add actual links only when available.
- Create the GitHub repository, upload this source, then record its real URL/release tag.
