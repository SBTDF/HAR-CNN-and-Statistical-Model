# Controlled CNN generalization follow-up

## Scope and evaluation boundary

This follow-up preserves the existing 10,080-image fitting / 2,520-image validation split, its duplicate groups, the original HOG + SVM statistical baseline, and the original CNN results and checkpoints. All new parameter updates used the fitting partition; all checkpoint selection used the existing validation partition. The 5,400-image source test set and its established annotations were not used for any follow-up model selection or new scoring. The original model remains the saved final model. Every completed run is logged in `results/experiment_table.csv` and `EXPERIMENT_LOG.md`; the resource-interrupted run is identified separately in `results/interrupted_runs.csv`.

## What the code does

`followup_augmentation.py` defines training-only transforms and saves a sample gallery. The mild treatment resizes to 256, center crops to 256 square, randomly crops a 224 square region, and flips horizontally with probability 0.5. Flip-only and crop-only runs isolate those components. RGB conversion and EXIF correction happen in the shared data loader. Pixel scaling and channel normalization use the ImageNet-pretrained ResNet-18 weights' prescribed values. Validation and deterministic fitting evaluation use the weights' standard resize-256 / center-crop-224 transform.

`followup_experiments.py` loads the same pretrained ResNet-18 architecture and the seed-42 original head warm-up checkpoint. Seeds 43 and 44 receive their own three-epoch head warm-ups. It freezes the early backbone and all BatchNorm running statistics. For augmented training, it transforms raw fitting images anew each pass and computes frozen early-layer features for each batch; the fixed cached `layer3` activations are used only for deterministic evaluation. It updates `layer4` and the 15-class head with momentum SGD. Optional weight decay, dropout, and learning-rate scheduling are explicit arguments. The ordinary fit and validation cross-entropy, accuracy, and macro-F1 are evaluated with the same deterministic preprocessing and dropout disabled. The online augmented training loss is logged separately. The script asserts that `layer4` receives gradients while frozen early weights and BatchNorm running means remain unchanged.

The best checkpoint is selected by validation macro-F1, then lower validation cross-entropy, then earlier epoch. Each configuration has a maximum of 25 fine-tuning epochs and stops after five consecutive epochs without validation macro-F1 improvement. These rules were fixed before evaluating the candidates. Per-class validation metrics, confusion matrices, predictions, and learning curves are saved for each completed run. `followup_analysis.py` compares each run to the preserved original CNN setting. `followup_seed_summary.py` is provided to produce matched-seed individual scores, means, sample standard deviations, and paired differences when the repeats can be run. `followup_verify.py` checks original hashes, run limits, checkpoint selection, saved predictions, and ZIP integrity without reading test scores.

## Original comparison setting

The preserved original CNN selected epoch 8 of a 15-epoch fine-tuning search, with head learning rate 0.01, `layer4` learning rate 0.001, and weight decay 0. Its validation accuracy was **0.734524**, macro-F1 **0.735562**, and ordinary cross-entropy **1.521692**. Deterministic fitting accuracy was **1.000000**, a **0.265476** fitting/validation accuracy gap. This is a fixed historical result, not an estimate produced by the new runner. The HOG + SVM model remains the project statistical baseline; it was not retrained for this CNN generalization study.

## Reproduction

The measured environment was Windows 11, Python **3.13.5**, PyTorch **2.14.1+cu130**, Torchvision **0.29.1+cu130**, scikit-learn **1.8.0**, NumPy **2.4.2**, Pillow **12.1.1**, and an **NVIDIA GeForce RTX 3050 Laptop GPU** with CUDA runtime **13.0**. The optimizer is momentum SGD with batch size **32**; the seed, rates, weight decay, dropout, and schedule are saved in each run's config JSON. The full package list is in the root `requirements.txt`, and the captured machine settings are in `results/experiment_environment.json`.

Run from the project root after downloading the dataset and generating the original split, warm-up checkpoint, and deterministic feature cache as described in the root README. The following commands regenerate the gallery, unaugmented control, and all nine completed candidate settings. Each command uses the default 25-epoch cap and five-epoch patience.

```powershell
..\.venv\Scripts\python.exe followup_augmentation.py
..\.venv\Scripts\python.exe followup_experiments.py --id baseline_seed_42 --augmentation none --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id mild_aug_42 --augmentation mild --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id flip_only_42 --augmentation flip_only --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id crop_only_42 --augmentation crop_only --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id mild_plateau_42 --augmentation mild --schedule plateau --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id mild_plateau_wd001_42 --augmentation mild --schedule plateau --weight-decay 0.001 --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id mild_plateau_dropout02_42 --augmentation mild --schedule plateau --dropout 0.2 --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id mild_plateau_dropout02_wd001_42 --augmentation mild --schedule plateau --dropout 0.2 --weight-decay 0.001 --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id mild_combo_lr0003_42 --augmentation mild --schedule plateau --dropout 0.2 --weight-decay 0.001 --backbone-lr 0.0003 --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id mild_combo_dropout05_42 --augmentation mild --schedule plateau --dropout 0.5 --weight-decay 0.001 --seed 42
```

Use `--resume` with the same ID and arguments to resume an interrupted run. Completed IDs are protected from accidental overwrite. The ZIP includes the selected strongest new validation checkpoint and the interrupted control's latest checkpoint at epoch 11; other `*_latest.pt` files are omitted. To resume the interrupted control, run `..\.venv\Scripts\python.exe followup_experiments.py --id mild_dropout05_wd0_42 --augmentation mild --schedule plateau --dropout 0.5 --weight-decay 0 --seed 42 --resume`. Source test images, annotation labels, and full-data final CNN fitting are outside this follow-up workflow.

## Results and recommendation

Nine controlled candidates are complete. The full CSV table includes settings, best epochs, fitting/validation metrics, total logged epoch time, and all completed unsuccessful runs. The original baseline is the preserved historical run; the unaugmented `baseline_seed_42` control is a separate stochastic trajectory at the longer 25-epoch cap. Candidate 10 was interrupted after epoch 11 because of the hardware slowdown and is not in the completed-results table below.

| Setting, seed 42 | Best epoch | Val. accuracy | Val. macro-F1 | Val. cross-entropy | Fit accuracy |
|---|---:|---:|---:|---:|---:|
| Original CNN, preserved | 8 / 15 | 0.7345 | 0.7356 | 1.5217 | 1.0000 |
| Unaugmented 25-epoch control | 8 / 13 | 0.7294 | 0.7298 | 1.5396 | 1.0000 |
| Crop + flip | 23 / 25 | 0.7448 | 0.7460 | 1.3655 | 0.9969 |
| Flip only | 18 / 23 | 0.7405 | 0.7415 | 1.5904 | 1.0000 |
| Crop only | 20 / 25 | 0.7393 | 0.7395 | 1.5099 | 0.9995 |
| Crop + flip, scheduled rates | 21 / 25 | 0.7492 | 0.7508 | 1.3781 | 0.9991 |
| Above + weight decay 0.001 | 15 / 20 | 0.7488 | 0.7495 | 1.1381 | 0.9931 |
| Crop + flip, schedule, dropout 0.2 | 16 / 21 | 0.7560 | 0.7569 | 1.1113 | 0.9908 |
| Above + weight decay 0.001 | 24 / 25 | 0.7619 | 0.7629 | 1.1127 | 0.9971 |
| Above + backbone rate 0.0003 | 19 / 24 | 0.7397 | 0.7425 | 0.9572 | 0.9570 |
| Above + dropout 0.5, backbone rate restored | 17 / 22 | **0.7690** | **0.7698** | **0.8992** | 0.9659 |

The combined crop-and-flip treatment improved over either component by itself in seed 42. The unaugmented longer-cap control stopped at epoch 13, so extending the cap alone did not reproduce the gain in that stochastic run. Scheduling and dropout added further validation gains. Weight decay alone with the schedule lowered ordinary validation loss but missed the macro-F1 leader. The later combination of dropout and weight decay improved macro-F1 by 0.0060 over dropout alone, illustrating a possible interaction; it peaked only at epoch 24, so the repeated validation checkpoint search deserves caution.

The smaller backbone rate lowered fitting performance but also validation accuracy and macro-F1, so its reduced gap was not a gain. Increasing dropout from 0.2 to 0.5, with the leading weight decay and schedule held fixed, raised validation macro-F1 by **0.0069** and cut ordinary cross-entropy by **0.2135**. At the current seed-42 best checkpoint, the fitting/validation accuracy gap is **0.1968**, smaller than the original **0.2655** while validation accuracy increased by **3.45 percentage points**. Fitting accuracy is still **0.9659** and fitting cross-entropy **0.1272**, versus validation cross-entropy **0.8992**. There is still overfitting. The gain is a measured validation result, not evidence of better performance on the protected source test set. The selected candidate improved validation F1 for 14 of 15 classes relative to the original checkpoint; the largest gains were calling (+0.0671), laughing (+0.0542), and using_laptop (+0.0503), while cycling fell slightly (-0.0050). `results/selected_class_comparison.csv`, `plots/selected_class_f1_change.png`, the candidate's per-class CSV, and its confusion matrix contain the full class-level evidence.

The scheduler run's logged time includes an execution-host pause during its final epoch. Its 8,095.8-second log total must not be compared as active training time to other runs. Individual epoch logs preserve the anomaly transparently. Repeated tuning on one validation partition can overfit the validation score; the 0.002 threshold is only a search rule, not a significance test.

## Resource interruption and seed evidence

Candidate 10 removed weight decay from the dropout-0.5 setting but **did not complete**. Its last fully saved epoch was 11; its best *interim* validation macro-F1 was **0.7469 at epoch 8**. It must not be compared as a completed 25-epoch candidate because earlier successful settings peaked as late as epoch 24. Its first four epochs took about 42 seconds each, then epochs 6–10 took 155–191 seconds, and epoch 11 took **486 seconds** with the GPU at **87–88°C**. The experiment was stopped after epoch 11, and its exact config, epoch log, interruption record, and resumable checkpoint are included. No results are invented for later epochs.

The planned matched-seed runs for seeds 43 and 44 were **not run**. At this machine's sustained pace, two further augmented repeats and their unaugmented controls were not practical in this session. Consequently there are no three-seed means or standard deviations, and the apparent improvement may reflect seed-42 luck or repeated validation selection. `followup_seed_summary.py` is available for a future run; it will refuse to summarize unless all six matched-seed summaries exist.

## Model recommendation and remaining work

**Keep the existing final CNN checkpoint for now.** The strongest new seed-42 validation setting is crop + flip, scheduled learning rates, dropout 0.5, and weight decay 0.001, with the best epoch at 17. It improved validation macro-F1 from **0.7356 to 0.7698** and accuracy from **0.7345 to 0.7690**, with lower validation cross-entropy. That is a promising validation result and a good model to discuss in the presentation. The gain has not been replicated across seeds, and this follow-up did not refit the setting on all labeled training images or score the fixed source test annotations. Replacing `checkpoints/final_cnn.pt` now would mislabel a validation checkpoint as the full-data final model.

When resources allow, resume or close the interrupted control, run the original setting and the selected new setting on seeds 43 and 44 using the same split and 25-epoch/early-stopping rules, then execute `followup_seed_summary.py --candidate-prefix mild_combo_dropout05`. Compare individual paired differences as well as mean and sample standard deviation. If the improvement holds, refit the selected configuration on all 12,600 labeled training images using a duration chosen from validation runs and evaluate the fixed source test reference once, acknowledging its model-assisted annotation limitations. Further error analysis should examine the remaining hard classes and whether CNN fine-tuning beyond `layer4` helps without making overfitting worse. No test evaluation was performed in this follow-up.

```powershell
..\.venv\Scripts\python.exe followup_experiments.py --id baseline_seed_43 --augmentation none --seed 43
..\.venv\Scripts\python.exe followup_experiments.py --id mild_combo_dropout05_43 --augmentation mild --schedule plateau --dropout 0.5 --weight-decay 0.001 --seed 43
..\.venv\Scripts\python.exe followup_experiments.py --id baseline_seed_44 --augmentation none --seed 44
..\.venv\Scripts\python.exe followup_experiments.py --id mild_combo_dropout05_44 --augmentation mild --schedule plateau --dropout 0.5 --weight-decay 0.001 --seed 44
..\.venv\Scripts\python.exe followup_seed_summary.py --candidate-prefix mild_combo_dropout05
```
