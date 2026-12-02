# Human Activity Recognition: completed experiments and results

## Status and evidence

The required comparison is complete: a HOG plus linear support vector machine, a genuinely fine-tuned ResNet-18 CNN, and a most-frequent dummy for context. The SVM C grid has four completed fits. The CNN head warm-up has three completed epochs; all four fine-tuning settings completed 15 epochs each. After validation-only selection, each selected model was fitted on all 12,600 original labeled training images and evaluated against the project's fixed 5,400-image best-effort test annotation file. The CNN's final full-data checkpoint and the final SVM are included in the ZIP. No unexecuted scores appear below.

The original test Parquet's `labels` field is placeholder zero for all 5,400 rows and was ignored. `annotation/test_manual_labels.csv` supplies the established test reference. It came from one model-assisted visual pass: 5,375 of 5,400 images were shown suggestions from an earlier frozen-ResNet embedding classifier, 1,251 suggestions were corrected, and 486 final labels remain marked uncertain. There was no independent second annotator. Therefore, **test scores are agreement with those annotations, not independently verified accuracy**, particularly for a ResNet-based model. Original-label validation scores are the strongest comparison of the two approaches. No source test image or established test annotation was used to select C, CNN hyperparameters, or training duration in this experiment.

## Data inspection and split

The original training set has 12,600 readable RGB images, exactly 840 in each of 15 classes. The original test set has 5,400 readable RGB images. There were no corrupt images in either source. Training widths range from 84 to 478 pixels; test widths from 84 to 467. Both height ranges are 84 to 318 pixels. The training audit found 111 extra exact byte copies and 38 additional perceptual-hash group merges. The test audit found 16 extra exact copies and 6 additional near-group merges. The checks detect exact SHA-256 matches and perceptual hashes within Hamming distance 6; they cannot identify every related photograph.

Seed 42 and `StratifiedGroupKFold` produced a common **10,080 fitting / 2,520 validation** split from the original training source. Every class contributes 672 fitting and 168 validation images. Detected related groups stay wholly within one partition. Both models and all CNN settings use `results/split_indices.csv`. The primary test denominator is the fixed 5,400 images. A separate overlap-screened comparison excludes 131 exact or near train/test matches, yielding **5,269** annotated test images. This extra comparison does not replace the primary full-test result. Source file hashes, image-index alignment, and class mapping are in `results/data_protocol.json`.

## Model A: HOG plus linear SVM

The pipeline corrects EXIF orientation, converts to RGB, resizes to 64 by 64, converts to grayscale, and computes 1,764 HOG features using nine orientations, 8 by 8 pixel cells, 2 by 2 cell blocks, and L2-Hys block normalization. A `StandardScaler` learns only from fitting examples. `SGDClassifier(loss="hinge", penalty="l2")` implements a linear one-vs-rest SVM. Its regularization uses `alpha = 1 / (C × fitting_count)`; smaller C means stronger L2 regularization. HOG block normalization is separate from classifier regularization. Two slower `LinearSVC` pilot fits are retained in `results/linearsvc_pilot.csv` but did not enter the actual SGD grid.

All four SVM candidates converged. Selection used validation macro-F1, then accuracy. Fitting times include fit and validation prediction; feature extraction is cached separately.

| C | Validation n | Accuracy | Macro-F1 | Fit and validation time | Converged |
|---:|---:|---:|---:|---:|---|
| **0.01** | 2,520 | **0.2520** | **0.2480** | 90.0 s | Yes |
| 0.1 | 2,520 | 0.2226 | 0.2207 | 75.2 s | Yes |
| 1 | 2,520 | 0.2004 | 0.1996 | 100.1 s | Yes |
| 10 | 2,520 | 0.1913 | 0.1904 | 101.2 s | Yes |

The selected **C=0.01** pipeline was refitted on all 12,600 original training images and saved as `checkpoints/final_svm.joblib`. Its final training accuracy was **0.5208** and macro-F1 **0.5180**. The selected fitting-partition model's original-label validation accuracy was **0.2520** and macro-F1 **0.2480**. The final model's full annotated-test agreement was **0.2544 accuracy** and **0.2492 macro-F1** (n=5,400); excluding detected train/test overlaps gave **0.2473** and **0.2423** (n=5,269). The training-to-validation gap suggests that HOG edge features and this linear boundary do not generalize well to the action scenes. The SVM's weakest validation F1 values were texting 0.122, listening_to_music 0.124, and sitting 0.139; its strongest were eating 0.374 and cycling 0.354.

## Model B: fine-tuned ResNet-18 CNN

The CNN starts with ImageNet-1K V1 ResNet-18 weights and a freshly initialized 15-output head. Inputs are EXIF-corrected and RGB-converted, then transformed with the pretrained weights' prescription: shorter-side resize 256, center crop 224 by 224, tensor scaling to `[0,1]`, and RGB normalization by means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`. No image augmentation was used. The three-epoch head warm-up trained **7,695 parameters** with SGD, head learning rate 0.01, momentum 0.9, and weight decay 0.0001; the pretrained backbone was frozen.

Every fine-tuning configuration restored that same warm-up checkpoint, reset seed 42, created a fresh optimizer, and trained `layer4` plus the head for **15 epochs**. Earlier convolutional layers remained frozen. Fine-tuning trained **8,401,423 parameters** with batch size 32 and momentum 0.9. The `layer4` learning rate was one tenth of the head rate. All BatchNorm running means and variances remained fixed in evaluation mode, including those in trainable `layer4`. Weight decay, when nonzero, applied to all trainable optimizer-group tensors, including bias and normalization affine tensors. Raw class scores entered multiclass cross-entropy; the logged training and validation cross-entropy excludes the weight-decay penalty.

Frozen layers through `layer3` were evaluated once and cached in a memory-mapped local file, while `layer4` and the head still received gradients and updated each mini-batch. `results/layer3_cache_verification.json` records matching full-model and cached scores on a full batch. Per-configuration verification JSON files confirm nonzero `layer4` gradients, changed `layer4` convolution and head weights, unchanged earlier convolution and BatchNorm running statistics, and no changes during validation.

Best checkpoints were selected by validation macro-F1, then lower validation cross-entropy, then earlier epoch. Every configuration's final epoch is separately retained. The first three stage-two epochs were initially run on CPU; the final full 15-epoch comparison was restarted from the common warm-up checkpoint on the GPU, so this table contains only the complete GPU runs.

| Setting | Head LR | `layer4` LR | Weight decay | Best epoch | Best validation accuracy | Best validation macro-F1 | Final-epoch macro-F1 | 15-epoch time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.001 | 0.0001 | 0 | 14 | 0.6988 | 0.7006 | 0.6875 | 172.9 s |
| 1 | 0.001 | 0.0001 | 0.0001 | 14 | 0.6976 | 0.6995 | 0.6872 | 181.3 s |
| **2** | **0.01** | **0.001** | **0** | **8** | **0.7345** | **0.7356** | 0.7316 | 180.7 s |
| 3 | 0.01 | 0.001 | 0.0001 | 8 | 0.7345 | 0.7354 | 0.7297 | 185.7 s |

At the selected setting 2 checkpoint, training-evaluation accuracy was **1.0000**, validation accuracy **0.7345**, validation macro-F1 **0.7356**, and validation cross-entropy **1.5217**. The training/validation accuracy gap was **26.55 percentage points**. Validation macro-F1 improved through epoch 8 and then did not exceed that checkpoint during the remaining seven epochs, so no extension was warranted. Settings 2 and 3 differed by only **0.0002 macro-F1** in this one run; this does not establish that zero weight decay is reliably better. Higher learning rates led the lower-rate settings under the shared budget. The rising validation loss alongside near-perfect training accuracy suggests overfitting and increasingly confident errors.

The selected CNN was reinitialized from the original ImageNet weights with a fresh head, warmed up on all 12,600 labeled training images for three epochs, then fine-tuned on all 12,600 with setting 2 for the selected **eight epochs**. The final checkpoint is `checkpoints/final_cnn.pt`. Its final training accuracy and macro-F1 were both **1.0000**. On the fixed 5,400-image annotated test set, agreement was **0.7517 accuracy** and **0.7495 macro-F1**. On the additional 5,269-image overlap-screened comparison it was **0.7493** and **0.7481**. The full-test figures may reflect annotation errors or annotation-model influence; they are not a ground-truth benchmark. One visually plausible example of a mistaken test reference appears in the saved example gallery: test image 1792 shows a sleeping child, while the annotation says laughing.

The selected validation checkpoint's strongest class F1 values were cycling 0.961, sleeping 0.829, and eating 0.828; its weakest were calling 0.588, sitting 0.606, and texting 0.634. Frequent validation confusions included texting or listening_to_music predicted as calling. Full per-class reports, confusion matrices, original-index predictions, and example images are saved in `results/` and `plots/`.

## Comparison on the same validation set

The first table compares models on the exact same **2,520 original-label validation images**. The head warm-up is a diagnostic reference; the dummy is a context baseline. The CNN row is the validation-selected fine-tuning checkpoint, while test rows below come from a fresh full-data refit.

| Model | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| Most-frequent dummy | 0.0667 | 0.0083 |
| HOG + selected linear SVM | 0.2520 | 0.2480 |
| Frozen ResNet-18 backbone + trained head | 0.6254 | 0.6284 |
| **Fine-tuned ResNet-18 `layer4` + head** | **0.7345** | **0.7356** |

Fine-tuning improved accuracy over the head warm-up by **10.91 percentage points** and macro-F1 by **0.1072**. It exceeded the SVM by **48.25 percentage points** in accuracy and **0.4876** in macro-F1 on this common validation set. The best warm-up checkpoint had 0.6254 accuracy and 0.6284 macro-F1. The SVM improved over the most-frequent dummy but remained far below the CNN, consistent with handcrafted edge features missing scene context and object cues that pretrained convolutional features can use.

The following test figures use the fixed **5,400 best-effort model-assisted annotations** and final full-data models. They should be presented as annotation agreement.

| Model | Full-test agreement accuracy | Full-test agreement macro-F1 |
|---|---:|---:|
| Most-frequent dummy | 0.0656 | 0.0082 |
| HOG + linear SVM | 0.2544 | 0.2492 |
| **Fine-tuned ResNet-18** | **0.7517** | **0.7495** |

`results/model_comparison.csv` supplies training, validation, full-test, and overlap-screened scores with sample counts and label source on every row. `results/selected_hyperparameters.csv` records the selected settings; `results/cnn_epoch_logs.csv`, `results/cnn_configuration_results.csv`, `results/svm_grid.csv`, and `results/cnn_training_time_summary.csv` preserve the experiment details behind the tables.

## Environment, obstacles, and remaining work

The run used Windows 11, Python 3.13.5, an NVIDIA GeForce RTX 3050 Laptop GPU, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130, and the other versions in `results/experiment_environment.json`. The original head warm-up was done with CPU PyTorch; the full fine-tuning grid and final refit used the CUDA build. The original CPU-only package made a 60-epoch grid expensive. Installing matching official CUDA wheels and verifying a cached frozen-`layer3` computation reduced measured fine-tuning epochs to about 11–13 seconds, excluding one-time feature extraction and cache creation. The four full grid runs took 172.9, 181.3, 180.7, and 185.7 seconds of logged epoch time. The final full-data head optimization took 1.1 seconds using cached original-weight embeddings, and its eight fine-tuning epochs took 77.9 seconds; those times also exclude cache preparation and final test inference.

The main evaluation limitation is the model-assisted, partly uncertain test reference. Exact and near-duplicate screening found 131 train/test overlaps and cannot guarantee removal of every related image. A single seed cannot measure variability, particularly given the near tie between the top two CNN settings. The next useful study would independently review a sample of test labels without model suggestions, then repeat the selected CNN training under another seed. Controlled augmentation or regularization experiments could address the large training/validation gap. No additional test-driven tuning was performed.

In plain language: HOG turns local brightness-gradient directions into numbers; the SVM learns linear separating boundaries from those numbers, with C controlling its regularization. Pretraining supplies filters learned from ImageNet. Freezing keeps early filters fixed; fine-tuning updates `layer4` filters on this dataset. Learning rate sets update size and weight decay discourages large parameters. Cross-entropy measures multiclass prediction error from raw scores. Macro-F1 averages each class's F1 equally so weak classes remain visible. See `IMPLEMENTATION_EXPLANATION.md` for the code-level account.
