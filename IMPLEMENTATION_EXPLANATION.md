# Implementation explanation

This self-contained document explains the code, hyperparameter selection, measured training/validation/test performance, baseline comparison, environment, and obstacles for the Human Activity Recognition project. `README.md` has reproduction commands, and `TRAINING_RESULTS.md` gives a longer analysis. The original dataset has 15 action classes, 12,600 labeled training images, and 5,400 test images whose supplied numeric labels are placeholders. The project's established `annotation/test_manual_labels.csv` supplies a best-effort test reference. Those labels came from one model-assisted visual pass, so test scores measure agreement with those annotations rather than independently established accuracy.

## 1. Code map and execution order

| File | Responsibility |
|---|---|
| `download_data.py`, `download_test_for_annotation.py` | Download the original train and test Parquet files. They do not generate replacement labels. |
| `har_data.py` | Declare the 15-class integer mapping; audit training images; group exact and visually similar images. |
| `prepare_data.py` | Check test-image and annotation alignment, detect train/test overlap, and save the common fitting/validation split. |
| `statistical_model.py` | Compute HOG vectors; search the linear SVM regularization parameter; refit the winner; evaluate the SVM and dummy. |
| `cnn_model.py` | Train the ResNet-18 head warm-up and the four `layer4` fine-tuning configurations; save epoch logs and checkpoints. |
| `run_full_grid.py` | Run or resume all four CNN settings through their equal 15-epoch budgets. |
| `evaluate_validation.py` | Re-evaluate saved CNN checkpoints on the original-label validation images; save predictions, classification reports, and confusion matrices. |
| `final_cnn.py` | Select a CNN setting from completed validation runs, start a fresh full-data fit, and evaluate the fixed test set once. |
| `build_comparison.py`, `capture_environment.py` | Combine measured model scores into one table and record the software and hardware environment. |
| `make_figures.py`, `make_examples.py` | Create charts and image galleries from recorded results. |
| `make_notebook.py`, `package_project.py`, `verify_project.py` | Build the executed notebook, final ZIP, and consistency checks. |

The `results/` folder contains numeric evidence. `plots/` contains figures. `checkpoints/` contains trained weights. `results/split_indices.csv` is the source of truth for every model's fitting and validation membership.

## 2. Dataset inspection and label alignment

`har_data.training_audit()` reads the original train Parquet in source row order. Each image is opened and fully decoded with Pillow. It records the source row index, numeric class, class name, width, height, color mode, SHA-256 of the encoded bytes, and perceptual hash. An exception becomes an error record rather than a silently skipped image. The audit saves class counts and dimension counts as CSV, plus a class chart and one sample from each class. `prepare_data.py` performs the same decode and metadata checks on the original test Parquet, verifies that its supplied labels are all placeholder zero, and checks that the annotation CSV contains exactly indices 0 through 5,399 in the same order.

The class order is fixed in `har_data.LABELS`, with `calling=0` through `using_laptop=14`. The code verifies that every original training class has 840 images. The CSV label names are mapped back to these integers for test scoring. `results/data_protocol.json` stores SHA-256 hashes for the downloaded Parquet files and finalized annotation CSV, which helps detect accidental substitution or row reordering.

## 3. Duplicate detection and common split

An exact duplicate has the same SHA-256 encoded image bytes. A near duplicate has a 63-bit perceptual hash within Hamming distance 6. The perceptual hash converts to grayscale, resizes to 32 by 32 pixels, takes the low-frequency 8 by 8 discrete cosine transform coefficients, omits the constant coefficient, and compares the remaining coefficients with their median. `group_near_duplicates()` joins exact and near matches into connected groups, even when a chain contains more than two images. The seven hash bands limit candidate comparisons. This is a practical visual-similarity screen, not a guarantee of finding every related photograph.

`prepare_data.py` uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` and takes one fold as validation. The resulting saved split has 10,080 fitting and 2,520 validation images, with 672 and 168 images per class. A detected duplicate group cannot cross the boundary. Both models read the same original indices from `results/split_indices.csv`. The 5,400 test images stay outside fitting and model selection. `results/test_train_overlap.csv` separately records exact and near train/test matches; the primary test report retains all 5,400 images, and an additional report excludes detected overlaps.

## 4. Statistical model: HOG and linear SVM

`statistical_model.hog_features()` corrects EXIF orientation, converts every image to RGB, resizes to 64 by 64 pixels, converts to grayscale, then extracts Histogram of Oriented Gradients features. The settings are 9 gradient directions, 8 by 8 pixel cells, 2 by 2 cell blocks, and `L2-Hys` block normalization. An image has 8 by 8 cells and 7 by 7 overlapping block positions. Each block contributes 2 by 2 by 9 values, so the final vector has `7 × 7 × 2 × 2 × 9 = 1,764` values. Pixel gradients represent local brightness changes; their direction counts describe edges and rough shape. The HOG vectors are cached as `.npy` files for reproducibility and speed.

`statistical_model.model()` builds a scikit-learn pipeline: `StandardScaler` followed by `SGDClassifier(loss="hinge", penalty="l2")`. The hinge loss and L2 penalty implement a linear support vector machine. The classifier uses one-vs-rest multiclass handling, learning one decision boundary for each action against the other actions. `StandardScaler` learns feature means and scales from fitting examples only; validation and test examples use those same learned values. This prevents scaling information from leaking into model selection.

The searched values are `C = [0.01, 0.1, 1, 10]`. For the stochastic hinge-loss implementation, `alpha = 1 / (C × fitting_count)`. A smaller C gives stronger coefficient regularization. Every candidate is fitted on the same 10,080 images and measured on the same 2,520 validation images. Validation macro-F1 selects C; validation accuracy breaks a tie. The code records fitting time, convergence warnings, solver settings, and both scores. It excludes a candidate that emitted a convergence warning. After selection, the SVM pipeline is fitted afresh on all 12,600 original training images and saved as `checkpoints/final_svm.joblib`. HOG's block normalization controls feature representation; SVM L2 regularization controls coefficient size. They are separate operations.

The dummy uses `DummyClassifier(strategy="most_frequent")`. It always predicts one fitting-set class and provides a context baseline. Because the original training classes are balanced, the class chosen under a tie is the first class in integer order. The dummy is not the required statistical model.

## 5. CNN architecture and preprocessing

`cnn_model.make_model()` loads torchvision `resnet18` with `ResNet18_Weights.IMAGENET1K_V1`. The original 1,000-class final fully connected layer is replaced with a freshly initialized 15-output linear layer. The model's convolutional filters produce spatial feature maps; ReLU applies `max(0, x)` and pooling summarizes nearby responses. The final layer produces one raw score for each action.

`ResNet18_Weights.IMAGENET1K_V1.transforms()` supplies the prescribed inference preprocessing: resize the shorter image side to 256, center crop to 224 by 224, convert pixel values to a tensor in `[0,1]`, then normalize RGB channels by means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`. The loader first corrects EXIF orientation and converts to RGB. No augmentation is used in this initial controlled comparison. `results/cnn_preprocessing.json` records the actual constants and runtime environment.

The head warm-up freezes every pretrained backbone parameter and trains only the new linear layer for three epochs. It uses mini-batch SGD with learning rate 0.01, momentum 0.9, and weight decay 0.0001. Because the frozen backbone is in evaluation mode, its 512-dimensional outputs can be cached without changing the head's training computation. This stage trains 7,695 parameters and is preparation for fine-tuning.

Each fine-tuning configuration loads the same saved warm-up weights. The code then makes `layer4` and the 15-class head trainable while leaving earlier convolutional layers frozen. It resets the random seed and creates a new optimizer for every configuration, so both initial model state and momentum state are comparable. Fine-tuning has 8,401,423 trainable parameters. The four combinations use head learning rate 0.001 or 0.01, `layer4` learning rate one tenth of that, and weight decay 0 or 0.0001. Batch size is 32 and momentum is 0.9. Every BatchNorm module remains in evaluation mode during training so its running mean and variance stay fixed at pretrained values; trainable `layer4` affine parameters can still receive gradients.

For the full grid, `cnn_model.layer3_cache()` computes the output of the frozen layers through `layer3` once for every training image. These layers use fixed weights, fixed BatchNorm statistics, and deterministic preprocessing, so their outputs represent the same computation on every epoch. The memory-mapped cache is only an execution shortcut: `trainable_forward()` still runs `layer4` and the head with gradients and optimizer updates. Before training, the script compares full-model scores with scores from cached inputs on a full batch and requires matching predicted classes plus small maximum feature and score differences. It saves the measured differences in `results/layer3_cache_verification.json`. GPU convolution arithmetic can differ slightly across calls. Since the cache uses no activity labels to fit a transform or change weights, it does not transfer validation labels into training.

The model outputs raw scores to PyTorch's cross-entropy loss. Do not apply softmax before cross-entropy because that loss already handles the needed normalization internally. Softmax is useful later to display probabilities summing to one. Backpropagation calculates parameter gradients from the loss, and SGD updates the trainable parameters. Momentum carries some of the previous update direction. Weight decay discourages large parameters. In this implementation it applies to all trainable tensors in each optimizer group, including bias and BatchNorm affine tensors when nonzero. The logged cross-entropy excludes the weight-decay term, so training and validation loss plots have the same loss definition.

`cnn_model.metrics()` switches to evaluation mode and uses `torch.inference_mode()`. It measures loss and predictions without changing weights or running statistics. The first training pass's online loss is logged separately from training accuracy measured afterward in evaluation mode. For each epoch the CSV records stage, epoch, learning rates, weight decay, online training cross-entropy, training-evaluation cross-entropy and accuracy, validation cross-entropy and accuracy, validation macro-F1, and elapsed seconds. The best checkpoint is chosen by validation macro-F1, then lower validation cross-entropy, then earlier epoch. The final epoch is also retained in the log.

`results/cnn_grid_*_verification.json` checks that `layer4` has a nonzero gradient, that a `layer4` convolution tensor and the new head change, that an earlier frozen convolution tensor and BatchNorm running mean do not change, and that validation changes neither weights nor running statistics. These checks establish actual convolutional fine-tuning rather than training only a classifier head.

## 6. Model selection, final fitting, and scoring

Validation contains original training labels, so it is the main source for selecting C, CNN learning rates and weight decay, and the CNN checkpoint duration. Each CNN configuration has the same warm-up starting point and the same split and evaluation procedure. The selected CNN is reinitialized from the original ImageNet weights with a fresh head, warmed up on all 12,600 labeled training images, and fine-tuned on all 12,600 with the validation-selected setting and duration. The test set is then scored once. The saved validation CNN checkpoint and the final full-data CNN are different trained models; their scores belong to different partitions.

Accuracy is the fraction of correct predictions. For each class, precision is correct predictions among images predicted as that class, recall is correct predictions among images assigned that reference class, and F1 is their harmonic mean. Macro-F1 averages the 15 class F1 values equally. A confusion matrix counts every reference/predicted class pair and shows which activities are confused. The scripts save per-class tables, confusion CSV and PNG files, and predictions with original image indices. Example galleries show correct and incorrect predictions.

The test label provenance matters. The annotations were assigned in one visual pass, mostly with suggestions from a frozen ResNet embedding classifier trained on an earlier partition. The assistant corrected some suggestions, but 486 final labels remain marked uncertain. There was no independent second annotator. Therefore, especially for the ResNet-based CNN, test agreement may be optimistic or otherwise biased. The original-label validation figures are the clearest independent comparison between model approaches. Detected train/test image overlap is reported separately and also limits the full-test interpretation.

## 7. Reproducing and answering implementation questions

Run the scripts in the order in `README.md`; the notebook executes a readout of the saved results and can optionally rerun the full pipeline. Download the original data before recomputing features. The annotation CSV is part of this project and must remain in source row order. Do not replace it with the placeholder test labels from the dataset.

For questions about inspection, point to the image audit CSV and the SHA-256/pHash grouping code. For preprocessing, point to `hog_features()` and `make_model()` plus `Images.__getitem__()`. For model building, point to `model()` for the SVM, and the freeze/unfreeze loops in `warmup()` and `fine_tune()` for ResNet. For evaluation, point to the shared split CSV, `save_report()`, `evaluate_validation.evaluate()`, and `final_cnn.report()`. The exact rounded findings are below and the full-precision values are in the CSVs; do not treat the model-assisted test annotations as verified ground truth.

## 8. Hyperparameter search and selected settings

The SVM search fitted each C value on the same 10,080 fitting images and evaluated it on the same 2,520 original-label validation images. The primary selection score was macro-F1, with accuracy used only to break a tie. All four fits converged. `results/svm_grid.csv` stores the unrounded scores, fitting times, and convergence flags.

| SVM C | Validation accuracy | Validation macro-F1 | Fit and validation time |
|---:|---:|---:|---:|
| **0.01** | **0.2520** | **0.2480** | 90.0 s |
| 0.1 | 0.2226 | 0.2207 | 75.2 s |
| 1 | 0.2004 | 0.1996 | 100.1 s |
| 10 | 0.1913 | 0.1904 | 101.2 s |

The selected value is **C=0.01**. In this implementation it corresponds to `alpha = 1/(C × fitting_count)`. Increasing C weakened regularization and reduced validation performance in this grid. The final SVM was then fitted from scratch on all 12,600 original training images using the selected C and the corresponding full-data alpha.

The CNN used a common three-epoch head warm-up before its grid. Each configuration then started from the same warm-up checkpoint and ran **15 fine-tuning epochs**. The head learning rate was 0.001 or 0.01, the `layer4` rate was one tenth of it, and weight decay was 0 or 0.0001. Every epoch's validation macro-F1 was eligible for checkpoint selection, with lower validation cross-entropy and earlier epoch as tie breakers. `results/cnn_epoch_logs.csv` holds all 60 fine-tuning epochs. `results/cnn_configuration_results.csv` records each setting's best and final epoch, so a late overfitted epoch is not mistaken for the selected checkpoint.

| CNN setting | Head LR | `layer4` LR | Weight decay | Best epoch | Best validation accuracy | Best validation macro-F1 | Final-epoch macro-F1 | 15-epoch time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.001 | 0.0001 | 0 | 14 | 0.6988 | 0.7006 | 0.6875 | 172.9 s |
| 1 | 0.001 | 0.0001 | 0.0001 | 14 | 0.6976 | 0.6995 | 0.6872 | 181.3 s |
| **2** | **0.01** | **0.001** | **0** | **8** | **0.7345** | **0.7356** | 0.7316 | 180.7 s |
| 3 | 0.01 | 0.001 | 0.0001 | 8 | 0.7345 | 0.7354 | 0.7297 | 185.7 s |

Setting **2 at epoch 8** won by validation macro-F1. Settings 2 and 3 differed by only 0.0002 macro-F1 in this one run, so the apparent weight-decay difference is not a reliable general conclusion. The selected duration was eight fine-tuning epochs, after three warm-up epochs. The final CNN started again from the original ImageNet weights with a fresh head, repeated the three-epoch warm-up on all 12,600 training images, and fine-tuned `layer4` plus the head for eight epochs on all 12,600. Test data did not affect these choices. The strongest configuration's validation macro-F1 did not improve after epoch 8 through epoch 15, so the grid did not justify extending its training duration.

## 9. Training, validation, and test performance

Accuracy and macro-F1 are shown together below. The **training** scores are from final models fitted on all 12,600 original-label training images. The **validation** scores are from models fitted only on the 10,080 fitting images, evaluated on the held-out 2,520 original-label images. The **test** scores come from the fresh full-data models and measure agreement with all 5,400 established model-assisted annotations. These rows refer to different fits where indicated; a validation checkpoint is not the final all-data model. The head-only warm-up has a validation result but was not separately refitted and tested as a final model.

| Model | Final train accuracy / macro-F1 (n=12,600) | Validation accuracy / macro-F1 (n=2,520) | Full annotated-test agreement accuracy / macro-F1 (n=5,400) |
|---|---:|---:|---:|
| Most-frequent dummy | 0.0667 / 0.0083 | 0.0667 / 0.0083 | 0.0656 / 0.0082 |
| HOG + linear SVM | 0.5208 / 0.5180 | 0.2520 / 0.2480 | 0.2544 / 0.2492 |
| ResNet-18 head-only warm-up | Not fitted as a final model | 0.6254 / 0.6284 | Not evaluated |
| **ResNet-18 with fine-tuned `layer4`** | **1.0000 / 1.0000** | **0.7345 / 0.7356** | **0.7517 / 0.7495** |

The SVM's selected validation score comes from its fitting-partition model; its final training and test scores come from the all-data refit. The same distinction applies to the CNN. The final CNN's training cross-entropy was 0.0020. At the selected validation checkpoint, training-evaluation accuracy was 1.0000, validation cross-entropy was 1.5217, and validation accuracy was 0.7345, a **26.55 percentage-point** gap. The rising validation cross-entropy after early epochs while training accuracy approached 1.00 suggests overfitting and confident mistakes.

An additional, explicitly separate comparison excludes 131 detected train/test matches. On the remaining **5,269** annotated test images, the SVM agreement was **0.2473 accuracy / 0.2423 macro-F1** and the final CNN agreement was **0.7493 / 0.7481**. The primary full-test denominator remains 5,400. `results/model_comparison.csv` includes sample count, data stage, label source, and model artifact for every reported score. `results/cnn_test_full_predictions.csv` and the analogous SVM CSV preserve every original test index.

## 10. Baseline comparison, class behavior, and interpretation

The most-frequent dummy always predicts one class and gives a validation accuracy of 6.67% and macro-F1 of 0.0083. The HOG + SVM model improves substantially over it but reaches only 25.20% validation accuracy. This suggests that the local edges captured by HOG and a linear separator miss much of the object and scene context needed for these action labels. The frozen-backbone head warm-up reaches 62.54% validation accuracy, demonstrating that pretrained visual features already carry useful information. Actual `layer4` fine-tuning raises validation accuracy to 73.45%, an improvement of **10.91 percentage points** over the head-only stage, and raises macro-F1 by **0.1072**. Relative to the SVM, fine-tuning raises validation accuracy by **48.25 percentage points** and macro-F1 by **0.4876**.

Per-class results show that the selected CNN's strongest validation F1 was cycling 0.961; calling 0.588 and sitting 0.606 were among the weakest. Texting and listening_to_music were often confused with calling. The SVM's weakest validation classes included texting 0.122 and listening_to_music 0.124. The confusion matrices, full precision/recall/F1 tables, and correct/incorrect image galleries are in `results/` and `plots/`. Some apparent test disagreements may arise from the single-pass reference labels rather than the model. For instance, test image 1792 appears to show a sleeping child while its annotation says laughing; the annotation file is preserved unchanged.

## 11. Experimental environment, obstacles, and solutions

The measured run used **Windows 11, Python 3.13.5, NVIDIA GeForce RTX 3050 Laptop GPU, PyTorch 2.14.1+cu130, and Torchvision 0.29.1+cu130**. All other exact package versions are in `results/experiment_environment.json` and `requirements.txt`. The head warm-up first ran with CPU PyTorch; the full 4 × 15 fine-tuning grid was restarted cleanly with the CUDA build. Batch size was 32, seed 42, momentum 0.9, and no augmentation. The four grid epoch-time totals were 172.9, 181.3, 180.7, and 185.7 seconds, excluding one-time feature extraction and cache creation. The final full-data eight-epoch fine-tuning took 77.9 seconds of logged epoch time.

The main obstacles and responses were:

| Obstacle | Response and evidence |
|---|---|
| The supplied test labels are placeholders. | Preserved the established 5,400-row best-effort annotation CSV, checked original indices and file hashes, and labeled all test scores as annotation agreement. |
| Duplicate or related images could cross partitions. | Grouped SHA-256 exact matches and perceptual-hash neighbors before the shared fitting/validation split; saved the groups and recorded 131 detected train/test overlaps separately. |
| CPU-only PyTorch made the 60-epoch CNN grid slow. | Installed matching official CUDA wheels for the available RTX 3050 and restarted the full grid from the same warm-up checkpoint. |
| Frozen early CNN layers repeated identical work each epoch. | Cached deterministic outputs through `layer3`; a 32-image check found zero difference in cached versus full-model features, class scores, and predicted classes for that batch. The trainable `layer4` still received gradients and changed weights. |
| Training fit reached 100% while validation remained lower. | Selected epoch 8 by validation macro-F1, retained all later epoch logs, and documented the training/validation gap rather than selecting by training score or using test results to retune. |

The main remaining limitation is the test reference: 486 labels are marked uncertain, and the suggestion model in the annotation process used ResNet embeddings. Independent review without model hints would make future test accuracy claims more credible. A second random seed would help measure variability in the near tie between CNN settings 2 and 3. These are future improvements; the required models, full grid, final fits, and fixed-test evaluations in this package are complete.

## Continued CNN generalization experiments

The original implementation and results described above remain preserved. The later controlled validation-only experiments, including the corrected fresh-image augmentation training path, all completed configurations, matched-seed comparison, plots, environment, limitations, and final-model recommendation, are documented in [`followup/RESULTS.md`](followup/RESULTS.md). The chronological decisions and unsuccessful settings are in [`followup/EXPERIMENT_LOG.md`](followup/EXPERIMENT_LOG.md), and the machine-readable results are in `followup/results/`.
