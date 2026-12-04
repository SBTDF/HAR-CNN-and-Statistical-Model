# Human Activity Recognition: CNN and statistical model

This project uses the [Bingsu Human Action Recognition dataset](https://huggingface.co/datasets/Bingsu/Human_Action_Recognition). It compares HOG features with a linear one-vs-rest SVM against ImageNet-pretrained ResNet-18 with a new 15-class head and actual `layer4` fine-tuning. A most-frequent classifier supplies a context baseline. `IMPLEMENTATION_EXPLANATION.md` is the single, self-contained guide to the code, hyperparameter selection, measured results, environment, and obstacles. `TRAINING_RESULTS.md` provides a separate experiment report.

## Quick start (Windows PowerShell)

The repository contains the code, documentation, result tables, and plots. Downloaded Parquet data, ImageNet weights, feature caches, and temporary checkpoints are intentionally kept out of Git; the commands below recreate what is needed. Expect about 312 MB of dataset downloads plus the 45 MB pretrained ResNet weights. A CUDA GPU is strongly recommended for the complete CNN grid; CPU execution is supported but can take much longer.

From the cloned project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For an NVIDIA GPU, install the matching CUDA wheels after the other packages:

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

Download and prepare the dataset, then run the statistical and CNN experiments in this order:

```powershell
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe download_test_for_annotation.py
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe statistical_model.py
.\.venv\Scripts\python.exe cnn_model.py warmup
.\.venv\Scripts\python.exe run_full_grid.py --fresh
.\.venv\Scripts\python.exe evaluate_validation.py
.\.venv\Scripts\python.exe make_figures.py
```

The scripts save the shared group-aware split, trained baseline outputs, metrics, and plots in `results/` and `plots/`. To reproduce the original final fit and its one-time evaluation against the project's best-effort human annotations, continue with `final_cnn.py`, `build_comparison.py`, and `make_examples.py`. Those annotations are not independently verified ground truth; see [Data and labels](#data-and-labels). To reproduce the later validation-only CNN experiments, follow the separate commands in [CNN generalization follow-up](#cnn-generalization-follow-up). `HAR_CNN_and_Statistical_Model.ipynb` is an alternative guided entry point.

## Repository layout

| Path | Contents |
|---|---|
| Root `*.py` | Data preparation, HOG/SVM and ResNet training, evaluation, and packaging scripts |
| `results/`, `plots/` | Saved metrics, split indices, and figures used in the reports |
| `followup/` | Validation-only CNN experiments, their logs, plots, and follow-up report |
| `annotation/` | Best-effort labels and provenance for the source test images |
| `essay/`, `output/pdf/` | ACL-style LaTeX research essay source, bibliography, and compiled PDF |
| `data/`, `checkpoints/` | Local downloads and model states; ignored by Git and regenerated as needed |
| `README.md`, `TRAINING_RESULTS.md`, `IMPLEMENTATION_EXPLANATION.md` | Setup, measured outcomes, and implementation explanation |

The project includes a six-page-content research essay (references excluded) at [`output/pdf/har_project_essay.pdf`](output/pdf/har_project_essay.pdf). Its LaTeX source, bibliography, official ACL style files, and build instructions are in [`essay/`](essay/README.md). Replace the author placeholder in the source before submission.

## Data and labels

- The original train Parquet has 12,600 labeled images, 840 in each of 15 classes. `har_data.py` records the integer mapping in dataset order. The [dataset card](https://huggingface.co/datasets/Bingsu/Human_Action_Recognition) confirms that all supplied test `labels` values are placeholder zero and publishes the mapping.
- `annotation/test_manual_labels.csv` is the **existing, finalized** best-effort label file for the 5,400 source test images, indexed in source order. `annotation/test_annotation_manifest.csv` records review status. The labels were assigned in one visual pass: the first 25 without hints and the remaining 5,375 with suggestions from a frozen ResNet embedding plus logistic-regression model trained on an earlier training/validation partition. The assistant corrected 1,251 suggestions; 486 final labels are marked uncertain. There was no independent second annotator. They are used as the requested test reference, but agreement with them is **not an independently verified accuracy estimate**, especially for a ResNet-based model. The labeling task has not been reopened.
- `prepare_data.py` checks image decode, dimensions, modes, label alignment, exact SHA-256 duplicates, pHash-near groups, and cross-source overlap. It saves `results/split_indices.csv` with original image indices and group IDs. Seed 42 creates a common, stratified 10,080-fit / 2,520-validation split with 672/168 images per class. Detected related images stay in one partition.
- The full 5,400-image test set stays fixed. A separately labeled, overlap-screened comparison excludes 131 detected train/test matches and reports n=5,269. The full-set result is the primary requested test denominator; neither version is used for model selection.

## Models and methods

**HOG + linear SVM:** Correct EXIF orientation, convert to RGB, resize to 64 x 64, convert to grayscale, then use 9 HOG orientations, 8 x 8 pixel cells, 2 x 2 cell blocks, L2-Hys block normalization, and a 1,764-value feature vector. Gradients show local brightness changes; direction histograms describe edges and local shape. `StandardScaler` is fitted on fitting examples only. `SGDClassifier(loss="hinge", penalty="l2")` trains linear one-vs-rest SVM boundaries. Its regularization is mapped to C by `alpha = 1 / (C * fitting_count)`, then refit on all training data with the corresponding full-data alpha. It searches C = 0.01, 0.1, 1, 10 on the common validation set using macro-F1, with accuracy secondary. Smaller C gives stronger classifier regularization. HOG's L2-Hys feature normalization is separate from SVM regularization. Two slower `LinearSVC` candidates were completed as a pilot and are saved separately; they are not mixed into the actual SGD-based grid.

The [scikit-learn SGD documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html) identifies hinge loss as a linear SVM and L2 as its standard regularizer. Stochastic optimization may yield different coefficients and scores from `LinearSVC`, so the pilot and completed grid are kept distinct.

**ResNet-18 CNN:** The model starts from ImageNet-1K V1 weights. It uses the weights' prescribed transformation: shorter-side resize 256, center crop 224 x 224, tensor scaling to [0,1], channel means `[0.485, 0.456, 0.406]`, and standard deviations `[0.229, 0.224, 0.225]`, after EXIF correction and RGB conversion. There is no image augmentation in the initial comparison. A fresh linear head emits 15 class scores.

The **head warm-up** freezes the backbone and trains only the head for 3 epochs with SGD (learning rate 0.01, momentum 0.9, weight decay 0.0001). The frozen backbone runs in evaluation mode; its fixed embeddings can be cached without changing the warm-up computation. Warm-up is preparation, not a completed fine-tuned CNN.

The **fine-tuning stage** starts every configuration from that same warm-up checkpoint. It trains `layer4` and the head together, while earlier convolutional parameters stay frozen. Head learning rates are 0.001 or 0.01, backbone learning rates are one tenth of those, and weight decay is 0 or 0.0001. Each configuration completed 15 fine-tuning epochs. The optimizer was recreated and seed reset for each configuration. Batch size was 32. All BatchNorm running statistics stayed fixed at their pretrained values: every BatchNorm module was placed in evaluation mode during training, while trainable `layer4` affine parameters could still receive gradients. The SGD weight decay applied to all trainable parameters in both optimizer groups, including biases and normalization affine parameters. It was not included in the reported cross-entropy loss. The deterministic outputs through frozen `layer3` were cached in a local memory-mapped file; the code checked full-model and cached scores on one batch before training. `layer4` and the head still received gradients and updated.

The CNN loss is multiclass cross-entropy on **raw scores**. Softmax is only for displaying probabilities. Backpropagation supplies gradients, and momentum SGD updates parameters. Validation and training-evaluation metrics run in evaluation mode without updating weights or running statistics. Best checkpoints use validation macro-F1, then lower validation cross-entropy, then earlier epoch. Macro-F1 averages each class's F1 equally.

## Reproduction

Use Python 3.13 and the pinned versions in `requirements.txt`. From this folder in PowerShell, create the project-local environment as shown in [Quick start](#quick-start-windows-powershell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The measured fine-tuning run used an NVIDIA RTX 3050 Laptop GPU and the matching official CUDA wheels. On a compatible NVIDIA machine, install them in the same environment before running the CNN:

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

Then run:

```powershell
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe download_test_for_annotation.py
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe statistical_model.py
.\.venv\Scripts\python.exe cnn_model.py warmup
.\.venv\Scripts\python.exe run_full_grid.py --fresh
.\.venv\Scripts\python.exe evaluate_validation.py
.\.venv\Scripts\python.exe make_figures.py
.\.venv\Scripts\python.exe final_cnn.py
.\.venv\Scripts\python.exe build_comparison.py
.\.venv\Scripts\python.exe make_examples.py
.\.venv\Scripts\python.exe capture_environment.py
.\.venv\Scripts\python.exe make_notebook.py
.\.venv\Scripts\python.exe package_project.py
.\.venv\Scripts\python.exe verify_project.py
```

`final_cnn.py` requires all four configurations to have completed all 15 validation epochs. It reinitializes from the original pretrained weights and a fresh head, repeats warm-up on all 12,600 images, then fine-tunes for the selected duration before testing. The ZIP contains the finalized annotation CSV, outputs, final SVM, and final CNN checkpoint. It excludes raw Parquet, ImageNet weight downloads, intermediate CNN checkpoints, and feature caches. Download scripts obtain the raw images, and torchvision obtains the original pretrained weights. On Colab, use the included notebook and an available GPU. Its optional install cell keeps Colab's existing GPU-compatible PyTorch/Torchvision pair while installing the other pinned packages. `cnn_model.py` selects CUDA automatically when available.

To continue an interrupted grid, use `python run_full_grid.py` without `--fresh`. It resumes saved weights, optimizer momentum, and random-number state. `--fresh` restarts every configuration from the common warm-up checkpoint. Cached HOG vectors and frozen `layer3` outputs are execution shortcuts and can be regenerated.

Local CNN checkpoints are under `checkpoints/`. To load one, construct the architecture with `make_model()` from `cnn_model.py`, then load `torch.load(path, map_location="cpu", weights_only=False)["model"]` into its `state_dict`; set the model to evaluation mode for inference. `checkpoints/final_svm.joblib` can be loaded with `joblib.load`. Match each model's preprocessing when making predictions. `results/experiment_environment.json` contains actual package versions and hardware.

All four CNN settings completed 15 fine-tuning epochs on the same validation split. Setting 2 at epoch 8 was selected by validation macro-F1 (0.7356); its validation accuracy was 0.7345. The selected setting was then fitted afresh on all 12,600 labeled training images and saved as `checkpoints/final_cnn.pt`. Its agreement with the established 5,400-image test annotations was 0.7517 accuracy and 0.7495 macro-F1. The HOG + SVM validation scores were 0.2520 accuracy and 0.2480 macro-F1; its final full-test annotation agreement was 0.2544 and 0.2492. The dummy validation accuracy was 0.0667. These test figures are limited by the model-assisted annotation provenance described above.

`results/model_comparison.csv` gathers training, validation, full-test, and overlap-screened results with sample counts and label source on every row. `results/selected_hyperparameters.csv`, `results/svm_grid.csv`, `results/cnn_epoch_logs.csv`, and `results/cnn_training_time_summary.csv` retain the settings and timing. `TRAINING_RESULTS.md` analyzes the completed experiments, and `IMPLEMENTATION_EXPLANATION.md` explains the code.

## CNN generalization follow-up

The original results and final CNN/SVM checkpoints above are preserved. The controlled validation-only follow-up is documented in `followup/RESULTS.md` and `followup/EXPERIMENT_LOG.md`. Its completed experiment table and interrupted-run record are in `followup/results/`; learning curves, augmentation examples, and validation confusion matrices are in `followup/plots/`. `followup/recommendation.json` identifies the strongest new validation checkpoint and recommends keeping the original final CNN until the new setting is replicated. This follow-up did not score or change the established source test set or annotations. Nine new candidate settings and one longer-cap unaugmented control completed. A tenth candidate was interrupted by a sustained GPU slowdown; matched-seed repeats were not run.

The follow-up uses the existing split and frozen-layer feature cache. For training augmentation, it passes newly transformed fitting images through the frozen early ResNet layers each batch, then updates `layer4` and the classification head. Evaluation uses the pretrained weights' deterministic preprocessing on both fitting and validation data. Run from this directory after the data preparation, head warm-up, and original cache generation steps above:

```powershell
..\.venv\Scripts\python.exe followup_augmentation.py
..\.venv\Scripts\python.exe followup_experiments.py --id mild_aug_42 --augmentation mild --seed 42
..\.venv\Scripts\python.exe followup_experiments.py --id baseline_seed_42 --augmentation none --seed 42
```

The exact commands for every completed candidate and the interrupted run's resume command are in `followup/RESULTS.md`. `followup_experiments.py --help` shows all options. Every planned configuration has a 25-epoch maximum and stops after five epochs without validation macro-F1 improvement; completed runs save the best validation checkpoint separately. To regenerate comparisons for completed runs, execute `followup_analysis.py` and `followup_verify.py`. `followup_seed_summary.py` is provided for future three-seed repeats and will require all six run summaries. The package script includes the follow-up source, documentation, plots, tables, selected new validation checkpoint, and interrupted run's latest checkpoint. The full data, ImageNet weights, and disposable feature caches remain external to the ZIP.
