"""Create a runnable experiment notebook with saved outputs from completed work."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


root = Path(__file__).resolve().parent
book = nbf.v4.new_notebook()
book.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
book.metadata["language_info"] = {"name": "python"}
book.cells = [
    nbf.v4.new_markdown_cell("""# Human Activity Recognition: CNN and statistical model

This notebook shows **measured outputs only** and can rerun the full pipeline when `RUN_FULL_PIPELINE=True`. The HOG model is a linear SVM. The CNN is ResNet-18 with a new 15-class head and `layer4` fine-tuning. See `TRAINING_RESULTS.md` for measured results and `IMPLEMENTATION_EXPLANATION.md` for a guided code explanation.

The 5,400 test references come from the project's existing, model-assisted annotation CSV, not independent ground truth. Test images remain outside model selection. For Colab, upload and unzip this project, set `INSTALL_DEPENDENCIES=True` below, and use a GPU. Raw Parquet files and ImageNet weights are downloaded by the scripts. Full CPU execution can be very long."""),
    nbf.v4.new_code_cell("""import subprocess, sys
INSTALL_DEPENDENCIES = False
if INSTALL_DEPENDENCIES:
    import torch
    if torch.cuda.is_available():
        packages = [line.strip() for line in open('requirements.txt')
                    if line.strip() and not line.startswith(('torch==', 'torchvision=='))]
        subprocess.run([sys.executable, '-m', 'pip', 'install', *packages], check=True)
        print('Kept Colab GPU PyTorch/Torchvision pair:', torch.__version__)
    else:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], check=True)"""),
    nbf.v4.new_code_cell("""from pathlib import Path
import json, subprocess, sys
import pandas as pd
from IPython.display import Image as DisplayImage, display

ROOT = Path.cwd()
RUN_FULL_PIPELINE = False
if RUN_FULL_PIPELINE:
    for script in ['download_data.py', 'download_test_for_annotation.py', 'prepare_data.py', 'statistical_model.py']:
        subprocess.run([sys.executable, script], check=True)
    subprocess.run([sys.executable, 'cnn_model.py', 'warmup'], check=True)
    for config in range(4):
        subprocess.run([sys.executable, 'cnn_model.py', 'grid', '--config', str(config)], check=True)
    for script in ['evaluate_validation.py', 'make_figures.py', 'final_cnn.py',
                   'build_comparison.py', 'make_examples.py', 'capture_environment.py']:
        subprocess.run([sys.executable, script], check=True)
print('Project folder:', ROOT)"""),
    nbf.v4.new_markdown_cell("""## Dataset and one shared validation split

The dataset card defines 15 activities and states that supplied test labels are placeholder zeros. We use the established annotation CSV as the fixed test reference. The train split is stratified and group-aware; no detected training duplicate group crosses fitting and validation."""),
    nbf.v4.new_code_cell("""protocol = json.loads((ROOT / 'results/data_protocol.json').read_text())
display(pd.Series(protocol, name='value').to_frame())
display(pd.read_csv(ROOT / 'results/split_class_counts.csv').pivot(index='class_name', columns='partition', values='count'))
display(pd.read_csv(ROOT / 'results/test_annotation_counts.csv'))
display(DisplayImage(filename=str(ROOT / 'plots/class_distribution.png')))
display(DisplayImage(filename=str(ROOT / 'plots/class_distributions.png')))
display(DisplayImage(filename=str(ROOT / 'plots/sample_gallery.png')))"""),
    nbf.v4.new_markdown_cell("""## HOG + linear SVM

HOG turns edge-direction histograms into 1,764 numbers. `StandardScaler` learns from fitting data only. A linear one-vs-rest SVM searches four C values on the fixed validation set; smaller C means stronger regularization. Its per-class reports and confusion matrices are saved as separate files."""),
    nbf.v4.new_code_cell("""path = ROOT / 'results/svm_grid.csv'
if path.exists():
    display(pd.read_csv(path).round(4))
    display(DisplayImage(filename=str(ROOT / 'plots/svm_validation_grid.png')))
else:
    print('SVM grid is not complete in these saved outputs.')
path = ROOT / 'results/svm_results.json'
if path.exists():
    display(pd.Series(json.loads(path.read_text()), name='value').to_frame())"""),
    nbf.v4.new_markdown_cell("""## CNN head warm-up and actual fine-tuning

The warm-up updates only the new classification head. A genuine fine-tuning run also updates `layer4` convolutional weights. Every fine-tuning configuration starts from the same warm-up checkpoint. The verification JSON checks gradients, changed and frozen tensors, and validation's lack of updates. Curves include only epochs that actually ran."""),
    nbf.v4.new_code_cell("""display(pd.DataFrame(json.loads((ROOT / 'results/cnn_configurations.json').read_text())))
path = ROOT / 'results/cnn_epoch_logs.csv'
if path.exists():
    display(pd.read_csv(path).round(4))
for path in sorted((ROOT / 'results').glob('cnn_grid_*_verification.json')):
    print(path.name)
    display(pd.Series(json.loads(path.read_text()), name='value').to_frame())
for pattern in ['cnn_grid_*_accuracy.png', 'cnn_grid_*_cross_entropy.png', 'cnn_grid_*_macro_f1.png']:
    for path in sorted((ROOT / 'plots').glob(pattern)):
        display(DisplayImage(filename=str(path)))"""),
    nbf.v4.new_markdown_cell("""## Validation comparison and fixed test results

Validation macro-F1 selects the settings and checkpoint. Test results appear only after final models are fitted, with all 5,400 annotated images retained in the primary denominator. A second labeled comparison excludes detected train/test overlaps. Test agreement is limited by the model-assisted annotation provenance."""),
    nbf.v4.new_code_cell("""for filename in ['cnn_first_epoch_comparison.csv', 'cnn_third_epoch_comparison.csv', 'cnn_validation_checkpoint_results.csv', 'cnn_configuration_results.csv']:
    path = ROOT / 'results' / filename
    if path.exists():
        print(filename)
        display(pd.read_csv(path).round(4))
for image_name in ['cnn_first_epoch_comparison.png', 'cnn_third_epoch_comparison.png', 'cnn_configuration_comparison.png']:
    image_path = ROOT / 'plots' / image_name
    if image_path.exists():
        display(DisplayImage(filename=str(image_path)))
for filename in ['svm_results.json', 'cnn_final_results.json']:
    path = ROOT / 'results' / filename
    if path.exists():
        print(filename)
        display(pd.Series(json.loads(path.read_text()), name='value').to_frame())
    else:
        print(filename, 'not yet completed')
path = ROOT / 'results/model_comparison.csv'
if path.exists():
    display(pd.read_csv(path).round(4))
path = ROOT / 'results/experiment_environment.json'
if path.exists():
    display(pd.Series(json.loads(path.read_text()), name='value').to_frame())
for name in ['model_validation_comparison.png', 'model_test_comparison.png',
             'cnn_test_full_confusion.png', 'cnn_test_examples.png']:
    path = ROOT / 'plots' / name
    if path.exists():
        display(DisplayImage(filename=str(path)))"""),
]

client = NotebookClient(book, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(root)}})
client.execute()
destination = root / "HAR_CNN_and_Statistical_Model.ipynb"
nbf.write(book, destination)
print(destination, destination.stat().st_size)
