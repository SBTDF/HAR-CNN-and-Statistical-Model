"""Package source and actual run artifacts without raw data or disposable caches."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


root = Path(__file__).resolve().parent
destination = root / "HAR_CNN_and_Statistical_Model.zip"
required = [root / name for name in [
    "README.md", ".gitignore", "TRAINING_RESULTS.md", "IMPLEMENTATION_EXPLANATION.md", "requirements.txt",
    "HAR_CNN_and_Statistical_Model.ipynb",
    "har_data.py", "prepare_data.py", "statistical_model.py", "cnn_model.py", "run_full_grid.py",
    "final_cnn.py", "evaluate_validation.py", "make_figures.py", "make_examples.py",
    "build_comparison.py", "capture_environment.py",
    "make_notebook.py", "save_svm_checkpoint.py", "package_project.py", "verify_project.py",
    "download_data.py", "download_test_for_annotation.py",
    "followup_augmentation.py", "followup_baseline.py", "followup_experiments.py",
    "followup_analysis.py", "followup_seed_summary.py", "followup_verify.py",
    "followup/EXPERIMENT_LOG.md", "followup/RESULTS.md", "followup/recommendation.json",
    "essay/har_project_essay.tex", "essay/references.bib", "essay/acl.sty",
    "essay/acl_natbib.bst", "essay/README.md",
    "annotation/README.md", "annotation/test_manual_labels.csv",
    "annotation/test_annotation_manifest.csv",
    "results/split_indices.csv", "results/split_class_counts.csv",
    "results/data_protocol.json",
]]
missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError(missing)
files = set(required)
for pattern in ["*.csv", "*.json"]:
    files.update((root / "results").glob(pattern))
files.update((root / "plots").glob("*.png"))
for pattern in ["*.md", "*.json"]:
    files.update((root / "followup").glob(pattern))
for pattern in ["*.csv", "*.json"]:
    files.update((root / "followup/results").glob(pattern))
files.update((root / "followup/plots").glob("*.png"))
paper_pdf = root / "output/pdf/har_project_essay.pdf"
if not paper_pdf.is_file():
    raise FileNotFoundError(paper_pdf)
files.add(paper_pdf)
import json
recommendation = json.loads((root / "followup/recommendation.json").read_text(encoding="utf-8"))
new_checkpoint = root / recommendation["selected_followup_checkpoint"]
if not new_checkpoint.is_file():
    raise FileNotFoundError(new_checkpoint)
files.add(new_checkpoint)
interrupted_checkpoint = root / "followup/checkpoints/mild_dropout05_wd0_42_latest.pt"
if not interrupted_checkpoint.is_file():
    raise FileNotFoundError(interrupted_checkpoint)
files.add(interrupted_checkpoint)
svm = root / "checkpoints/final_svm.joblib"
if svm.exists():
    files.add(svm)
cnn = root / "checkpoints/final_cnn.pt"
if cnn.exists():
    files.add(cnn)
with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
    for path in sorted(files):
        archive.write(path, path.relative_to(root).as_posix())
with ZipFile(destination) as archive:
    assert archive.testzip() is None
    names = set(archive.namelist())
    assert not any(name.endswith((".parquet", ".npy")) for name in names)
    allowed_checkpoints = {"checkpoints/final_cnn.pt", new_checkpoint.relative_to(root).as_posix(),
                           interrupted_checkpoint.relative_to(root).as_posix()}
    assert all(not name.endswith(".pt") or name in allowed_checkpoints for name in names)
    print(f"Saved {destination.name}: {len(names)} files, {destination.stat().st_size:,} bytes")
