"""Persist the selected full-training SVM after a completed statistical run."""
import json

import joblib
import numpy as np
import pandas as pd

from har_data import ROOT
from statistical_model import model


results = json.loads((ROOT / "results/svm_results.json").read_text())
selected_c = float(results["selected_C"])
x = np.load(ROOT / "results/train_hog_features.npy", mmap_mode="r")
y = pd.read_csv(ROOT / "results/split_indices.csv").sort_values("index").label.to_numpy(dtype=int)
classifier = model(selected_c, len(y)).fit(x, y)
path = ROOT / "checkpoints/final_svm.joblib"
joblib.dump(classifier, path, compress=3)
assert np.array_equal(joblib.load(path).predict(x[:100]), classifier.predict(x[:100]))
print("Saved", path, "C", selected_c, "fit rows", len(y))
