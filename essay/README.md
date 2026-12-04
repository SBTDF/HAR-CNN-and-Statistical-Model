# Project essay

`har_project_essay.tex` is the LaTeX source for the project research essay. It uses the unmodified ACL conference style files in this directory and the bibliography in `references.bib`.

## Build

Install Tectonic 0.17 or newer, then compile from this directory:

```powershell
New-Item -ItemType Directory -Force ..\output\pdf | Out-Null
tectonic --keep-logs --outdir ..\output\pdf har_project_essay.tex
```

The source expects the project figures at `../plots/` and `../followup/plots/`. Tectonic downloads its LaTeX support bundle on first use. The resulting PDF is written to `output/pdf/har_project_essay.pdf`.

The document uses the ACL style in preprint mode for a readable course submission. Its content distinguishes the shared validation results from the provisional test-image annotation agreement and states which follow-up experiments were interrupted or remain future work. Replace the editable `Student Author` field in the LaTeX source with the submitting student's name before submission.
