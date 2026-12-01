# Milestone 2 submission (LSS)

Replace `130` in file names with your section, and "Student A/B/C" with real names
(notebook title cell, report header + plan table, AI log Member column). Re-export after editing:
`soffice --headless --convert-to pdf:writer_web_pdf_Export progress_report.html` and
`soffice --headless --infilter="CSV:44,34,76,1" --convert-to xlsx ai_log.csv`.

## Upload (4 files)
1. `ICT336_130_Notebook.ipynb`: regenerate with `uv run python submission/build_notebook.py`, then run it
   (or in Colab: upload train.csv, stores.csv, features.csv, then Runtime › Restart session and run all, ~5 min on 8 cores)
2. `ICT336_130_Progress.pdf`
3. `ICT336_130_AIlog.xlsx`: add rows for AI use by other members / other tools
4. Data: link below (no CSV: Kaggle rules do not allow redistribution)

## Submission text box
Data: https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data
(Kaggle competition data, used under the competition rules; free Kaggle login needed to download.)
Website: https://walmart-sales-forecast.vercel.app
Team: Student A, Student B, Student C

## Checklist
- [x] Notebook runs top to bottom with all outputs shown (fresh kernel, nbconvert)
- [x] Baseline (Dummy model) included
- [x] 3+ models compared by 5-fold CV in one table, main metric (WMAE) stated
- [x] Leakage checked: removed columns listed with reasons
- [x] Progress Report 3 pages with all four headings
- [x] Fairness plan (normalised WMAE, store Type A/B/C) and privacy checklist results
- [ ] AI-use log up to date: only Claude Code use is logged; add the rest of the team's AI use
- [ ] Real names and section number filled in
- [ ] Data link opens without a login: Kaggle shows the page but needs login to download; check with instructor
