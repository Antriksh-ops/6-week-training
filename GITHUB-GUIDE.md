# GitHub Upload and Commit Guide

## 1. Create the repository

Create a GitHub repository named `Student-Performance-Prediction-6-Week-Diary`.

## 2. Extract and open the folder

Extract this ZIP and open the `Student-Performance-Prediction-6-Week-Diary` folder in VS Code.

## 3. Initialise Git and push

Open the VS Code terminal in the folder and run:

```bash
git init
git add .
git commit -m "Add six-week student performance prediction training diary"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Student-Performance-Prediction-6-Week-Diary.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## 4. Suggested weekly commit messages

| Week | Commit message |
| --- | --- |
| Week 1 | `Document project requirements and dataset design` |
| Week 2 | `Add dataset preparation and exploratory analysis diary` |
| Week 3 | `Document preprocessing and classification model development` |
| Week 4 | `Add regression comparison and model tuning diary` |
| Week 5 | `Document evaluation and Streamlit prediction interface` |
| Week 6 | `Add testing documentation and final project reflection` |

Use these messages when the corresponding diary content is actually added or revised. GitHub records the actual commit time; do not backdate commits to imply earlier uploads.

## 5. Make future updates

```bash
git status
git add .
git commit -m "Describe the actual update"
git push
```

## 6. Keep the repository safe

Do not upload real student records, credentials, private data or files you are not authorised to share. Keep `README.md` at the repository root so it appears on the repository home page.

## Date note

This package contains 30 weekday-style entries across six weekly phases. The report's date references are not fully consistent: its abstract states 20 June 2026 to 5 August 2026, while the cover pages and company details show other date ranges. The daily dates are a proposed work sequence based on the report's project stages, not independently verified timestamps. Please reconcile them with actual attendance or work records before signing or submitting.
