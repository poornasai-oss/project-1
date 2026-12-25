# How to Upload This Project to GitHub

## Option 1: Upload via the GitHub Website (No Git CLI Needed)
1. Unzip `ml-model-evaluation-week4.zip`.
2. Go to [github.com](https://github.com) and click **New repository**.
3. Give it a name (e.g., `ml-model-evaluation-week4`) and click **Create repository**.
4. Click **uploading an existing file**.
5. Drag and drop all files and folders from the unzipped directory into the upload box.
6. Add a commit message (e.g., `Add Week 4 model evaluation project`) and click **Commit changes**.

## Option 2: Upload via Git Command Line
```bash
cd ml-model-evaluation-week4
git init
git add .
git commit -m "Initial commit: Week 4 model evaluation and validation project"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
