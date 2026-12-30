# DBSCAN API

Needs Python 3.12 or newer. The data is SAMPLE data (income, spending).

## Run (Windows)
1. Right-click the zip and choose **Extract All** (for example into Documents).
2. Open the `dbscan_api` folder.
3. Double-click `run.bat`. The first run takes a few minutes and needs internet.
4. When you see "Application startup complete", keep the window open.

## Run (PowerShell, by hand)
    python -m venv venv
    Set-ExecutionPolicy -Scope Process Bypass
    venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    fastapi dev main.py

## Test in Postman (desktop app)
1. Click **Import** and choose `postman_collection.json`.
2. Open each request and click **Send**.

## Files
- main.py: the API
- train_model.ipynb: all model steps
- customers.csv: sample data
- dbscan_model.joblib, scaler.joblib: saved model and scaler
- requirements.txt: libraries
- run.bat: does setup and starts the server

## Use your own data
Change the CSV name and column names in the notebook. Tune `eps` and `min_samples`.
Run all cells to save the new model. Then restart the server.
