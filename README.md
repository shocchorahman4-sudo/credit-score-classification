# Credit score lab
Academic Flask demo for one fictional profile at a time. The included 100-tree forest and preprocessing pipeline are split across three model files. Keep all three beside app.py. No CSV required. Use only trusted model files.

## Windows (Command Prompt, Python 3.12)
Open cmd in this folder and run
```
py -3.12 -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python app.py
```
Visit http://127.0.0.1:5000 and click Predict credit score. Default sample should return Standard. Ctrl+C stops the server.

## Render
Upload the six extracted files to the root of a private GitHub repository. Exclude venv and all CSVs. Connect the repository to a Python Web Service. Set PYTHON_VERSION to 3.12.10.
- Build with `pip install -r requirements.txt`
- Start with `gunicorn --no-control-socket -w 1 --timeout 120 app:app`
- Health check path is /health

The model uses current financial inputs, with debt divided by annual income calculated by the app. History is in months. The notebook's later-month accuracy was 71.13%. No test labels were supplied. Do not use for real credit decisions.
