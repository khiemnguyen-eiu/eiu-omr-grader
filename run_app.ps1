$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    py -m venv .venv
}

. .\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0
