import pathlib
import pandas as pd

def log_run(row, path='reports/experiments.csv'):
    path = pathlib.Path(path)
    path.parent.mkdir(exist_ok=True)
    try:
        df = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        df = pd.DataFrame()
    new = pd.DataFrame([row])
    out = new if df.empty else pd.concat([df, new], ignore_index=True)
    out.to_csv(path, index=False)
