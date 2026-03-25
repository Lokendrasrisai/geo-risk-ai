# GeoRisk AI

This project predicts municipal road risk for Springfield, Illinois and displays the results on an interactive map.

## Quick start

On macOS, use `python3` to create the virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python -m src.data_ingestion
python -m src.feature_engineering
python -m src.train
python -m src.predict
streamlit run app/streamlit_app.py
```

If you already created `venv`, just activate it and run `pip install -r requirements.txt` again.
