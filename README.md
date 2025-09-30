## Telecom Churn Prediction - Flask App

A simple Flask web app to serve a machine learning model for telecom churn prediction.

### Features
- Web form UI matching dataset columns
- Batch/Single JSON prediction endpoint `/api/predict`
- Loads model from `Model/telecom_churn_rf_model.pkl`

### Project Structure
```
.
├── app.py
├── dataset/
│   └── telecom_dataset.csv
├── Model/
│   └── telecom_churn_rf_model.pkl
├── templates/
│   ├── index.html
│   └── result.html
├── static/
│   └── styles.css
├── requirements.txt
└── README.md
```

### Setup

1) Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies
```bash
pip install -r requirements.txt
```

3) Run locally
```bash
export FLASK_APP=app.py
python app.py
# or
flask run --debug
```

Open http://127.0.0.1:5000 in your browser.

### API Usage

- Endpoint: `POST /api/predict`
- Content-Type: `application/json`

Example request:
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "State": "KS",
    "Account length": 128,
    "Area code": 415,
    "International plan": "No",
    "Voice mail plan": "Yes",
    "Number vmail messages": 25,
    "Total day minutes": 265.1,
    "Total day calls": 110,
    "Total day charge": 45.07,
    "Total eve minutes": 197.4,
    "Total eve calls": 99,
    "Total eve charge": 16.78,
    "Total night minutes": 244.7,
    "Total night calls": 91,
    "Total night charge": 11.01,
    "Total intl minutes": 10.0,
    "Total intl calls": 3,
    "Total intl charge": 2.7,
    "Customer service calls": 1
  }'
```

Response:
```json
{
  "prediction": false,
  "probability": 0.12
}
```

- You can also send a list of records to get batch predictions: `[{...}, {...}]`

### Notes
- The app assumes the pickled object can handle a `pandas.DataFrame` with the listed feature columns and includes preprocessing (encoders) internally.
- If your model expects differently named columns or ordering, adjust `FEATURE_NAMES` in `app.py`.
- Disable debug mode in production and prefer running via gunicorn: `gunicorn -w 2 -b 0.0.0.0:5000 app:app`.

