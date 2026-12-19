# Customer Churn Prediction

Train and evaluate a reproducible customer churn classifier, then serve predictions via FastAPI.

## Quick start
Requires Python 3.11+.
```bash
python -m venv .venv
# Activate .venv for your operating system, then:
python -m pip install -r requirements.txt
python train.py --data customers.csv --out model.joblib
```

## Test
```bash
python -m unittest discover -v
```

All bundled data is synthetic. This is a starting-point open-source project;
no real-world deployment or adoption is claimed. AI-assisted implementation;
review the source and tests before relying on results.

## License
MIT (see LICENSE). Contributions welcome; see CONTRIBUTING.md.

## Architecture and usage
Labeled CSV → stratified train/test split → numeric scaling and categorical encoding
fitted only on training rows → logistic regression → held-out metrics → model file.
Run `uvicorn api:app --reload` after training. POST to /predict with tenure_months,
monthly_spend, support_tickets and plan (e.g., basic). Load model artifacts only
from trusted sources. Never expose sensitive customer records or interpret synthetic
test scores as evidence of real-world performance; evaluate and calibrate on
representative data before deployment.
