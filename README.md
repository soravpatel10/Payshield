# PayShield

An API that scores how likely a card payment is to be fraud.

## Results (separate test set, simulated data)
| Precision | Recall | PR-AUC |
|---|---|---|
| 75.0% | 68.4% | 0.767 |

## Tech
Python, pandas, scikit-learn (gradient boosting), FastAPI

## Run it
1. Download `fraudTrain.csv` and `fraudTest.csv` from
   https://www.kaggle.com/datasets/kartik2112/fraud-detection
2. Run:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train.py
uvicorn api:app --reload
```
3. Open http://127.0.0.1:8000/docs

## Limitations
Trained on simulated data, so it is not ready for real banking use.

## Next
API key, database, tests and deployment.