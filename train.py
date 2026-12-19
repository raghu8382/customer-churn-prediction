"""Train an interpretable baseline on labeled tabular data; hold out a test split."""
import argparse
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
FEATURES=["tenure_months","monthly_spend","support_tickets","plan"]
NUMERIC=FEATURES[:3]

def train(frame):
    if frame[FEATURES+["churn"]].isna().any().any(): raise ValueError("Missing values")
    if set(frame.churn.unique())!={0,1}: raise ValueError("Binary churn labels 0/1 required")
    x_train,x_test,y_train,y_test=train_test_split(frame[FEATURES],frame.churn,test_size=.25,stratify=frame.churn,random_state=42)
    preprocessing=ColumnTransformer([("numeric",StandardScaler(),NUMERIC),("category",OneHotEncoder(handle_unknown="ignore"),["plan"])])
    model=Pipeline([("preprocess",preprocessing),("classify",LogisticRegression(max_iter=1000,random_state=42))])
    model.fit(x_train,y_train)
    predictions=model.predict(x_test); probabilities=model.predict_proba(x_test)[:,1]
    return model,{"training_rows":len(x_train),"test_rows":len(x_test),"roc_auc":roc_auc_score(y_test,probabilities),"classification":classification_report(y_test,predictions,output_dict=True,zero_division=0)}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--data",required=True);parser.add_argument("--out",default="model.joblib");a=parser.parse_args()
    model,metrics=train(pd.read_csv(a.data))
    joblib.dump(model,a.out)
    print(json.dumps(metrics,indent=2))
if __name__=="__main__":main()
