import os, time, joblib
import pandas as pd

def simulate(model_path="artifacts/random_forest.joblib",
             data_path="data/bank_transactions.csv", limit=20):
    if not os.path.exists(model_path):
        raise FileNotFoundError("Train the models first: python run_project.py")
    model=joblib.load(model_path)
    df=pd.read_csv(data_path).head(limit)
    X=df.drop(columns=["transaction_id","is_fraud"])
    X["amount_to_customer_avg"]=X["transaction_amount"]/X["avg_customer_amount"].replace(0,1)
    X["is_night"]=X["hour"].between(0,5).astype(int)
    X["is_weekend"]=X["day_of_week"].isin([5,6]).astype(int)
    print("Simulated incoming transactions (one record at a time):")
    for _,row in X.iterrows():
        start=time.perf_counter()
        risk=float(model.predict_proba(pd.DataFrame([row]))[0,1])
        status="REVIEW" if risk>=.5 else "ALLOW"
        print(f"{row.get('transaction_amount'):>8.2f} | risk={risk:.3f} | {status} | {time.perf_counter()-start:.4f}s")
        time.sleep(.05)

if __name__=="__main__": simulate()
