import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def run_eda(df, out="artifacts"):
    os.makedirs(out, exist_ok=True)
    missing = df.isna().sum().to_dict()
    balance = df["is_fraud"].value_counts().sort_index()
    numeric = df.select_dtypes(include="number")
    q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
    iqr = q3-q1
    outliers = ((numeric < (q1-1.5*iqr)) | (numeric > (q3+1.5*iqr))).sum().to_dict()
    corr = numeric.corr(numeric_only=True)
    summary = {
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "missing_values": {k:int(v) for k,v in missing.items()},
        "class_counts": {str(k):int(v) for k,v in balance.items()},
        "fraud_rate": float(df.is_fraud.mean()),
        "numeric_describe": numeric.describe().round(3).to_dict(),
        "iqr_outlier_counts": {k:int(v) for k,v in outliers.items()},
        "correlation_with_target": corr["is_fraud"].drop("is_fraud").sort_values(
            key=lambda s:s.abs(), ascending=False).to_dict()
    }
    with open(f"{out}/eda_summary.json","w") as f: json.dump(summary,f,indent=2,default=str)
    plt.figure(figsize=(6,4)); balance.plot(kind="bar"); plt.title("Class balance")
    plt.xlabel("is_fraud (0=legitimate, 1=fraud)"); plt.ylabel("Transactions")
    plt.tight_layout(); plt.savefig(f"{out}/class_balance.png",dpi=150); plt.close()
    plt.figure(figsize=(9,7)); plt.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
    plt.colorbar(); plt.xticks(range(len(corr)),corr.columns,rotation=90,fontsize=7)
    plt.yticks(range(len(corr)),corr.columns,fontsize=7); plt.title("Numeric feature correlation")
    plt.tight_layout(); plt.savefig(f"{out}/correlation.png",dpi=150); plt.close()
    plt.figure(figsize=(7,4))
    df.loc[df.is_fraud==0,"transaction_amount"].clip(upper=1000).hist(
        bins=45,alpha=.65,label="Legitimate")
    df.loc[df.is_fraud==1,"transaction_amount"].clip(upper=1000).hist(
        bins=45,alpha=.65,label="Fraud")
    plt.legend(); plt.title("Transaction amount distribution (capped at 1,000)")
    plt.xlabel("Amount"); plt.tight_layout()
    plt.savefig(f"{out}/amount_distribution.png",dpi=150); plt.close()
    return summary
