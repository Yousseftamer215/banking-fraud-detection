import os, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.pipeline import Pipeline
import joblib

def train_models(X_train,X_test,y_train,y_test,preprocessor,out="artifacts"):
    os.makedirs(out,exist_ok=True)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000,class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=180,max_depth=14,
            min_samples_leaf=2,class_weight="balanced_subsample",n_jobs=-1,random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=140,
            learning_rate=.08,max_leaf_nodes=25,random_state=42)
    }
    rows=[]; fitted={}; cms={}
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for name,model in models.items():
        pipe=Pipeline([("preprocessor",preprocessor),("model",model)])
        start=time.perf_counter(); pipe.fit(X_train,y_train); train_s=time.perf_counter()-start
        start=time.perf_counter()
        pred=pipe.predict(X_test)
        prob=pipe.predict_proba(X_test)[:,1]
        infer_s=time.perf_counter()-start
        metrics={
            "model":name,"accuracy":accuracy_score(y_test,pred),
            "precision":precision_score(y_test,pred,zero_division=0),
            "recall":recall_score(y_test,pred,zero_division=0),
            "f1":f1_score(y_test,pred,zero_division=0),
            "roc_auc":roc_auc_score(y_test,prob),
            "pr_auc":average_precision_score(y_test,prob),
            "train_seconds":train_s,"inference_seconds":infer_s
        }
        rows.append(metrics); fitted[name]=pipe; cms[name]=confusion_matrix(y_test,pred)
        RocCurveDisplay.from_predictions(y_test,prob,ax=axes[0],name=name)
        PrecisionRecallDisplay.from_predictions(y_test,prob,ax=axes[1],name=name)
        joblib.dump(pipe,f"{out}/{name.lower().replace(' ','_')}.joblib")
    metrics_df=pd.DataFrame(rows).sort_values("pr_auc",ascending=False)
    metrics_df.to_csv(f"{out}/model_metrics.csv",index=False)
    fig.tight_layout(); fig.savefig(f"{out}/roc_pr_curves.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,(name,cm) in zip(axes,cms.items()):
        ax.imshow(cm,cmap="Blues"); ax.set_title(name)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
    fig.tight_layout(); fig.savefig(f"{out}/confusion_matrices.png",dpi=150); plt.close(fig)
    best_name=metrics_df.iloc[0]["model"]
    best=fitted[best_name]
    report=classification_report(y_test,best.predict(X_test),zero_division=0)
    with open(f"{out}/classification_report.txt","w") as f:
        f.write(f"Best model by PR-AUC: {best_name}\n\n{report}\n")
        f.write("Note: default classification threshold is 0.50.\n")
    with open(f"{out}/confusion_matrices.json","w") as f:
        json.dump({k:v.tolist() for k,v in cms.items()},f,indent=2)
    return metrics_df,fitted,best_name
