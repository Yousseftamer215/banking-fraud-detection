import os, sys, json, traceback
from scripts.generate_data import generate
from src.data_pipeline import load_and_prepare
from src.eda import run_eda
from src.train_evaluate import train_models
from src.explainability import run_shap
from src.performance_benchmark import run_benchmark

def main():
    os.makedirs("artifacts",exist_ok=True)
    if not os.path.exists("data/bank_transactions.csv"):
        generate()
    print("[1/6] Loading, cleaning, feature engineering and splitting...")
    df,Xtr,Xte,ytr,yte,prep=load_and_prepare()
    print("[2/6] Exploratory data analysis...")
    eda=run_eda(df)
    print("[3/6] Training and evaluating three classifiers...")
    metrics,models,best=train_models(Xtr,Xte,ytr,yte,prep)
    print(metrics.to_string(index=False))
    print("[4/6] SHAP explainability...")
    shap_ok=run_shap(models,best,Xte)
    print("[5/6] CPU vs available GPU benchmark...")
    perf=run_benchmark()
    print("[6/6] Optional Spark benchmark...")
    spark_status="Not run"
    try:
        from src.spark_benchmark import run_spark
        run_spark()
        spark_status="Completed; see artifacts/spark_benchmark.csv"
    except Exception as e:
        spark_status=f"Unavailable in this environment: {type(e).__name__}: {e}"
        with open("artifacts/spark_status.txt","w") as f: f.write(spark_status)
    best_row=metrics.iloc[0].to_dict()
    with open("artifacts/final_summary.md","w") as f:
        f.write("# Final Project Run Summary\n\n")
        f.write(f"- Dataset rows: {len(df):,}\n- Fraud rate: {df.is_fraud.mean():.3%}\n")
        f.write(f"- Best model by PR-AUC: **{best}**\n")
        for k,v in best_row.items():
            if k!="model": f.write(f"- {k}: {v:.5f}\n")
        f.write(f"- SHAP: {'completed' if shap_ok else 'not available; see shap_status.txt'}\n")
        f.write(f"- Spark: {spark_status}\n")
        f.write(f"- CPU/accelerator: {json.dumps(perf)}\n\n")
        f.write("All reported measurements are from this local run. Synthetic data is for coursework demonstration only.\n")
    print("\nDONE. Open artifacts/final_summary.md and the generated plots/CSVs.")
if __name__=="__main__": main()
