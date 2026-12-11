import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def run_shap(fitted_models, best_name, X_test, out="artifacts", sample_size=250):
    os.makedirs(out,exist_ok=True)
    try:
        import shap
    except Exception as e:
        with open(f"{out}/shap_status.txt","w") as f:
            f.write(f"SHAP unavailable: {e}\nInstall with: pip install shap\n")
        return False
    # Explain the Random Forest when available; otherwise explain the selected best model.
    name="Random Forest" if "Random Forest" in fitted_models else best_name
    pipe=fitted_models[name]
    Xs=X_test.sample(min(sample_size,len(X_test)),random_state=42)
    prep=pipe.named_steps["preprocessor"]
    model=pipe.named_steps["model"]
    Xt=prep.transform(Xs)
    feature_names=prep.get_feature_names_out()
    if hasattr(Xt,"toarray"): Xt=Xt.toarray()
    explainer=shap.TreeExplainer(model)
    values=explainer.shap_values(Xt)
    if isinstance(values,list): vals=values[1]
    else:
        vals=np.asarray(values)
        if vals.ndim==3: vals=vals[:,:,1]
    importance=np.abs(vals).mean(axis=0)
    imp=pd.DataFrame({"feature":feature_names,"mean_abs_shap":importance}).sort_values(
        "mean_abs_shap",ascending=False)
    imp.to_csv(f"{out}/shap_importance.csv",index=False)
    imp.head(20).sort_values("mean_abs_shap").plot(
        x="feature",y="mean_abs_shap",kind="barh",legend=False,figsize=(8,6))
    plt.title(f"SHAP global importance — {name}")
    plt.tight_layout(); plt.savefig(f"{out}/shap_importance.png",dpi=150); plt.close()
    pd.DataFrame(vals[:min(50,len(vals))],columns=feature_names).to_csv(
        f"{out}/shap_values_sample.csv",index=False)
    with open(f"{out}/shap_status.txt","w") as f:
        f.write(f"SHAP completed using TreeExplainer on {name}; {len(Xs)} test rows sampled.\n")
    return True
