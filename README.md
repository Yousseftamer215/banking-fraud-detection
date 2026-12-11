# Real-Time Banking Fraud Detection — Big Data Projects 2026 (Phase One)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Apache Spark](https://img.shields.io/badge/Apache%20Spark-E25A1C?style=flat-square&logo=apachespark&logoColor=white) ![SHAP](https://img.shields.io/badge/SHAP-FF0051?style=flat-square) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)

A complete, runnable educational project covering every Phase One requirement:
- Business problem and dataset/features
- EDA (distributions, missingness, class balance, outliers, correlations)
- Cleaning, feature engineering, stratified train/test split
- Three classification models with a shared evaluation protocol
- Accuracy, precision, recall, F1, confusion matrices, ROC-AUC and PR-AUC
- Apache Spark partitioning, caching and shuffle benchmark
- CPU vs available accelerator benchmark (CUDA/MPS where supported)
- SHAP explainability and feature importance
- A streaming-style transaction scoring demo and optional Streamlit UI

> **Data note:** The included dataset generator creates synthetic, privacy-safe banking transactions. It is suitable for demonstrating the complete workflow, not for making real banking decisions or claiming production fraud-detection performance. The report and benchmark outputs are generated locally from your run; do not present example numbers as measured results.

## 1. Requirements

- Python 3.10–3.12 recommended
- 8 GB RAM recommended (the default synthetic dataset has 30,000 rows)
- Java 11 or 17 only if you run the optional PySpark benchmark
- A CUDA-enabled NVIDIA GPU or Apple Silicon MPS device is optional; CPU-only execution is fully supported

## 2. Setup

### macOS / Linux
```bash
cd Banking_Fraud_Detection_BigData_Phase1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows
```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Run the complete pipeline

```bash
python run_project.py
```

This generates data if it is not present, runs EDA, trains and evaluates three models, saves plots/reports/model files, runs SHAP (if installed), attempts CPU/accelerator benchmarking, and writes a final summary to `artifacts/`.

To change dataset size:
```bash
python scripts/generate_data.py --rows 50000
```

To run only the Spark benchmark (requires Java + PySpark):
```bash
python src/spark_benchmark.py
```

To run the streaming-style scoring simulation after training:
```bash
python src/stream_simulator.py
```

Optional interactive dashboard:
```bash
streamlit run app.py
```

## 4. Project structure

```text
.
├── data/                         # Generated transactions CSV (created on first run)
├── artifacts/                    # EDA, metrics, plots, models, benchmarks, SHAP output
├── src/
│   ├── data_pipeline.py          # Loading, cleaning, features, split
│   ├── eda.py                    # EDA summaries and charts
│   ├── train_evaluate.py         # 3 classifiers + common metrics
│   ├── explainability.py         # SHAP feature explanations
│   ├── performance_benchmark.py  # CPU vs CUDA/MPS tensor benchmark
│   ├── spark_benchmark.py        # Partition/cache/shuffle experiments
│   └── stream_simulator.py       # Transaction-by-transaction scoring
├── scripts/generate_data.py
├── run_project.py
├── app.py
├── requirements.txt
└── tests/
```

## 5. Business problem

Banks and payment providers need to identify suspicious card transactions quickly while avoiding unnecessary declines of legitimate customers. Fraud is rare compared with legitimate activity, so accuracy alone can be misleading. The project treats fraud detection as a binary classification task:

- `is_fraud = 1`: synthetic fraudulent transaction
- `is_fraud = 0`: synthetic legitimate transaction

The intended workflow is to score each incoming transaction, flag high-risk cases for review, and monitor model quality and execution cost. This is a prototype, not an authorization or production decision system.

## 6. Dataset description

The generator creates transaction-level records with these fields:

| Feature | Description |
|---|---|
| transaction_id | Unique synthetic transaction identifier |
| transaction_amount | Transaction amount in currency units |
| hour | Hour of day (0–23) |
| day_of_week | Day of week (0–6) |
| merchant_category | Merchant category |
| channel | POS, online, or mobile |
| distance_from_home_km | Approximate distance from customer's home |
| avg_customer_amount | Customer's historical average transaction amount |
| transactions_last_24h | Number of recent transactions |
| account_age_days | Account age |
| international | Whether transaction is international |
| device_trust_score | Synthetic device trust score (0–1) |
| is_fraud | Binary target label |

The dataset is generated with a probabilistic rule plus noise so the task is learnable but not perfectly separable. It is not copied from real customers or a real bank. The target is `is_fraud`; `transaction_id` is excluded from model features.

## 7. Evaluation protocol

All three models use the same stratified holdout split, feature set, and test rows. The positive class is fraud. Reported metrics include:
- Accuracy
- Precision, Recall, F1-score
- ROC-AUC and Average Precision (PR-AUC)
- Confusion matrix

Because the target is imbalanced, prioritize recall/PR-AUC alongside precision; choose a threshold based on operational costs rather than accuracy alone. The default threshold is 0.50 for comparability.

## 8. Spark optimization interpretation

The Spark experiment compares:
1. Baseline with default partitioning
2. Explicit repartitioning
3. Persist/cache before repeated actions
4. Repartitioning plus a shuffle-heavy group aggregation

It records elapsed wall-clock time and partition counts. Results vary by machine, JVM, data size, and local filesystem. On a small local dataset, caching or more partitions may be slower due to setup overhead; report measured outcomes, not assumed improvements.

## 9. CPU vs GPU limitations

The benchmark runs the same large matrix multiplication workload on CPU and, if available, CUDA or Apple MPS. It checks device availability and reports the actual device. This isolates hardware acceleration capability; it is **not** a claim that the scikit-learn models trained on GPU. Most scikit-learn estimators used here are CPU-based. If no accelerator is available, the report explicitly records that GPU benchmarking was unavailable.

## 10. SHAP interpretation

SHAP is used to explain the Random Forest model on a bounded sample to control runtime. A global mean absolute SHAP importance plot and a local explanation table are saved when the SHAP package is installed. SHAP values describe model behavior, not causality. Sampling is used because full-dataset SHAP can be expensive.

## 11. Deliverables to submit

After a successful run, use the `artifacts/` folder:
- `eda_summary.json`, `class_balance.png`, `correlation.png`, `amount_distribution.png`
- `model_metrics.csv`, `confusion_matrices.png`, `roc_pr_curves.png`
- `classification_report.txt`
- `shap_importance.png`, `shap_values_sample.csv` (if SHAP installed)
- `cpu_gpu_benchmark.json`
- `spark_benchmark.csv` (if Spark succeeds)
- `final_summary.md`

Include the exact environment and benchmark outputs from your own computer in the submission. The project deliberately does not fabricate benchmark results.

## 12. Troubleshooting

- **PySpark Java gateway error:** install Java 11/17, set `JAVA_HOME`, restart terminal, then retry.
- **SHAP install/import issue:** the main pipeline still runs; install compatible versions with `pip install shap`.
- **No GPU:** expected on many laptops; CPU-only project is supported and the benchmark documents the limitation.
- **Slow run:** reduce rows with `python scripts/generate_data.py --rows 10000`, then rerun `python run_project.py`.

## Author

**Youssef Tamer Faisal** — AI & Data Science, AASTMT
[LinkedIn](https://www.linkedin.com/in/youssef-tamer-812b162b5/) · [GitHub](https://github.com/Yousseftamer215)

## License

Released under the [MIT License](LICENSE).
