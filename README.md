# CTR Prediction Project

## Setup
1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # or
   .\venv\Scripts\activate   # Windows
   ```
2. Install dependencies:
   ```bash
   make install
   ```
   or
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Data Analysis
Analyze the dataset:
```bash
python -m src.data --path data/raw/Criteo_1M_with_nans.csv --sample 200000
```

### 2. Training
Train Logistic Regression:
```bash
make train_lr
```

Train LightGBM:
```bash
make train_lgbm
```

### 3. Evaluation
Evaluate models:
```bash
make eval
```
See the comparison between models: [Model Comparison Report](reports/compare.md)

### 4. Serving
Start the API server:
```bash
make serve
# or
uvicorn src.serve:app --host 0.0.0.0 --port 8000
```
Docs UI: http://localhost:8000/docs
Metrics: http://localhost:8000/metrics
Drift report: http://localhost:8000/drift_report

### Drift Baseline (Offline)
Build baseline profile from the validation split:
```bash
E:\ANACONDA\envs\576\python.exe -m src.drift --data data/raw/Criteo_1M_with_nans.csv --sample 200000 --split_mode sequential --valid_ratio 0.2
```
Baseline will be saved to `reports/profile_baseline.json` and a summary to `reports/drift.md`.

### 5. Stress Testing
Run a simple local load test:
```bash
python scripts/load_test.py --n 200 --url http://127.0.0.1:8000/predict
```
Results will be saved to `reports/latency.md`.

#### Throughput Comparison Template (concurrency=10)
- Single mode P95: ____ ms, QPS: ____
- Batch mode P95: ____ ms, QPS: ____
- Conclusion: Batch improves throughput by reducing HTTP overhead and amortizing model compute.

## Interview Q&A (Why These Choices)

### 1) 为什么 CTR 用 logloss/AUC
- LogLoss 直接度量概率预测的好坏，训练目标与线上收益一致。
- AUC 衡量排序质量，适合点击率极度稀疏、阈值不固定的场景。
- 二者互补：LogLoss 看校准，AUC 看区分能力。

### 2) 为什么 LR 是强 baseline（稀疏高维、可解释、训练快）
- One-Hot 后特征极稀疏，LR 能高效训练并且稳定。
- 系数可解释，便于排查特征质量与业务合理性。
- 训练和推理都快，是上线前的可靠起点。

### 3) 为什么 LightGBM 能提升（非线性、特征交互）
- GBDT 能自动学习非线性与高阶特征交互。
- 对类别特征（高基数）更友好，泛化表现更强。
- 通常能显著提升 AUC/LogLoss，适合作为强基线或主力模型。

### 4) 训练-导出-上线链路怎么保证一致（Pipeline / 同一套预处理）
- 使用 sklearn Pipeline 固化预处理步骤，保证训练/推理一致。
- 线上服务直接加载训练产出的 Pipeline，避免手写特征偏差。
- 通过固定列名与缺失处理策略确保输入对齐。

### 5) 如果要进一步工业化，你会怎么做（特征存储、在线特征、AB、监控、漂移）
- 引入特征库（Feature Store），统一离线/在线特征生成。
- 上线 AB 实验与回滚机制，确保收益稳定可控。
- 监控数据分布漂移、特征缺失率、模型预测分布。
- 持续训练与版本化管理，保证模型与特征可追溯。
