# Cross-Validation Experiment Report

**Date**: 2026-01-19
**Dataset**: `data/raw/Criteo_1M_with_nans.csv` (First 300,000 rows)
**Protocol**: 5-Fold Stratified Cross-Validation

## 1. Summary of Results

| Model | Mean AUC | AUC Std Dev | Mean LogLoss | LogLoss Std Dev |
|-------|----------|-------------|--------------|-----------------|
| **Logistic Regression** | 0.7462 | 0.0062 | 0.4909 | 0.0046 |
| **LightGBM (Optimized)**| **0.7800** | **0.0014** | **0.4615** | **0.0010** |

**Key Findings**:
1. **Performance Lift**: LightGBM provides a massive lift over Logistic Regression (+0.0338 AUC absolute, or ~4.5% relative).
2. **Stability**: LightGBM's variance (Std Dev: 0.0014) is significantly lower than LR's (0.0062), indicating it is much more robust across different data splits.
3. **Convergence**: LR struggled to converge within 100 iterations (Consistently hit `ConvergenceWarning`), suggesting numerical optimization challenges with the high-dimensional OneHot feature space. LightGBM converged smoothly.

## 2. Detailed Fold Metrics

### Logistic Regression
| Fold | AUC | LogLoss |
|------|-----|---------|
| 1 | 0.7421 | 0.4937 |
| 2 | 0.7583 | 0.4819 |
| 3 | 0.7426 | 0.4938 |
| 4 | 0.7419 | 0.4941 |
| 5 | 0.7461 | 0.4913 |

### LightGBM (Optimized)
| Fold | AUC | LogLoss |
|------|-----|---------|
| 1 | 0.7781 | 0.4625 |
| 2 | 0.7803 | 0.4612 |
| 3 | 0.7787 | 0.4628 |
| 4 | 0.7814 | 0.4610 |
| 5 | 0.7815 | 0.4599 |

## 3. Conclusion
The experimental results strictly validate that the superiority of LightGBM (Gradient Boosting) over Logistic Regression (Linear Model) for this CTR task is **statistically stable and not due to chance**. The consistently lower LogLoss and higher AUC across all 5 folds confirm LightGBM as the preferred production candidate.
