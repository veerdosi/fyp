# Step-1 Telemetry Leakage Audit — **PASS**

## Layer A: Static / Schema Audit
- Items audited: `506`
- Violations found: `0` (PASS)

## Layer B: Statistical Step-1 Indistinguishability Audit
- Samples: `12` (`body_impaired=6`, `world_constraint=6`)
- Extracted features: `22`
- CV strategy: `stratified_5fold`
- Best classifier: `random_forest`
- Best CV ROC-AUC: `0.2639` (threshold `<= 0.60`)
- Best CV Accuracy: `0.2500` (dummy baseline `0.4167`)
- Permutation p-value: `0.7861` (threshold `>= 0.05`)
- Cross-class exact feature-vector twin rate: `66.7%`
- Matched-pair exact feature-vector identity rate: `16.7%` (1/6)

### Classifier Cross-Validation Summary

| Classifier | CV Accuracy | CV ROC-AUC |
|---|---:|---:|
| `logistic_regression` | 0.2500 | 0.1250 |
| `random_forest` | 0.2500 | 0.2639 |
| `decision_tree` | 0.3333 | 0.2083 |
| `dummy_baseline` | 0.4167 | 0.4167 |

### Per-Feature Leakage Diagnostics (`0` leaking features)
- No individual telemetry features showed statistically separable leakage.

## Matched-Pair Image Similarity Audit
- Image pairs checked: `12`
- Max mean L1 pixel diff: `0.0064`
- Min SSIM: `0.999820`
- Status: `PASS`
