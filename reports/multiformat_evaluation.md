# PitchIQ Walk-Forward & Multi-Format Evaluation Report

Generated: 2026-12-01T13:10:13.664575

## 1. IPL Expanding Walk-Forward Evaluation
| Test Season | Test Balls | Model Log Loss | Baseline | Improvement | 95% CI | Mean ECE | Max Slice ECE | Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2022 | 17,912 | 1.5900 | 1.6438 | +3.27% | [-0.05956, -0.04853] | 0.71% | 1.30% | PASS |
| 2023 | 17,863 | 1.5987 | 1.6554 | +3.42% | [-0.06171, -0.05129] | 0.98% | 1.48% | PASS |
| 2024 | 17,103 | 1.6317 | 1.6902 | +3.46% | [-0.06402, -0.05199] | 1.45% | 2.10% | PASS |
| 2025 | 17,285 | 1.6254 | 1.6773 | +3.09% | [-0.05801, -0.04671] | 1.08% | 1.58% | PASS |
| 2026 | 17,527 | 1.6384 | 1.6926 | +3.20% | [-0.05953, -0.04837] | 0.67% | 1.61% | PASS |

## 2. T20I -> IPL Transfer Ablation (Test >= 2024)
- IPL-only (`<=2021`): `1.6345`
- Pooled T20I+IPL: `1.6314` (CI vs IPL-only: `[-0.00403, -0.00222]`, improves=True)
- Pretrained T20I + Fine-tuned IPL: `1.6334` (CI vs IPL-only: `[-0.00225, -8e-05]`, improves=True)

## 3. Format-Specific Models (ODI & Test Holdout >= 2024)
- **ODI**: balls=273,964, LL=1.3056 vs base=1.3544 (+3.61%), ECE=0.26%, max_slice_ece=0.43%, `ui_enabled=True`
- **TEST**: balls=211,573, LL=1.0718 vs base=1.0937 (+2.01%), ECE=0.46%, max_slice_ece=0.58%, `ui_enabled=True`
