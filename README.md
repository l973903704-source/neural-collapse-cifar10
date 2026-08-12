# Neural Collapse across Network Depth on CIFAR-10

An empirical study of how neural-collapse geometry changes with the depth of a pre-LayerNorm residual MLP trained on CIFAR-10. Six models with 3–34 residual blocks were trained under a shared configuration, then evaluated with three feature-geometry metrics.

## Results

All three metrics decrease as depth increases in the recorded run. From depth 3 to 34:

- NC1 (within-class vs. between-class variability): `9.2751 -> 0.9055`
- NC2A (classifier Gram matrix distance to a simplex ETF): `0.3947 -> 0.2151`
- NC3 (feature/classifier-weight misalignment): `0.7441 -> 0.2965`

| Blocks | NC1 | NC2A | NC3 |
|---:|---:|---:|---:|
| 3 | 9.2751 | 0.3947 | 0.7441 |
| 5 | 5.3759 | 0.3179 | 0.6608 |
| 8 | 3.0877 | 0.2936 | 0.5685 |
| 13 | 2.2365 | 0.3077 | 0.4830 |
| 21 | 1.5228 | 0.2596 | 0.4004 |
| 34 | 0.9055 | 0.2151 | 0.2965 |

![Neural collapse metrics](assets/neural_collapse_metrics.png)

## Metrics

- **NC1:** trace ratio between within-class and between-class covariance.
- **NC2A:** normalized Frobenius distance between the classifier Gram matrix and the centered simplex equiangular tight frame.
- **NC3:** one minus the average cosine alignment between penultimate features and their class classifier vectors.

## Recorded configuration

- CIFAR-10 training split with standard channel normalization
- Pre-LN residual MLP, hidden width 64
- Depths `[3, 5, 8, 13, 21, 34]`
- SGD with momentum `0.9`
- Learning rate `0.005`, weight decay `0.005`
- 5,000 epochs, batch size 128, seed 42
- Bias, LayerNorm and input-projection parameters excluded from weight decay

## Run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Quick implementation check
python experiment.py --depths 3 --epochs 1 --workers 0

# Recorded experiment
python experiment.py --epochs 5000
```

CIFAR-10 is downloaded by `torchvision`; the dataset and trained weights are not committed.
