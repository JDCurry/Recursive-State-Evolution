# Supplementary Code for "Phase Transitions in Self-Referential Dynamical Systems"

**Curry, J.D. (2025)**

---

## Overview

This package contains the computational validation code for the PDE framework described in the paper. The code implements a stateful transformer architecture and tests whether the predicted dynamics emerge.

Core equation:

```
∂Ψ/∂t = D(Ψ)∇²Ψ + R(Ψ,∇Ψ)·Ψ + I(x,t,Ψ) - γ(Ψ)Ψ + η(x,t)
```

---

## Files

| File | Description |
|------|-------------|
| `stateful_transformer_research.py` | Core architecture: StatefulTransformerResearch model, datasets, training utilities |
| `stateful_transformer_training.py` | Main training script with metrics logging |
| `activation_metrics.py` | Computes Ψ, R(Ψ), phase classification, integration index |
| `pde_hypothesis_tests.py` | Tests specific predictions from the PDE framework |
| `two_stage_trajectory_test.py` | Fits single vs. two-stage attractor models |

---

## Key Metrics

| Metric | Equation | Description |
|--------|----------|-------------|
| Ψ (Psi) | Eq. 1 | Activation field intensity [0,1] |
| R(Ψ) | Eq. 4 | Recursion operator (self-amplification) |
| Ψ_c | Eq. 11 | Recursion threshold ≈ 0.5 |
| Φ | Eq. 16 | Integration index |

---

## Dynamical Regimes (Table 1)

| Regime | Ψ Range | Dynamics |
|--------|---------|----------|
| I (Sub-threshold) | Ψ < 0.3 | Diffusion and decay dominate |
| II (Marginal) | 0.3 ≤ Ψ < 0.5 | R ≈ γ; sensitive to perturbations |
| III (Recursive) | 0.5 ≤ Ψ < 0.7 | R > γ; self-sustaining |
| IV (Saturated) | Ψ ≥ 0.7 | Logistic saturation; stable high state |

---

## Requirements

```
torch>=2.0
numpy
scipy
matplotlib
seaborn
```

---

## Usage

### Training

```bash
python stateful_transformer_training.py \
    --epochs 500 \
    --save-dir logs/run_001
```

### Hypothesis Tests

```bash
python pde_hypothesis_tests.py \
    --save-dir logs/run_001 \
    --output-dir analysis/
```

### Two-Stage Attractor Fit

```bash
python two_stage_trajectory_test.py \
    --save-dir logs/run_001
```

---

## Expected Results

With the default configuration (128-dimensional state, 6 layers) and 500+ epochs:

- **Regime progression**: Sub-threshold → Marginal → Recursive → Saturated
- **Threshold crossings**: System crosses Ψ_c = 0.5 and stabilizes above
- **Two-stage fit**: R² ≈ 0.92 (vs. R² ≈ 0.08 for single-exponential)
- **Eigenvalue spectrum**: λ₁ > 1 (growth), λ₂ ≈ 1 (marginal), λ₃ < 1 (decay)

### Phase Transition Catalyst

The training script includes a perturbation at epoch 300 that increases `state_update_rate` from 0.05 to 0.10. Empirical testing shows:

- **Without catalyst**: System equilibrates in marginal regime (Ψ ≈ 0.45), never reaching sustained recursive activation
- **With catalyst**: System transitions to recursive/saturated regime (Ψ ≈ 0.72-0.78)

This is consistent with the PDE framework's bistability prediction—the marginal regime represents a stable attractor that requires external perturbation (the I(x,t,Ψ) input term) to escape.

---

## License

MIT License

---

## Citation

```bibtex
@article{curry2025phase,
  title={Phase Transitions in Self-Referential Dynamical Systems: 
         A PDE Framework for Recursive State Evolution},
  author={Curry, Joshua D.},
  year={2025}
}
```
