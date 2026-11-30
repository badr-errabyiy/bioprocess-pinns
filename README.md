# bioprocess-pinns

Physics-Informed Neural Network (**PINN / PIRNN**) residual loss and kinetic emulation utilities for **Two-Stage Anaerobic Digestion (TSAD)** and nonlinear bioprocess dynamics.

## Scope

- Explicit Monod substrate-consumption ODE residual evaluation ($\mathcal{R}(t) = \frac{dS}{dt} + \frac{\mu_{\max} S}{K_s + S}\frac{X}{Y}$) for physics-informed regularization.
- Hybrid loss formulation $\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}}\,\mathcal{L}_{\text{ODE}} + \lambda_{\text{pos}}\,\mathcal{L}_{\text{nonneg}}$ enforcing mass-balance consistency and non-negative concentrations.
- Lightweight pure-Python reference implementation with unit tests (compatible with PyTorch training loops).

## Quick Start

```bash
python src/pinn_kinetics.py
python -m unittest discover -s tests -v
```

## License

MIT License — see [LICENSE](LICENSE).
