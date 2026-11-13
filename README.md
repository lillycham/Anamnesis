# Anamnesis

Experimental grafting of a test-time plastic fast-weight memory organ ($M_{\phi_t}$) into open-weights causal LMs (`Qwen/Qwen3-0.6B`), updated via in-graph gradient descent across latent reasoning steps:

$$y_t = F_\theta(x_t, M_{\phi_t}), \qquad \phi_{t+1} = \phi_t - \eta_t \nabla_{\phi_t} \mathcal{L}_t$$

## Ablation modes

1. `baseline`: standard 1-pass LoRA fine-tuning (no latent steps, no $M_\phi$).
2. `recurrent`: $K$ latent thinking steps feeding hidden state back in, without $M_\phi$.
3. `anamnesis`: $K$ latent thinking steps with $M_{\phi_t}$ grafted at a middle layer, supporting:
   - `predictive`: $\mathcal{L}_t = \|M_{\phi_t}(z_t) - \text{sg}(z_{t+1})\|^2$ (predictive coding on latent thought transitions)
   - `associative`: $\mathcal{L}_t = \|M_{\phi_t}(k_t) - v_t\|^2$ (Titans/TTT-style key-value surprise)

## Local development (Nix)

```bash
nix develop -c pytest
nix develop -c python -m anamnesis.train --smoke-test
```

## Running on Colab

```bash
git clone <repo-url> Anamnesis && cd Anamnesis
pip install -e .
python -m anamnesis.train --mode anamnesis --inner-loss predictive --steps 300
```
