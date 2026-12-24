# A/B Testing and Online Experiments Under Diminishing Marginal Effects

Course project report and Python simulations reproducing and extending:

> Xu, J., Wu, Y., Wang, Y., Wang, C., and Zheng, Z. (2025). *A/B Test and Online Experiment Under Diminishing Marginal Effects: Regret Minimization and Statistical Inference*. KDD '25.

## Repository Structure

```text
├── src/
│   ├── bias_of_algorithm1.py           # Demonstrates non-vanishing asymptotic bias of Algorithm 1
│   ├── regret_performance_algorithm2.py# Evaluates sublinear O(sqrt(T) log T) regret of Algorithm 2
│   └── verification_of_the_CLT.py      # Verifies the Central Limit Theorem for Algorithm 2
├── figures/
│   ├── alg1_bias.png
│   ├── regret_curve.png
│   └── alg2_clt.png
├── report/
│   └── A_B_testing_under_diminishing_effects.pdf
└── README.md
```

## Running the Simulations

Install dependencies (`numpy`, `matplotlib`, `scipy`) and run any script from the repository root:

```bash
python src/bias_of_algorithm1.py
python src/regret_performance_algorithm2.py
python src/verification_of_the_CLT.py
```
