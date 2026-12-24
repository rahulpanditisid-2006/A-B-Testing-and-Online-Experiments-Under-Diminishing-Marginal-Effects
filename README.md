# A/B Testing and Online Experiments Under Diminishing Marginal Effects

Course project report and Python simulations reproducing and extending:

> Xu, J., Wu, Y., Wang, Y., Wang, C., and Zheng, Z. (2025). *A/B Test and Online Experiment Under Diminishing Marginal Effects: Regret Minimization and Statistical Inference*. Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '25).

## Overview

Classical A/B testing and multi-armed bandit algorithms assume that rewards scale linearly with allocated traffic, aiming to identify a single winning strategy. In many real-world systems (e.g., online advertising with budget constraints, recommendation systems with user fatigue, or banner blindness), strategies exhibit **diminishing marginal effects**—meaning the optimal traffic allocation can be an interior mixture $x^* \in (0, 1)$ rather than $0$ or $1$.

This project studies both objectives of online experimentation under diminishing marginal effects:
1. **Regret Minimization:** Achieving near-optimal cumulative regret $O(\sqrt{T}\log T)$ matching the $\Omega(\sqrt{T})$ minimax lower bound.
2. **Statistical Inference:** Establishing a valid Central Limit Theorem (CLT) with vanishing asymptotic bias for the optimal reward estimator $\hat{\mu}_f^{(T)}$—which fails under standard bisection search (Algorithm 1) due to the $1/\sqrt{T}$ optimization error barrier (Theorem 3.1), but succeeds under higher-order smoothness ($\beta > 2$) using zero-order gradient descent (Algorithm 2).

## Extensions Explored

In addition to reproducing the core theoretical and empirical results, the report ([report/A_B_testing_under_diminishing_effects.pdf](report/A_B_testing_under_diminishing_effects.pdf)) explores two extensions:

1. **Non-Concave Reward Functions using Simulated Annealing (Section 8.1):**
   - Replaces the local zero-order gradient descent stage of Algorithm 2 with **Simulated Annealing (SA)** to escape local optima when reward landscapes are non-concave (e.g., oscillatory sine/cosine perturbations).
   - Discusses trade-offs including loss of $O(\sqrt{T}\log T)$ regret guarantees, higher computational cost, and Markov chain dependence complicating CLT-based inference.
2. **Multiple Strategies over a Probability Simplex (Section 8.2):**
   - Generalizes the two-strategy A/B setting ($x \in [0, 1]$) to $k$ competing strategies ($x_i \ge 0,\ \sum_{i=1}^k x_i = 1$) using **projected zero-order gradient descent** onto the $(k-1)$-dimensional simplex $\Delta_k$.
   - Discusses higher-dimensional optimization, curse of dimensionality in gradient estimation, and increased inference complexity.

## Repository Structure

```text
├── src/
│   ├── bias_of_algorithm1.py            # Demonstrates non-vanishing asymptotic bias of Algorithm 1
│   ├── regret_performance_algorithm2.py # Evaluates sublinear O(sqrt(T) log T) regret of Algorithm 2
│   └── verification_of_the_CLT.py       # Verifies the Central Limit Theorem for Algorithm 2
├── figures/
│   ├── alg1_bias.png
│   ├── regret_curve.png
│   └── alg2_clt.png
├── report/
│   └── A_B_testing_under_diminishing_effects.pdf
├── .gitignore
└── README.md
```

## Running the Simulations

Install dependencies (`numpy`, `matplotlib`, `scipy`) and run any script from the repository root:

```bash
python src/bias_of_algorithm1.py
python src/regret_performance_algorithm2.py
python src/verification_of_the_CLT.py
```
