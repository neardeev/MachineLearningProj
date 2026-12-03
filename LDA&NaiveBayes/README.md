# Task 2: Bayesian Decision Boundary & Linear Discriminant Analysis (`myLDA`)

## Problem
The goal of this notebook is to analyze optimal Bayesian decision boundaries for binary classification on synthetic 2D Gaussian data and implement a custom Linear Discriminant Analysis (LDA) classifier compatible with `scikit-learn` (`BaseEstimator`, `ClassifierMixin`).

## Approach
1. **Bayes Decision Boundary (Binary Classification):**
   Given two classes $y \in \{0, 1\}$ with class-conditional Gaussian distributions $p(\mathbf{x} \mid y = k) = \mathcal{N}(\boldsymbol{\mu_k}, \boldsymbol{\Sigma_k})$ and prior probabilities $\pi_k = P(Y = k)$, the posterior probability follows from Bayes' theorem:
   $$P(Y = k \mid \mathbf{x}) = \frac{\pi_k \, p(\mathbf{x} \mid y = k)}{\sum_{j \in \{0, 1\}} \pi_j \, p(\mathbf{x} \mid y = j)}$$
   A sample $\mathbf{x} \in \mathbb{R}^2$ is assigned to the class with the higher posterior probability (equivalently, the larger log-posterior $\log \pi_k + \log p(\mathbf{x} \mid y = k) $).

2. **Custom Linear Discriminant Analysis (`myLDA`):**
   Under the shared-covariance assumption $\boldsymbol{\Sigma}_0 = \boldsymbol{\Sigma}_1 = \boldsymbol{\Sigma}$, the class-specific discriminant function is linear in $\mathbf{x}$:
   $$\delta_k(\mathbf{x}) = \mathbf{x}^\top \boldsymbol{\Sigma}^{-1} \boldsymbol{\mu}_k - \frac{1}{2} \boldsymbol{\mu}_k^\top \boldsymbol{\Sigma}^{-1} \boldsymbol{\mu}_k + \log \pi_k$$
   In `myLDA.fit(X, y)`, class priors $\hat{\pi}_k$, class means $\hat{\boldsymbol{\mu}}_k$, and the pooled covariance matrix $\hat{\boldsymbol{\Sigma}}$ are estimated from the training data; `predict(X)` and `predict_proba(X)` compute class assignments and posterior probabilities.

## Results
- Generated synthetic 2D datasets and visualized decision regions, class contours, and Bayes decision boundaries across different parameter settings.
- Implemented the `myLDA` estimator (`fit`, `predict`, `predict_proba`) and verified its behavior on synthetic classification tasks.

## My Contribution
- Formulated and implemented the posterior/log-posterior evaluation and 2D decision boundary visualizations for binary classification.
- Implemented the `myLDA` class from scratch following the `scikit-learn` estimator interface (`fit`, `predict`, `predict_proba`).
