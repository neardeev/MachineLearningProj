# Task 4: Optimization Methods in Machine Learning

## 1. Problem
Implement first-order (Gradient Descent) and second-order (Newton-CG) unconstrained smooth optimization algorithms along with line search strategies (Constant, Armijo backtracking, Wolfe) and smooth function oracles (Quadratic and $L_2$-regularized Logistic Regression). Evaluate their convergence behavior on synthetic ill-conditioned quadratic problems and large-scale sparse binary classification datasets.

## 2. Approach
- **Gradient Descent:** Iterative updates using the negative gradient direction:
  $$x_{k+1} = x_k - \alpha_k \nabla f(x_k)$$
- **Inexact Newton Method (Newton-CG):** Approximates the Newton step $d_k = -[\nabla^2 f(x_k)]^{-1} \nabla f(x_k)$ via Conjugate Gradients (`scipy.sparse.linalg.cg`) using Hessian-vector products $\nabla^2 f(x_k)v$ without materializing dense $n \times n$ Hessian matrices.
- **$L_2$-Regularized Logistic Regression Oracle:** Numerically stable objective, gradient, and Hessian-vector product using `np.logaddexp` and `scipy.special.expit` over sparse CSR matrices:
  $$f(x) = \frac{1}{m}\sum_{i=1}^m \ln\left(1 + \exp(-b_i \langle a_i, x \rangle)\right) + \frac{\lambda}{2}\|x\|_2^2$$
- **Line Search & Verification:** Strong Wolfe conditions (`scalar_search_wolfe2`) with Armijo backtracking fallback, verified via finite-difference gradient and Hessian checks.

## 3. Results
- **2D Quadratic Trajectories:** On well-conditioned problems ($\kappa \approx 1.5$), all line search strategies converge directly; on ill-conditioned ($\kappa \approx 100$) and correlated problems, Gradient Descent exhibits zig-zagging, while adaptive Armijo/Wolfe step sizes prevent divergence.
- **Condition Number & Dimensionality Scaling:** The iteration count $T(n, \kappa)$ scales linearly with the condition number $\kappa$ ($O(\kappa)$) and remains invariant to the ambient space dimension $n \in \{10, 100, 1000\}$.
- **Real Datasets (`w8a`, `gisette`, `real-sim`):** Newton-CG achieves rapid quadratic/superlinear convergence in both objective value and relative gradient norm $\|\nabla f(x_k)\|_2^2 / \|\nabla f(x_0)\|_2^2$ on high-dimensional sparse datasets (e.g., `real-sim` with $m = 72{,}309, n = 20{,}958$, and `gisette` with $m = 6{,}000, n = 5{,}000$), outperforming first-order Gradient Descent in wall-clock time when high precision is required.

## My Contribution

- Implemented `LineSearchTool`, `gradient_descent_sparse`, and `newton_sparse` (using matrix-free `LinearOperator` and `cg`).
- Implemented `QuadraticOracle`, `SparseLogRegOracle`, `create_log_reg_oracle`, and finite-difference verification (`grad_finite_diff`, `hess_finite_diff`).
- Conducted and visualized all three experimental studies (2D trajectories, $\kappa$/$n$ scaling analysis, and GD vs. Newton-CG benchmarks on `w8a`, `gisette`, and `real-sim`).
