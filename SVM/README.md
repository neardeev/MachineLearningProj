# Task 3: Support Vector Machines (SVM)

## 1. Problem
Implement binary classification models using Linear and Kernel Support Vector Machines (SVM) from scratch via Quadratic Programming (QP). The goal is to analyze decision boundaries, margin widths, the role of support vectors, and the impact of hyperparameters ($C$, polynomial degree $p$, and RBF kernel width $\gamma$) across datasets with varying levels of linear separability.

## 2. Approach
Both primal and dual SVM formulations were reduced to standard Quadratic Programming problems and solved using `cvxopt.solvers.qp`:
$$\frac{1}{2}\boldsymbol{x}^T\boldsymbol{P}\boldsymbol{x} + \boldsymbol{q}^T\boldsymbol{x} \to \min_{\boldsymbol{x}}, \quad \text{s.t. } \boldsymbol{G}\boldsymbol{x} \le \boldsymbol{h}, \; \boldsymbol{A}\boldsymbol{x} = \boldsymbol{b}$$

1. **Linear SVM (Primal):** Directly optimizes weights $\boldsymbol{w}$, bias $b$, and slack variables $\xi_n$ to maximize the margin while penalizing misclassifications controlled by $C$:
  $$\frac{1}{2}\|\boldsymbol{w}\|^2 + C\sum_{n=1}^N \xi_n \to \min_{\boldsymbol{w}, \boldsymbol{\xi}, b}, \quad \text{s.t. } y_n(\boldsymbol{w}^T\boldsymbol{x}_n + b) \ge 1 - \xi_n, \; \xi_n \ge 0$$
2. **Feature Mapping & Kernel SVM (Dual):** Implemented explicit quadratic feature expansion $\phi(\boldsymbol{x})$ and implicit kernel trick via the dual Lagrangian formulation using Linear, Polynomial $k(\boldsymbol{x}, \boldsymbol{x}') = (\boldsymbol{x}^T\boldsymbol{x}' + 1)^p$, and Gaussian RBF $k(\boldsymbol{x}, \boldsymbol{x}') = \exp\left(-\frac{1}{2\gamma}\|\boldsymbol{x} - \boldsymbol{x}'\|^2\right)$
   kernels:
  $$\max_{\boldsymbol{\alpha}} \left( \sum_{n=1}^{N} \alpha_n - \frac{1}{2}\sum_{n=1}^{N}\sum_{n'=1}^{N} \alpha_n \alpha_{n'} y_n y_{n'} k(\boldsymbol{x_n}, \boldsymbol{x_n'}) \right)$$
subject to: $0 \le \alpha_n \le C$ and $\sum_{n=1}^{N} \alpha_n y_n = 0$.

## 3. Results

- **QP Solver Validation:** Verified active vs. inactive constraints on a 2D convex quadratic function.
- **Linear SVM:** Demonstrated how decreasing $C$ widens the margin and increases the number of support vectors, trading off training accuracy for better generalization.
- **Non-linear & Kernel SVM:** Showed that explicit quadratic mapping and RBF/Polynomial kernels successfully separate non-linearly separable data, while extreme values of $C$ and $\gamma$ lead to overfitting or underfitting.

## My Contribution

- Formulated primal and dual QP matrices ($\boldsymbol{P}, \boldsymbol{q}, \boldsymbol{G}, \boldsymbol{h}, \boldsymbol{A}, \boldsymbol{b}$) and implemented Linear and Kernel SVM classifiers from scratch using 'cvxopt'.
- Generated synthetic 2D datasets (linearly separable, non-linearly separable, and overlapping) and built decision boundary/margin visualizations.
- Conducted hyperparameter grid experiments ($C, p, \gamma$) and documented analytical conclusions on support vector behavior and overfitting.
 
