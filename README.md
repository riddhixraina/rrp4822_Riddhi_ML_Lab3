# rrp4822_Riddhi_ML_Lab3

# Machine Learning Lab 3: Regularization and Logistic Regression

This repository contains my solutions and experiments for **Lab 3** of the Machine Learning course, focusing on regularization techniques and logistic regression. The lab exercises are implemented in the Jupyter notebook [`lab3_regularization_logreg_gd.ipynb`](lab3_regularization_logreg_gd.ipynb).

## Contents

- **Part 1: LASSO (L1) Regularization and Gradient Descent**
  - Generated synthetic regression data and standardized features.
  - Implemented L1-regularized linear regression (LASSO) loss function from scratch.
  - Derived and coded the gradient of the LASSO loss.
  - Verified the gradient implementation using numerical checks.
  - Developed a gradient descent solver for LASSO regression.
  - Experimented with different learning rates and regularization strengths, analyzing their effects on convergence and sparsity.
  - Visualized how increasing regularization sets more weights to zero, demonstrating LASSO's variable selection property.

- **Part 2: Logistic Regression with Stochastic Gradient Descent**
  - Used PyTorch to build and train a softmax regression (multi-class logistic regression) model on the MNIST digit dataset.
  - Explored data loading and batching using PyTorch's `DataLoader`.
  - Visualized sample MNIST images and pre-processing steps.
  - Implemented the logistic regression model as a subclass of `torch.nn.Module`.
  - Demonstrated automatic gradient computation in PyTorch.
  - Discussed the impact of regularization strength on model performance and generalization.

## Key Experiments & Insights

- **Learning Rate Effects:**  
  - High learning rates can cause divergence (loss explodes).
  - Well-chosen rates lead to rapid and stable convergence.
  - Very low rates converge slowly.

- **Regularization Strength ($\lambda$):**
  - Higher L1 regularization increases model sparsity (more zero weights).
  - Demonstrated with plots showing how the number of zero weights grows as $\lambda$ increases.

- **PyTorch Autograd:**
  - Used PyTorch’s automatic differentiation to simplify gradient computations for complex models.

## Usage

1. Clone this repository.
2. Open `lab3_regularization_logreg_gd.ipynb` with Jupyter Notebook or Google Colab.
3. Run the cells step by step, following the explanations and visualizations.

## Dependencies

- Python 3.x
- `numpy`
- `matplotlib`
- `scikit-learn`
- `torch`
- `torchvision`

Install required packages using:
```bash
pip install numpy matplotlib scikit-learn torch torchvision
```

## Author

[riddhixraina](https://github.com/riddhixraina)


This lab demonstrates the practical impact of regularization on linear and logistic regression models, both in terms of optimization and model interpretability.  
Feel free to explore, modify, and experiment with the notebook for deeper learning!
