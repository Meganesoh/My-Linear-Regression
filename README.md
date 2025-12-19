# Welcome to My Linear Regression
***

## Task

The goal of this project is to implement a simple linear regression in Python, in order to understand and experiment with the fundamentals of supervised machine learning.
The challenge is to build a model capable of learning the parameters (θ) of a regression line from data, using two methods:
- **Analytical Least Squares Method**
- **Gradient Descent**

## Description

I implemented:
- A linear hypothesis function `h(x, theta)` that calculates predictions.
- A `LeastSquaresRegression` class that trains a model using the analytical formula (Ordinary Least Squares).
- A `GradientDescentOptimizer` class that applies gradient descent to approximate the parameters θ step by step.
- Utility functions for:
- Adding a bias column (θ0).
- Plotting the regression results (`my_plot`) and saving the graph as an image.
- Evaluating the model with the mean square error (MSE).

## Installation

1. Clone the project
```
git clone git@git.us.qwasar.io:my_linear_regression_187550_huadra/my_linear_regression.git
cd my_linear_regression
```
2. Install dependencies: 
- **numpy**
- **matplotlib**
- **scikit-learn**
## Usage

Run the main script to generate data, train the model and display/save the linear regression
```
 python my_linear_regression.py
```
The script:

- Generates random points based on a noisy linear relationship.

- Trains a linear regression model.

- Displays and saves the graph of the regression line.

### The Core Team

NOUBISSI SOH Fressie Megane

<span><i>Made at <a href='https://qwasar.io'>Qwasar SV -- Software Engineering School</a></i></span>
<span><img alt='Qwasar SV -- Software Engineering School's Logo' src='https://storage.googleapis.com/qwasar-public/qwasar-logo_50x50.png' width='20px' /></span>
