import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error as sk_mse

def h(x, theta):
    """Linear hypothesis h(x) = θᵀx"""
    x = np.array(x)
    theta = np.array(theta)
    
    if x.ndim == 1:
        return float(np.dot(theta, x))
    else:
        result = np.dot(x, theta)
        return result.reshape(-1, 1)

def mean_squared_error(y_predicted, y_label):
    """Calculation of the MSE"""
    if len(y_label) != len(y_predicted):
        raise ValueError("y_label and y_predicted lists must have the same length.")

    sum_squared_errors = 0
    for i in range(len(y_label)):
        error = y_label[i] - y_predicted[i]
        sum_squared_errors += error ** 2

    mse = sum_squared_errors / len(y_label)
    return mse

def bias_column(X):
    """Adds a column of 1 (bias)"""
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])

def my_plot(X, y, y_new):
    """Displays the points and the regression line"""
    plt.scatter(X, y, color='blue')
    plt.plot(X, y_new, color='red')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.show()

def f(theta, X, y):
    """
    Cost function (MSE)
    """
    m = len(y)
    predictions = X.dot(theta)
    return (1/(2*m)) * np.sum((predictions - y) ** 2)

def fprime(theta, X, y):
    """
    Gradient of the cost function
    """
    m = len(y)
    predictions = X.dot(theta)
    return (1/m) * X.T.dot(predictions - y)
    
class LeastSquaresRegression():
    def __init__(self):
        self.theta_ = None

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.theta_ = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
        return self
    
    def predict(self, X):
        X = np.array(X)
        return X.dot(self.theta_)

class GradientDescentOptimizer:
    
    def __init__(self, f, fprime, start, learning_rate=0.1): 
        self.f_ = f                       # The function
        self.fprime_ = fprime             # The gradient of f
        self.current_ = np.array(start, dtype=np.float64)  # Ensure it's a numpy array with float64
        self.f_ = f
        self.fprime_ = fprime
        self.current_ = start.reshape(-1, 1)  # Ensure start is a column vector
        self.learning_rate_ = learning_rate
        self.history_ = [np.array(start, dtype=np.float64)]    # Save history as attributes
        self.history_ = [self.current_.flatten()]

    def step(self):
        """Take a gradient descent step"""
        # Calculate the gradient
        gradient = self.fprime_(self.current_)
        
        # Ensure gradient is a numpy array
        gradient = np.array(gradient, dtype=np.float64)
        
        # Update current position
        gradient = self.fprime_(self.current_)
        self.current_ = self.current_ - self.learning_rate_ * gradient
        
        # Store in history
        self.history_.append(np.array(self.current_, dtype=np.float64))
        self.history_.append(self.current_.flatten())

    def optimize(self, iterations=100):
        """Run gradient descent for specified number of iterations"""
        for _ in range(iterations):
            self.step()

    def getCurrentValue(self):
        """Getter for current_"""
        return self.current_
        
        return self.current_.flatten()

    def print_result(self):
        """Print optimization results"""
        print("Best theta found is " + str(self.current_))
        current_val = self.getCurrentValue()
        print("Best theta found is " + str(current_val))
        print("Value of f at this theta: f(theta) = " + str(self.f_(self.current_)))
        print("Value of f prime at this theta: f'(theta) = " + str(self.fprime_(self.current_)))

if __name__ == "__main__":

    X = 4 * np.random.rand(100, 1)
    y = 10 + 2 * X + np.random.randn(100, 1)

    X_new = bias_column(X)

    print(X[:5])
    print(" ---- ")
    print(X_new[:5])

    model = LeastSquaresRegression()
    model.fit(X_new, y)

    print(model.theta_)

    y_new = model.predict(X_new)

    my_plot(X, y, y_new)
    
    grad = GradientDescentOptimizer(f, fprime, np.random.normal(size=(2,)), 0.1)
    grad.optimize(10)
    grad.print_result()
