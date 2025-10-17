import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

def mse(y_true, y_pred):
    n = len(y_true)
    return np.sum((y_true - y_pred)**2) / n

def variance_explained(y_true, y_pred):
    ss_residual = np.sum((y_true - y_pred)**2)
    ss_total = np.sum((y_true - np.mean(y_true))**2)
    
    if ss_total < 1e-10:
        return 0.0
        
    return 1 - (ss_residual / ss_total)

def gradientDescent(X, y, a=0.01, max_iter=10000, m=0, b=0):
    n = len(X)
    X = np.asarray(X).flatten()
    
    for _ in range(max_iter):
        y_hat = m * X + b
        error = y_hat - y
        m_grad = (2.0 / n) * np.sum(error * X)
        b_grad = (2.0 / n) * np.sum(error)
        m = m - a * m_grad
        b = b - a * b_grad
        
    return m, b

def gradientDescent_multi(X, y, a=0.001, max_iter=10000):
    n_samples, n_features = X.shape
    X_b = np.c_[np.ones((n_samples, 1)), X]
    theta = np.zeros(n_features + 1, dtype=np.float64) 
    loss_history = []
    a = 0.01 
    
    for _ in range(max_iter):
        y_hat = X_b.dot(theta)
        error = y_hat - y
        current_loss = mse(y, y_hat)
        loss_history.append(current_loss)
        gradients = (2.0 / n_samples) * X_b.T.dot(error)
        theta = theta - a * gradients
        
    return theta, loss_history

def log_transform(X):
    return np.log(X + 1)

def normalize_train_test(X_train, X_test):
    min_vals = X_train.min()
    max_vals = X_train.max()
    range_vals = max_vals - min_vals
 
    range_vals[range_vals == 0] = 1 
    X_train_norm = (X_train - min_vals) / range_vals
    X_test_norm = (X_test - min_vals) / range_vals
    
    return X_train_norm, X_test_norm

try:
    df = pd.read_csv('Concrete_Data.csv')
    df.columns = [col.strip().strip('"') for col in df.columns]
    test_start_idx = 500 
    test_end_idx = 630  
    
    train_df = pd.concat([df.iloc[:test_start_idx], df.iloc[test_end_idx:]])
    test_df = df.iloc[test_start_idx:test_end_idx]
    
    predictor_cols = df.columns[:8]
    response_col = df.columns[8]
    
    X_train = train_df[predictor_cols].reset_index(drop=True)
    y_train = train_df[response_col].reset_index(drop=True)

    X_test = test_df[predictor_cols].reset_index(drop=True)
    y_test = test_df[response_col].reset_index(drop=True)

    
    X_train_log = log_transform(X_train)
    X_test_log = log_transform(X_test)
    
    X_train_processed, X_test_processed = normalize_train_test(X_train_log, X_test_log)
    
    
    final_theta, loss_history = gradientDescent_multi(
        X_train_processed.values, 
        y_train.values, 
        max_iter=10000 
    )
    
    X_train_b = np.c_[np.ones((len(X_train_processed), 1)), X_train_processed]
    y_pred_train = X_train_b.dot(final_theta)
    train_mse = mse(y_train, y_pred_train)
    train_ve = variance_explained(y_train, y_pred_train)
    
    X_test_b = np.c_[np.ones((len(X_test_processed), 1)), X_test_processed]
    y_pred_test = X_test_b.dot(final_theta)
    
    test_mse  = mse(y_test, y_pred_test)
    test_ve   = variance_explained(y_test, y_pred_test)

    X_ols = sm.add_constant(X_train_processed)
    ols_model = sm.OLS(y_train, X_ols)
    ols_results = ols_model.fit()
    p_values = ols_results.pvalues.drop('const')
  
    print("\n" + "=" * 60)
    print("OPTIMAL MODEL RESULTS (Custom Gradient Descent)")
    print("=" * 60)
    print("FINAL MODEL PARAMETERS (Theta):")
    print(f"  Intercept (b): {final_theta[0]:.4f}")
    for i, col in enumerate(predictor_cols):
        print(f"  {col}: {final_theta[i+1]:.4f}")
    print("-" * 60)

    print("\nPERFORMANCE METRICS:")
    print("TRAINING SET:")
    print(f"  Training MSE: {train_mse:.3f}")
    print(f"  Training VE / R²: {train_ve:.3f}")
    
    print("\nTESTING SET:")
    print(f"  Testing MSE: {test_mse:.3f}")
    print(f"  Testing VE / R²: {test_ve:.3f} ")
    print("-" * 60)

    print("\nSTATISTICAL SIGNIFICANCE (P-Values from OLS):")
    for col, p_val in p_values.items():
        print(f"  {col}: {p_val:.4f}")
    print("=" * 60)
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history)
    plt.title('MSE Loss Over Gradient Descent Iterations')
    plt.xlabel('Iteration')
    plt.ylabel('Mean Squared Error (MSE)')
    plt.grid(True)
    plt.show()
    # ----------------------------
except FileNotFoundError:
    print("\nAn error occurred: 'Concrete_Data.csv' not found.")
except Exception as e:
    print(f"\nAn unexpected error occurred during execution: {e}")
