import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler  # Changed from StandardScaler

def generate_synthetic_iris(n_samples_per_class=400):
    """
    Generates a synthetic IRIS dataset with 1200 rows by modeling
    each class as a multivariate normal distribution.
    """
    iris = load_iris()
    X_orig = iris.data
    y_orig = iris.target
    
    X_synthetic = []
    y_synthetic = []
    
    for i in range(3):  # For each class (0, 1, 2)
        # 1. Get original data for this class
        X_class = X_orig[y_orig == i]
        
        # 2. Calculate mean and covariance
        mean = np.mean(X_class, axis=0)
        cov = np.cov(X_class, rowvar=False)
        
        # 3. Generate new samples
        X_gen = np.random.multivariate_normal(mean, cov, n_samples_per_class)
        y_gen = np.full(n_samples_per_class, i)
        
        X_synthetic.append(X_gen)
        y_synthetic.append(y_gen)
        
    # Stack all generated samples
    X = np.vstack(X_synthetic)
    y = np.hstack(y_synthetic)
    
    # Shuffle the dataset
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    
    X = X[indices]
    y = y[indices]
    
    # Convert to DataFrame/Series for consistency
    X_df = pd.DataFrame(X, columns=iris.feature_names)
    y_s = pd.Series(y, name="target")
    
    print(f"Generated synthetic dataset with {X.shape[0]} total samples.")
    return X_df, y_s

def load_and_prep_data():
    """
    Loads the SYNTHETIC IRIS dataset, scales it with RobustScaler, 
    and splits it into clean training and testing sets.
    """
    # Generate 1200 rows (400 per class)
    X, y = generate_synthetic_iris(n_samples_per_class=400)

    # Use RobustScaler for outlier-resistant scaling
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # Use 90% for training (1080 samples), 10% for testing (120 samples)
    X_train_clean, X_test_clean, y_train_clean, y_test_clean = train_test_split(
        X_scaled, y, test_size=0.1, random_state=42, stratify=y
    )
    
    print("Data loaded and prepped: CLEAN train/test split created.")
    return X_train_clean, X_test_clean, y_train_clean, y_test_clean

def poison_data(X_data, y_data, poison_percentage):
    """
    Simulates data poisoning by replacing a percentage of feature data 
    with random noise.
    """
    if poison_percentage == 0.0:
        return X_data.copy(), y_data.copy()
        
    num_samples = len(X_data)
    num_poisoned_samples = int(num_samples * poison_percentage)
    
    X_poisoned = X_data.copy()
    y_poisoned = y_data.copy()
    
    # 1. Get integer positions to poison
    poison_indices_int = np.random.choice(
        num_samples, num_poisoned_samples, replace=False
    )
    
    # 2. Generate noise. RobustScaler centers data around median, 
    #    so we'll use a slightly wider noise range.
    noise = np.random.uniform(
        -5, 5, size=(num_poisoned_samples, X_data.shape[1])
    )
    
    # 3. Inject the poison using .iloc
    X_poisoned.iloc[poison_indices_int] = noise
    
    print(f"  Poisoned {num_poisoned_samples} samples ({poison_percentage*100}%)")
    return X_poisoned, y_poisoned