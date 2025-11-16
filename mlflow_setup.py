import mlflow
import os

# FIX: Switched from deprecated 'file:./mlruns' to 'sqlite:///mlflow.db'
# This fixes the FutureWarning and is the recommended local backend.
LOCAL_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "iris_poisoning_robustness_test_modular"

def setup_mlflow():
    """
    Sets up the local MLFlow tracking URI and creates or sets the experiment.
    """
    mlflow.set_tracking_uri(LOCAL_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    print(f"MLFlow Setup Complete.")
    print(f"  Tracking URI: {LOCAL_TRACKING_URI}")
    print(f"  Experiment:   '{EXPERIMENT_NAME}'")
    
    return LOCAL_TRACKING_URI, EXPERIMENT_NAME