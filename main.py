import mlflow
from mlflow_setup import setup_mlflow
from data_utils import load_and_prep_data, poison_data
from model_trainer import train_and_evaluate

def run_experiment():
    """
    Main function to run the full data poisoning experiment.
    """
    # 1. Setup MLFlow
    setup_mlflow()
    
    # 2. Load clean data
    X_train_clean, X_test_clean, y_train_clean, y_test_clean = load_and_prep_data()
    
    # 3. Define experiment levels
    poison_levels = [0.0, 0.05, 0.10, 0.50]

    print("\nStarting experiment loop...")

    for level in poison_levels:
        run_name = f"poison_level_{int(level*100)}pct"
        
        # This automatically creates a new run under the experiment set in setup_mlflow
        with mlflow.start_run(run_name=run_name) as run:
            print(f"\n--- Running: {run_name} ---")
            
            # Log the key parameter
            mlflow.log_param("poison_percentage", level)
            
            # 1. Create the poisoned training data for this run
            X_train_poisoned, y_train_poisoned = poison_data(
                X_train_clean, y_train_clean, level
            )
            
            # 2. Train and evaluate
            # We train on the (potentially) POISONED data
            # We evaluate on the CLEAN test data to see the real impact
            model, accuracy, f1 = train_and_evaluate(
                X_train_poisoned, 
                y_train_poisoned, 
                X_test_clean, 
                y_test_clean
            )
            
            print(f"  Validation Accuracy on CLEAN test data: {accuracy:.4f}")
            
            # 3. Log results to MLFlow
            mlflow.log_metric("validation_accuracy", accuracy)
            mlflow.log_metric("validation_f1_weighted", f1)
            
            # Add an input example (e.g., the first 5 rows of training data)
            input_example = X_train_poisoned.head()
            
            # FIX: Use explicit keyword arguments. 'artifact_path' is the correct
            # parameter for mlflow.sklearn.log_model.
            mlflow.sklearn.log_model(
                sk_model=model, 
                artifact_path="model", 
                input_example=input_example
            )

    print("\n--- Experiment complete! ---")
    print("To view results, run 'mlflow ui' in your terminal from this directory.")

if __name__ == "__main__":
    run_experiment()