# Robustness Testing with Data Poisoning & MLFlow

This project is a modular MLOps pipeline to simulate a data poisoning attack on a machine learning model. It demonstrates how to use MLFlow to track the degradation in model performance as the training data quality gets worse.

## Overview

This pipeline moves beyond the simple 150-row IRIS dataset by:

- **Generating Synthetic Data**: Creating a larger, more realistic 1200-row dataset by modeling the original IRIS classes
- **Using Robust Components**: Implementing a `RobustScaler` and an `SGDClassifier` with `modified_huber` loss to build a model that is inherently more resistant to outliers and noise

## Project Structure

The project is broken into four distinct, modular files:

```

.
├── mlflow_setup.py    \# Configures MLFlow tracking URI
├── data_utils.py      \# Data generation, scaling, and poisoning functions
├── model_trainer.py   \# Model training and evaluation
├── main.py           \# Main orchestrator
└── mlflow.db         \# SQLite database (generated after first run)

```

### File Descriptions

- **`mlflow_setup.py`**: Configures the MLFlow tracking URI to use a local `sqlite:///mlflow.db` database
- **`data_utils.py`**:
  - Generates a 1200-row synthetic IRIS dataset
  - Scales data using `RobustScaler` (resistant to outliers)
  - Contains the `poison_data` function, which injects random noise into a specified percentage of the training data
- **`model_trainer.py`**:
  - Trains a robust `SGDClassifier` model
  - Evaluates the model on a clean test set
- **`main.py`**: The main orchestrator. It runs the full experiment loop, iterating through different poisoning levels (0%, 5%, 10%, 50%) and logging all parameters and metrics to MLFlow

## How to Run

### 1. Setup

First, install the necessary Python libraries:

```

pip install -U scikit-learn pandas numpy mlflow

```

### 2. Run the Experiment

You will need **two terminals** open in the project directory.

#### Terminal 1: Run the Experiment Pipeline

This script will set up MLFlow, generate the data, and run all four training loops (0%, 5%, 10%, 50%).

```

python main.py

```

You will see output as it runs each experiment:

```

MLFlow Setup Complete.
Tracking URI: sqlite:///mlflow.db
Experiment:   'iris_poisoning_robustness_test_modular'
Generated synthetic dataset with 1200 total samples.
Data loaded and prepped: CLEAN train/test split created.

Starting experiment loop...

--- Running: poison_level_0pct ---
Validation Accuracy on CLEAN test data: 0.9583

--- Running: poison_level_5pct ---
Poisoned 54 samples (5.0%)
Validation Accuracy on CLEAN test data: 0.9417

--- Running: poison_level_10pct ---
Poisoned 108 samples (10.0%)
Validation Accuracy on CLEAN test data: 0.9083

--- Running: poison_level_50pct ---
Poisoned 540 samples (50.0%)
Validation Accuracy on CLEAN test data: 0.4500

--- Experiment complete! ---

```

#### Terminal 2: Launch the MLFlow UI

From the same directory, run the MLFlow UI server:

```

mlflow ui

```

### 3. View Results

1. Open your browser and navigate to [http://127.0.0.1:5000](http://127.0.0.1:5000)
2. Click on the **`iris_poisoning_robustness_test_modular`** experiment
3. Select all four runs and click **"Compare"**
4. This will give you a clear table and set of charts (like a Parallel Coordinates plot) showing the direct relationship between the `poison_percentage` parameter and the `validation_accuracy` metric

This will visually confirm how increasing the data poisoning level degrades the performance of your robust model.

## Key Features

- **Modular Design**: Separate files for setup, data utilities, model training, and orchestration
- **MLFlow Integration**: Complete experiment tracking with parameters, metrics, and model artifacts
- **Robust Architecture**: Uses `RobustScaler` and `SGDClassifier` with `modified_huber` loss
- **Data Poisoning Simulation**: Demonstrates model resilience under adversarial conditions
- **Visual Analysis**: Compare experiments through MLFlow UI with parallel coordinate plots

## Expected Results

| Poisoning Level | Expected Accuracy |
|-----------------|-------------------|
| 0% (Clean)      | ~94-95%          |
| 5%              | ~84%             |
| 10%             | ~60-61%          |
| 50%             | ~53%             |

## Requirements

- Python 3.7+
- scikit-learn
- pandas
- numpy
- mlflow

