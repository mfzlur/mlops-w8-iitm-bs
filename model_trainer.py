from sklearn.linear_model import SGDClassifier  # Changed from LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

def train_and_evaluate(X_train, y_train, X_test, y_test):
    """
    Trains a robust SGDClassifier model and returns the model
    and its performance metrics on the test set.
    """
    # 1. Train the model
    # Use 'modified_huber' loss, which is robust to outliers/noise
    model = SGDClassifier(
        loss='modified_huber', 
        max_iter=1000, 
        tol=1e-3, 
        random_state=42,
        early_stopping=True,  # Stop when validation score is not improving
        n_iter_no_change=10
    )
    model.fit(X_train, y_train)
    
    # 2. Evaluate the model
    preds = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    
    return model, accuracy, f1