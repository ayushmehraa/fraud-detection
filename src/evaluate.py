def evaluate_model(model, X_train, y_train, X_test, y_test):
    """
    Evaluate the model on the training and test datasets.

    Parameters:
    - model: The trained model to evaluate.
    - X_train: Features of the training dataset.
    - y_train: Labels of the training dataset.
    - X_test: Features of the test dataset.
    - y_test: Labels of the test dataset.

    Returns:
    - A dictionary containing evaluation metrics for both training and test datasets.
    """
    # Predict on training data
    y_train_pred = model.predict(X_train)
    
    # Predict on test data
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics for training data
    train_precision = precision_score(y_train, y_train_pred)
    train_recall = recall_score(y_train, y_train_pred)
    train_f1 = f1_score(y_train, y_train_pred)
    train_PR_AUC = average_precision_score(y_train, model.predict_proba(X_train)[:, 1])
    train_confusion = confusion_matrix(y_train, y_train_pred)
    
    # Calculate metrics for test data
    test_precision = precision_score(y_test, y_test_pred)
    test_recall = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)
    test_PR_AUC = average_precision_score(y_test, model.predict_proba(X_test)[:, 1])
    test_confusion = confusion_matrix(y_test, y_test_pred)
    
    
    return {
        "train_precision": train_precision,
        "train_recall": train_recall,
        "train_f1": train_f1,
        "train_confusion": train_confusion,
        "train_PR_AUC": train_PR_AUC,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_f1": test_f1,
        "test_confusion": test_confusion,
        "test_PR_AUC": test_PR_AUC
        }  
      