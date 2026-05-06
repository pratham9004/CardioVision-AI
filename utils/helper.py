import numpy as np

def validate_input(value, min_val, max_val, field_name):
    if value < min_val or value > max_val:
        raise ValueError(f"{field_name} must be between {min_val} and {max_val}")
    return value

def calculate_risk_percentage(prediction_proba):
    """Calculate risk percentage from prediction probabilities."""
    if prediction_proba is None or len(prediction_proba) == 0:
        return 0
    return float(max(prediction_proba[0]) * 100)

def format_confusion_matrix(cm):
    """Format confusion matrix for display."""
    return {
        'True Negatives': int(cm[0][0]),
        'False Positives': int(cm[0][1]),
        'False Negatives': int(cm[1][0]),
        'True Positives': int(cm[1][1])
    }