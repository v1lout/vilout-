import numpy as np
import torch

def calculate_mae(predictions, targets):
    """Calculate Mean Absolute Error"""
    return np.mean(np.abs(np.array(predictions) - np.array(targets)))

def calculate_accuracy(predictions, targets, tolerance=12.0):
    """Calculate accuracy within tolerance (in months)"""
    errors = np.abs(np.array(predictions) - np.array(targets))
    within_tolerance = np.sum(errors <= (tolerance / 12.0))  # Convert to years
    return (within_tolerance / len(predictions)) * 100.0

def calculate_metrics(predictions, targets):
    """Calculate all metrics"""
    mae = calculate_mae(predictions, targets)
    accuracy_1yr = calculate_accuracy(predictions, targets, tolerance=12.0)
    accuracy_6mo = calculate_accuracy(predictions, targets, tolerance=6.0)
    
    return {
        'mae': mae,
        'accuracy_1yr': accuracy_1yr,
        'accuracy_6mo': accuracy_6mo
    }