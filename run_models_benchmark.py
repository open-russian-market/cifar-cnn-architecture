import time
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from utils.data_loader import get_cifar_data
from models import Net_v1, Net_v2, Net_v3, Net_v4, Net_v5, Net_v6, Net_v7, Net_v8, Net_v9, Net_v10, Net_v11, Net_v12
from sklearn.model_selection import train_test_split

# Configuration
BATCH_SIZE = 128
MAX_EPOCHS = 200  # Maximum epochs (early stopping will likely stop sooner)
PATIENCE = 10     # Stop if no improvement for 8 epochs
VALIDATION_SPLIT = 0.1  # Use 10% of training data for validation
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model registry
MODELS = {
    'Net_v1': Net_v1,
    'Net_v2': Net_v2,
    'Net_v3': Net_v3,
    'Net_v4': Net_v4,
    'Net_v5': Net_v5,
    'Net_v6': Net_v6,
    'Net_v7': Net_v7,
    'Net_v8': Net_v8,
    'Net_v9': Net_v9,
    'Net_v10': Net_v10,
    'Net_v11': Net_v11,
    'Net_v12': Net_v12,
}


def count_parameters(model):
    """Count the total number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_validation_split(X_train, y_train, validation_split):
    """Split training data into train/validation sets."""
    # Convert to numpy for sklearn split
    X_train_np = X_train.numpy() if hasattr(X_train, 'numpy') else X_train
    y_train_np = y_train.numpy() if hasattr(y_train, 'numpy') else y_train

    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train_np, y_train_np, test_size=validation_split, random_state=42, stratify=y_train_np
    )

    # Convert back to tensors
    X_train_split = torch.Tensor(X_train_split)
    X_val = torch.Tensor(X_val)
    y_train_split = torch.Tensor(y_train_split).type(torch.LongTensor)
    y_val = torch.Tensor(y_val).type(torch.LongTensor)

    return X_train_split, X_val, y_train_split, y_val


def evaluate_model(model, dataloader, device):
    """Evaluate model on validation/test data."""
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0

    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            val_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

    accuracy = 100.0 * correct / total
    avg_loss = val_loss / total
    return accuracy, avg_loss


def train_and_evaluate_model(model_class, X_train, y_train, X_test, y_test, batch_size=BATCH_SIZE, device=DEVICE):
    """Train a model with early stopping and return training time, epochs used, and test accuracy."""
    model = model_class().to(device)

    # Create validation split from training data
    X_train_split, X_val_split, y_train_split, y_val_split = create_validation_split(X_train, y_train, VALIDATION_SPLIT)

    # Create data loaders
    train_dataset = TensorDataset(X_train_split, y_train_split)
    val_dataset = TensorDataset(X_val_split, y_val_split)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size)

    # Training setup
    optimizer = optim.Adam(model.parameters())

    # Early stopping variables
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0

    # Train with early stopping
    start_time = time.time()
    for epoch in range(MAX_EPOCHS):
        # Training phase
        model.train()
        epoch_train_loss = 0.0

        for batch_idx, (data, target) in enumerate(train_dataloader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()

        # Validation phase
        val_accuracy, avg_val_loss = evaluate_model(model, val_dataloader, device)

        # Early stopping check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    training_time = time.time() - start_time
    epochs_used = epoch + 1  # +1 because epoch starts from 0

    # Evaluate on test set with the best model (current model at early stopping point)
    test_accuracy, test_loss = evaluate_model(model, DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size), device)

    return training_time, epochs_used, test_accuracy


def run_benchmark():
    """Run benchmark on all models and return results."""
    print(f"Running benchmark on {len(MODELS)} models...")
    print(f"Device: {DEVICE}")
    print(f"Early stopping: Max {MAX_EPOCHS} epochs, patience {PATIENCE}")
    print(f"Batch size: {BATCH_SIZE}, Validation split: {VALIDATION_SPLIT:.0%}")
    print("-" * 60)

    # Load and prepare data
    X_train, X_test, y_train, y_test = get_cifar_data()

    # Reshape for PyTorch (N, H, W, C) -> (N, C, H, W)
    X_train = X_train.transpose(0, 3, 1, 2)
    X_test = X_test.transpose(0, 3, 1, 2)

    # Convert to tensors
    X_train = torch.Tensor(X_train)
    X_test = torch.Tensor(X_test)
    y_train = torch.Tensor(y_train).type(torch.LongTensor)
    y_test = torch.Tensor(y_test).type(torch.LongTensor)

    results = []
    for model_name, model_class in MODELS.items():
        print(f"\nBenchmarking {model_name}...")

        # Count parameters
        dummy_model = model_class()
        n_params = count_parameters(dummy_model)
        print(f"Parameters: {n_params:,}")

        # Train and evaluate with early stopping
        training_time, epochs_used, accuracy = train_and_evaluate_model(
            model_class, X_train, y_train, X_test, y_test
        )

        print(f"Epochs trained: {epochs_used}")
        print(f"Training time: {training_time:.2f} s")
        print(f"Test accuracy: {accuracy:.2f} %")

        results.append({
            'model_name': model_name,
            'parameters': n_params,
            'epochs_used': epochs_used,
            'training_time': training_time,
            'accuracy': accuracy
        })

    return results


def plot_accuracy_vs_time(results, save_path=None):
    """Plot accuracy vs training time."""
    model_names = [r['model_name'] for r in results]
    accuracies = [r['accuracy'] for r in results]  # Convert to percentage
    times = [r['training_time'] for r in results]

    plt.figure(figsize=(12, 8))
    plt.scatter(times, accuracies, s=100, alpha=0.7)

    # Add labels for each point
    for i, model_name in enumerate(model_names):
        plt.annotate(model_name, (times[i], accuracies[i]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=10, ha='left')

    plt.xlabel('Training Time (seconds)')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Accuracy vs Training Time')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")

    return plt.gcf()


def plot_accuracy_vs_parameters(results, save_path=None):
    """Plot accuracy vs number of parameters."""
    model_names = [r['model_name'] for r in results]
    accuracies = [r['accuracy'] for r in results]  # Convert to percentage
    params = [r['parameters'] for r in results]

    plt.figure(figsize=(12, 8))
    plt.scatter(params, accuracies, s=100, alpha=0.7)

    # Add labels for each point
    for i, model_name in enumerate(model_names):
        plt.annotate(model_name, (params[i], accuracies[i]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=10, ha='left')

    plt.xlabel('Number of Parameters')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Accuracy vs Number of Parameters')
    plt.xscale('log')  # Log scale for parameters
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")

    return plt.gcf()


if __name__ == '__main__':
    # Run benchmark
    results = run_benchmark()

    # Print summary table
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    print(f"{'Model':<12} {'Parameters':<12} {'Epochs':<8} {'Time (s)':<12} {'Accuracy (%)':<12}")
    print("-" * 88)

    for result in results:
        print(f"{result['model_name']:<12} {result['parameters']:<12,} {result['epochs_used']:<8} {result['training_time']:<12.2f} {result['accuracy']:<12.2f}")

    # Create and save plots
    plot_accuracy_vs_time(results, save_path='accuracy_vs_time.png')
    plot_accuracy_vs_parameters(results, save_path='accuracy_vs_parameters.png')