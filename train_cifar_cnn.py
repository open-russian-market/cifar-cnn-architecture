import time
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from utils.data_loader import get_cifar_data
from models import Net_v1, Net_v2, Net_v3, Net_v4, Net_v5, Net_v6, Net_v7, Net_v8, Net_v9, Net_v10, Net_v11, Net_v12
from sklearn.model_selection import train_test_split

BATCH_SIZE = 128
N_EPOCHS = 200  # Set higher, let early stopping decide
PATIENCE = 10   # Stop if no improvement for 10 epochs
VALIDATION_SPLIT = 0.1  # Use 10% of training data for validation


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


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = get_cifar_data()

    # Reshape from (N, 32, 32, 3) to (N, 3, 32, 32) for PyTorch channels-first format
    X_train = X_train.transpose(0, 3, 1, 2)
    X_test = X_test.transpose(0, 3, 1, 2)

    print('X_train.shape', X_train.shape)
    print('X_test.shape', X_test.shape)
    print('y_train.shape', y_train.shape)
    print('y_test.shape', y_test.shape)

    print('-' * 60)
    print('The torch version is {}.'.format(torch.__version__))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Net_v12().to(device)

    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total_params:,}')

    # Convert to tensors and create validation split
    X_train = torch.Tensor(X_train)
    y_train = torch.Tensor(y_train)
    y_train = y_train.type(torch.LongTensor)

    X_train_split, X_val, y_train_split, y_val = create_validation_split(X_train, y_train, VALIDATION_SPLIT)

    # Create data loaders
    train_dataset = TensorDataset(X_train_split, y_train_split)
    val_dataset = TensorDataset(X_val, y_val)
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    # Training setup
    t0 = time.time()
    optimizer = optim.Adam(model.parameters())

    # Early stopping variables
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    train_losses = []
    val_losses = []
    val_accuracies = []

    print("Training with early stopping (patience = {} epochs)".format(PATIENCE))
    print("-" * 60)

    for epoch in range(N_EPOCHS):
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

        avg_train_loss = epoch_train_loss / len(train_dataloader)

        # Validation phase
        val_accuracy, avg_val_loss = evaluate_model(model, val_dataloader, device)

        # Store metrics for plotting
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_accuracy)

        print('Epoch {:3d} | Train Loss: {:.4f} | Val Loss: {:.4f} | Val Acc: {:.2f}%'.format(
            epoch, avg_train_loss, avg_val_loss, val_accuracy))

        # Early stopping check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0
            # Save best model (optional)
            # torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch} (best epoch: {best_epoch})")
            break

    total_train_time = time.time() - t0
    print(f"Total training time: {total_train_time:.2f} seconds")

    # Evaluate on test set with best model
    print("\nEvaluating on test set...")
    test_dataset = TensorDataset(torch.Tensor(X_test), torch.Tensor(y_test).type(torch.LongTensor))
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    test_accuracy, test_loss = evaluate_model(model, test_dataloader, device)
    print(f"Test Accuracy: {test_accuracy:.2f}%")

    # Plot learning curves
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.7, label=f'Best epoch ({best_epoch})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training vs Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Validation Accuracy', color='orange')
    plt.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.7, label=f'Best epoch ({best_epoch})')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Validation Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('learning_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\nLearning curves saved as 'learning_curves.png'")
    # Summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Best epoch: {best_epoch}")
    print(f"Training time: {total_train_time:.2f} seconds")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Early stopping triggered: {patience_counter >= PATIENCE}")
    print("="*60)