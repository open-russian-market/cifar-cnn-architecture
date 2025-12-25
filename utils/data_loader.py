import tensorflow as tf
import numpy as np


def get_cifar_data():
    # Load CIFAR-10 dataset
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # Convert to float32 and normalize to [0, 1]
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    # Convert labels to int32 and flatten
    y_train = y_train.astype(np.int32).flatten()
    y_test = y_test.astype(np.int32).flatten()

    print('np.min(X_train), np.max(X_train)', np.min(X_train), np.max(X_train))
    print('np.min(X_test), np.max(X_test)', np.min(X_test), np.max(X_test))

    print('X_train.shape', X_train.shape)
    print('X_test.shape', X_test.shape)
    print('y_train.shape', y_train.shape)
    print('y_test.shape', y_test.shape)

    print('X_train.dtype', X_train.dtype)
    print('X_test.dtype', X_test.dtype)
    print('y_train.dtype', y_train.dtype)
    print('y_test.dtype', y_test.dtype)

    unique, counts = np.unique(y_train, return_counts=True)
    print('unique: counts (train)', dict(zip(unique, counts)))

    unique, counts = np.unique(y_test, return_counts=True)
    print('unique: counts (test)', dict(zip(unique, counts)))

    return X_train, X_test, y_train, y_test
