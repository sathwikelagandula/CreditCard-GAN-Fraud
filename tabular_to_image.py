import numpy as np

def transaction_to_image(transaction):
    padded = np.pad(transaction, (0, 784 - len(transaction)))
    image = padded.reshape(28, 28, 1)
    return image

def convert_dataset(X):
    images = []
    for row in X:
        images.append(transaction_to_image(row))
    return np.array(images)
