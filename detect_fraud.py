import numpy as np
import tensorflow as tf
from preprocess import load_and_preprocess
from tabular_to_image import convert_dataset
from dcgan import build_generator

# -------------------------------
# CONFIG
# -------------------------------
LATENT_DIM = 100
OPT_ITERS = 100
LR = 0.01
SAMPLES_TO_TEST = 200   # keep small for CPU

# -------------------------------
# LOAD DATA
# -------------------------------
print("Loading data...")
X, y = load_and_preprocess()

X_images = convert_dataset(X)
X_images = (X_images - 0.5) / 0.5

# -------------------------------
# LOAD GENERATOR
# -------------------------------
print("Loading trained generator...")
generator = build_generator()
generator.load_weights("generator.weights.h5")
generator.trainable = False

# -------------------------------
# ANOGAN RECONSTRUCTION FUNCTION
# -------------------------------
def compute_reconstruction_error(image):
    z = tf.Variable(tf.random.normal((1, LATENT_DIM)))
    optimizer = tf.keras.optimizers.Adam(LR)

    for _ in range(OPT_ITERS):
        with tf.GradientTape() as tape:
            generated = generator(z, training=False)
            loss = tf.reduce_mean(tf.square(image - generated))

        grads = tape.gradient(loss, [z])
        optimizer.apply_gradients(zip(grads, [z]))

    final_img = generator(z, training=False)
    error = tf.reduce_mean(tf.square(image - final_img))
    return float(error.numpy())

# -------------------------------
# RUN FRAUD DETECTION
# -------------------------------
print("Running fraud detection...")
errors = []

for i in range(SAMPLES_TO_TEST):
    err = compute_reconstruction_error(X_images[i:i+1])
    errors.append(err)

errors = np.array(errors)

# -------------------------------
# THRESHOLD & RESULTS
# -------------------------------
threshold = np.percentile(errors, 95)
predicted_fraud = errors > threshold

print("\n===== FRAUD DETECTION RESULTS =====")
print(f"Samples tested      : {SAMPLES_TO_TEST}")
print(f"Anomaly threshold   : {threshold:.6f}")
print(f"Fraud detected      : {predicted_fraud.sum()}")
print(f"Normal detected     : {SAMPLES_TO_TEST - predicted_fraud.sum()}")

print("\nFirst 10 reconstruction errors:")
print(errors[:10])

print("\nFraud detection completed successfully ✅")
