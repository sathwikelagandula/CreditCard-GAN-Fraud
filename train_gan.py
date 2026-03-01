import numpy as np
from preprocess import load_and_preprocess
from tabular_to_image import convert_dataset
from dcgan import build_generator, build_discriminator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input
from tensorflow.keras.optimizers import Adam

# Load and preprocess data
X, y = load_and_preprocess()

# Use ONLY normal transactions
X = X[y == 0]

# Convert tabular data to images
X_images = convert_dataset(X)

# Normalize images to [-1, 1]
X_images = (X_images - 0.5) / 0.5

# Build models
generator = build_generator()
discriminator = build_discriminator()

# Compile discriminator
discriminator.compile(
    loss="binary_crossentropy",
    optimizer=Adam(0.0002, 0.5),
    metrics=["accuracy"]
)

# Build GAN
discriminator.trainable = False
z = Input(shape=(100,))
fake_img = generator(z)
validity = discriminator(fake_img)

gan = Model(z, validity)
gan.compile(
    loss="binary_crossentropy",
    optimizer=Adam(0.0002, 0.5)
)

# Training parameters
epochs = 2000
batch_size = 64
half_batch = batch_size // 2

# Training loop
for epoch in range(epochs):
    # ---------------------
    #  Train Discriminator
    # ---------------------
    idx = np.random.randint(0, X_images.shape[0], half_batch)
    real_imgs = X_images[idx]

    noise = np.random.normal(0, 1, (half_batch, 100))
    fake_imgs = generator.predict(noise, verbose=0)

    d_loss_real = discriminator.train_on_batch(
        real_imgs, np.ones((half_batch, 1))
    )
    d_loss_fake = discriminator.train_on_batch(
        fake_imgs, np.zeros((half_batch, 1))
    )

    # -----------------
    #  Train Generator
    # -----------------
    noise = np.random.normal(0, 1, (batch_size, 100))
    valid_labels = np.ones((batch_size, 1))

    g_loss = gan.train_on_batch(noise, valid_labels)

    if epoch % 200 == 0:
        print(
            f"Epoch {epoch} | "
            f"D Loss: {(d_loss_real[0] + d_loss_fake[0]) / 2:.4f} | "
            f"G Loss: {g_loss:.4f}"
        )

# ✅ SAVE WEIGHTS (KERAS 3 SAFE)
generator.save_weights("generator.weights.h5")
print("✅ Generator weights saved as generator.weights.h5")
