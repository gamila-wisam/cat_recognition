import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16

train_dataset = image_dataset_from_directory(
    "data/train",
    labels='inferred',
    label_mode="binary",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_dataset = image_dataset_from_directory(
    "data/validation",
    labels="inferred",
    label_mode="binary",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)
