import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os


model = tf.keras.models.load_model("cat_classifier.keras")

test_folder = "test_images"

if not os.path.exists(test_folder):
    os.makedirs(test_folder)
    print(f"{test_folder} IS CREATED, ADD IMAGES TO TEST!")


def predict_image(img_path):
    try:
        img = image.load_img(img_path, target_size=(128, 128))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)  

        prediction = model.predict(img_array, verbose=0)[0][0]

        label = "CAT" if prediction > 0.5 else "NOT CAT "

        print(f"{os.path.basename(img_path)} is {label} (score: {prediction:.3f})")

    except Exception as e:
        print(f"Error Processing {img_path}: {e}")


for file in os.listdir(test_folder):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        predict_image(os.path.join(test_folder, file))
