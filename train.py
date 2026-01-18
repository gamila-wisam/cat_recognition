import tensorflow as tf
from model import model
from data_loader import train_dataset, validation_dataset




EPOCHS = 5
AUTOTUNE = tf.data.AUTOTUNE


train_dataset = train_dataset.ignore_errors()  #IGNORING CORRUPTED FILES
validation_dataset = validation_dataset.ignore_errors()





train_dataset = (train_dataset.cache().shuffle(1000).repeat().prefetch(AUTOTUNE))

validation_dataset = (validation_dataset.cache().prefetch(AUTOTUNE))



train_steps = 17998 // 16
val_steps   = 4500 // 16

history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    steps_per_epoch=train_steps,
    validation_data=validation_dataset,
    validation_steps=val_steps
)

model.save("cat_classifier.keras")
print("training completed")
