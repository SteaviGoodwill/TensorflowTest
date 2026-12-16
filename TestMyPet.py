# DT069A Laboration 1
# This code will need tensorflow, matplotlib, and pillow to be installed. Use pip to install them.

# Imports
import tensorflow as tf
import numpy as np

# Load our pre trained model
model = tf.keras.models.load_model('saved_model.keras')

# Load single image
test_image = tf.keras.preprocessing.image.load_img('images/mypet.jpg', target_size=(150, 150))
test_image = tf.keras.preprocessing.image.img_to_array(test_image) / 255
test_image = np.expand_dims(test_image, axis = 0)

# Predict using model
prediction = model.predict(test_image)
print ("Test image evaluation: ", prediction)
if prediction > 0.5:
    print ("Test image is of category: dog")
else:
    print ("Test image is of category: cat")