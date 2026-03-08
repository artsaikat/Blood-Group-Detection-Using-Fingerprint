import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img,img_to_array,save_img

st.header('Blood Group Detection From Fingerprint')

test_input = st.file_uploader("Upload an image",type=['png','jpg','jpeg','bmp'])

model = tf.keras.models.load_model('model.h5')

def preprocess_image(file_path):
    img = load_img(file_path,target_size=(64,64))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array,axis=0)
    return img_array
class_names = ['A+', 'A-', 'AB+', 'AB-', 'B+', 'B-', 'O+', 'O-']
if test_input is not None:
    file_path =test_input
    img = preprocess_image(file_path)
    pred = model.predict(img)
    predicted_class = int(np.argmax(pred[0]))
    predicted_label = class_names[predicted_class]
    st.write(predicted_label)
    st.success(f'Your blood group is : {predicted_label}')
else:
    st.warning("Please upload a fingerprint image.")





