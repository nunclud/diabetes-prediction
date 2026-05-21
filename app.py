import gradio as gr
import tensorflow as tf
import numpy as np
import pandas as pd
import joblib

# Load the model and scaler
model = tf.keras.models.load_model('experimental_diabetes_model.h5')
scaler = joblib.load('scaler.pkl')

# Define the prediction function
def predict_diabetes(pregnancies, glucose, bloodpressure, skinthickness, insulin, bmi, diabetespedigreefunction, age):
    input_data = pd.DataFrame([[
        pregnancies, glucose, bloodpressure, skinthickness, insulin, bmi, diabetespedigreefunction, age
    ]], columns=[
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
    ])
    
    # Scale the input data
    scaled_data = scaler.transform(input_data)
    
    # Make prediction
    prediction_proba = model.predict(scaled_data)[0][0]
    
    if prediction_proba >= 0.5:
        prediction_text = "⚠️ Diabetic"
        confidence = f"Confidence: {prediction_proba:.2%}"
    else:
        prediction_text = "✅ Non-Diabetic"
        confidence = f"Confidence: {(1-prediction_proba):.2%}"
    
    return prediction_text, confidence

# Create Gradio interface
demo = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="📊 Pregnancies", minimum=0, maximum=17, value=3),
        gr.Number(label="🩸 Glucose (mg/dL)", minimum=0, maximum=199, value=120),
        gr.Number(label="❤️ Blood Pressure (mmHg)", minimum=0, maximum=122, value=70),
        gr.Number(label="📏 Skin Thickness (mm)", minimum=0, maximum=99, value=20),
        gr.Number(label="💉 Insulin (mu U/ml)", minimum=0, maximum=846, value=80),
        gr.Number(label="⚖️ BMI", minimum=0.0, maximum=67.1, value=32.0),
        gr.Number(label="📈 Diabetes Pedigree Function", minimum=0.078, maximum=2.42, value=0.47),
        gr.Number(label="🎂 Age (years)", minimum=21, maximum=81, value=33)
    ],
    outputs=[
        gr.Textbox(label="Prediction", lines=2),
        gr.Textbox(label="Probability / Confidence")
    ],
    title="🩺 Diabetes Risk Predictor",
    description="Enter patient health metrics to predict diabetes risk using a TensorFlow neural network model.",
    article="This model is for educational purposes only. Always consult a healthcare professional.",
    theme="soft"
)

# Launch the interface
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)