# HeartDiseaseDeployment

## Project Overview
This project is an end-to-end machine learning deployment that predicts whether a patient is at risk of heart disease based on clinical parameters. It features a Random Forest classifier trained on clinical data, served via a Flask REST API, and structured for deployment on Render.

## Dataset Description
The model is trained on the Kaggle "Heart Disease Dataset". It contains 14 columns, including 13 numerical features representing clinical metrics such as age, sex, chest pain type (`cp`), resting blood pressure (`trestbps`), serum cholestoral (`chol`), fasting blood sugar (`fbs`), resting electrocardiographic results (`restecg`), maximum heart rate achieved (`thalach`), exercise induced angina (`exang`), ST depression (`oldpeak`), the slope of the peak exercise ST segment (`slope`), number of major vessels (`ca`), and thalassemia (`thal`). The target variable (`target`) indicates the presence (1) or absence (0) of heart disease.

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/AnimeshSingh913/End-to-End-Machine-Learning-Model-Deployment.git
   cd End-to-End-Machine-Learning-Model-Deployment
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the model training script to retrain the model and generate `model.pkl`:
   ```bash
   python train_model.py
   ```
4. Start the Flask server:
   ```bash
   python app.py
   ```

## API Usage Example

**Request**
```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{
           "age": 52, "sex": 1, "cp": 0, "trestbps": 125,
           "chol": 212, "fbs": 0, "restecg": 1, "thalach": 168,
           "exang": 0, "oldpeak": 1.0, "slope": 2, "ca": 2, "thal": 3
         }'
```

**Response**
```json
{
  "prediction": "No Heart Disease Detected"
}
```

## Live Deployment Links
- **GitHub Repository**: [End-to-End-Machine-Learning-Model-Deployment](https://github.com/AnimeshSingh913/End-to-End-Machine-Learning-Model-Deployment.git)
- **Render URL**: `https://end-to-end-machine-learning-model-kffs.onrender.com`

## Conclusion
This project successfully demonstrates a complete machine learning lifecycle, achieving an impressive accuracy of over 98% on the test set using a Random Forest classifier. The primary challenge during deployment was ensuring the environment dependencies and API payload shapes exactly matched the model's expected inputs, preventing runtime schema errors in the production Flask server. Implementing MLOps principles is essential in machine learning projects because it bridges the gap between static model training and scalable software systems. By managing environments and automating REST API exposure, MLOps transforms isolated data science experiments into reliable, testable, and accessible production services that deliver real-world value.
