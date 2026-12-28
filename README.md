# HeartDiseasePrediction

# Heart Stroke Prediction Using Machine Learning

## Project Overview

Heart Stroke Prediction is a machine learning-based web application that predicts whether a person is likely to have a heart stroke based on selected health and lifestyle parameters.

The project uses **Logistic Regression**, a supervised machine learning classification algorithm, to make predictions. A Flask-based web application provides an interactive interface where users can enter their information and view the model's prediction.

This project is developed for educational purposes to understand the complete machine learning workflow, from data preprocessing and model training to deployment through a web application.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Web Framework:** Flask
- **Frontend:** HTML, CSS
- **Model Serialization:** Pickle
- **Development Environment:** PyCharm

## Machine Learning Workflow

1. **Data Collection:** Load the heart stroke dataset.
2. **Data Preprocessing:** Handle missing values and convert categorical variables into numerical representations.
3. **Feature Encoding:** Apply Ordinal Encoding to the education feature and numerical mapping to categorical features.
4. **Data Splitting:** Divide the dataset into training and testing sets.
5. **Model Training:** Train a Logistic Regression classification model.
6. **Model Evaluation:** Evaluate the model using classification metrics.
7. **Model Saving:** Save the trained model and encoder using Pickle.
8. **Web Integration:** Load the saved model into a Flask application.
9. **Prediction:** Accept user inputs through an HTML form and display the model prediction.

## Features Used

The model uses the following 15 input features:

| Feature | Description |
|---|---|
| Gender | Gender of the individual |
| Age | Age in years |
| Education | Education level |
| Current Smoker | Current smoking status |
| Cigarettes Per Day | Average cigarettes smoked per day |
| BP Medications | Whether the individual takes BP medication |
| Prevalent Stroke | Previous stroke history |
| Prevalent Hypertension | History of hypertension |
| Diabetes | Diabetes status |
| Total Cholesterol | Total cholesterol level |
| Systolic BP | Systolic blood pressure |
| Diastolic BP | Diastolic blood pressure |
| BMI | Body Mass Index |
| Heart Rate | Heart rate |
| Glucose | Blood glucose level |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
```

### 2. Navigate to the Project Directory

```bash
cd MiniProject3
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask Application

```bash
python app.py
```

### 7. Open the Application

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## Model Information

**Algorithm:** Logistic Regression

Logistic Regression is a supervised machine learning algorithm used for classification problems. It estimates the probability of an input belonging to a particular class.

The model produces a binary prediction:

- **0:** Negative prediction
- **1:** Positive prediction

The prediction represents the output of the trained model and should not be interpreted as a medical diagnosis.



## Disclaimer

This project is developed strictly for educational and learning purposes. It is not intended to diagnose, prevent, or treat heart stroke or any other medical condition. Predictions should not be used as a substitute for professional medical advice.

## Author

Developed as a Machine Learning project using Python, Scikit-learn, and Flask.
