import flask
from flask import Flask,render_template,request
import pandas as pd
import numpy as np
import sklearn
import pickle
import warnings
warnings.filterwarnings("ignore")


app = Flask(__name__)

with open("AdaBoostModel.pkl",'rb') as f:
    model = pickle.load(f)

with open("encoder.pkl",'rb') as f:
    encoder = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=['POST'])
def predict():
    gender = request.form["Gender"]
    age = int(request.form["age"])
    education = request.form["education"]
    currentsmoker = int(request.form["currentSmoker"])
    cigsPerDay = float(request.form["cigsPerDay"])
    BPMeds = float(request.form["BPMeds"])
    prevalentStroke = int(request.form["prevalentStroke"])
    prevalentHyp = int(request.form["prevalentHyp"])
    diabetes = int(request.form["diabetes"])
    totChol = float(request.form["totChol"])
    sysBP = float(request.form["sysBP"])
    diaBP = float(request.form["diaBP"])
    BMI = float(request.form["BMI"])
    heartRate = float(request.form["heartRate"])
    glucose = float(request.form["glucose"])

    gender = {'Male':1,'Female':0}[gender]
    education = encoder.transform([[education]])[0][0]
    # prevalentStroke = {'No':0,'Yes':1}[prevalentStroke]

    features = np.array([[gender,age,education,currentsmoker,cigsPerDay,BPMeds,prevalentStroke,prevalentHyp,diabetes,totChol,sysBP,diaBP,BMI,heartRate,glucose]])
    heartstroke = model.predict(features)[0]

    result = ''
    if heartstroke==0:
        result = "Positive: Heart Stroke Detected"
    else:
        result = "Negative: No Heart Stroke Detected"
    return render_template("index.html",prediction=result)


if __name__ == "__main__":
    app.run(debug=True)