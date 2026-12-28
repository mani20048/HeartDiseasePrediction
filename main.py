import numpy as np
import pandas as pd
import sklearn
import sys
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import pickle
import warnings
warnings.filterwarnings("ignore")

class LogisticModel:
    def __init__(self,path):
        try:
            self.path = path
            self.df = pd.read_csv(path)
            self.df = self.df.dropna()
            self.df['HeartStroke'] = self.df['HeartStroke'].map({'No':0,'Yes':1}).astype(int)
            self.df['Gender'] = self.df['Gender'].map({'Female':0,'Male':1})
            self.df['prevalentStroke'] = self.df['prevalentStroke'].map({'No':0,'Yes':1})
            self.encoder = OrdinalEncoder(categories=[['Uneducated','PrimarySchool','Graduate','PostGraduate']])
            # self.df['education'] = self.encoder.fit_transform(self.df[['education']])
            self.X = self.df.drop(columns=['HeartStroke'])
            self.y = self.df['HeartStroke']
            self.y = self.df.iloc[:,-1]
            self.X_train,self.X_test,self.y_train,self.y_test = train_test_split(self.X,self.y,test_size=0.2,random_state=42)
            self.X_train = self.X_train.copy()
            self.X_test = self.X_test.copy()
            self.X_train['education'] = self.encoder.fit_transform(self.X_train[['education']])
            self.X_test['education'] = self.encoder.transform(self.X_test[['education']])
            print(self.X_train.shape)
            print(self.y_train.shape)
            print(self.X_test.shape)
            print(self.y_test.shape)
        except Exception as e:
            error_type,error_msg,error_line = sys.exc_info()
            print(f"Error is from {error_line.tb_lineno} due to {error_type}")
            print(f"Reason: {error_msg}")

    def training(self):
        try:
            self.cls = LogisticRegression()
            self.cls.fit(self.X_train,self.y_train)
            self.train_pred = self.cls.predict(self.X_train)
        except Exception as e:
            error_type,error_msg,error_line = sys.exc_info()
            print(f"Error Line: {error_line.tb_lineno}")
            print(f"error type: {error_type}")
            print(f"Reason: {error_msg}")
    def train_metrics(self):
        try:
            print("Training Metrics")
            print(f"Train Accuracy Score: {accuracy_score(self.y_train,self.train_pred)}")
            print(f"confusion_matrix: {confusion_matrix(self.y_train,self.train_pred)}")
            print(f"Classification Report: {classification_report(self.y_train,self.train_pred)}")
        except Exception as e:
            error_type,error_msg,error_line = sys.exc_info()
            print(f"Error Line: {error_line.tb_lineno}")
            print(f"error type: {error_type}")
            print(f"Reason: {error_msg}")
    def testing(self):
        try:
            self.test_pred = self.cls.predict(self.X_test)
        except Exception as e:
            error_type,error_msg,error_line = sys.exc_info()
            print(f"Error Line: {error_line.tb_lineno}")
            print(f"error type: {error_type}")
            print(f"Reason: {error_msg}")
    def test_metrics(self):
        try:
            print("Testing Metrics")
            print(f"Test Accuracy Score: {accuracy_score(self.y_test, self.test_pred)}")
            print(f"Confusion_matrix: {confusion_matrix(self.y_test, self.test_pred)}")
            print(f"Classification Report: {classification_report(self.y_test, self.test_pred)}")
        except Exception as e:
            error_type,error_msg,error_line = sys.exc_info()
            print(f"Error Line: {error_line.tb_lineno}")
            print(f"error type: {error_type}")
            print(f"Reason: {error_msg}")

    def sample_input(self):
        try:
            sample = pd.DataFrame(
                [[0, 47, 1, 0, 0.0, 0.0, 0, 0, 0, 223.0, 120.0, 74.0, 20.27, 80.0, 76.0]],
                columns=self.X_train.columns
            )
            result = self.cls.predict(sample)[0]
            if result == 1:
                print(f"Yes")
            else:
                print(f"No")


        except Exception as e:
            error_type, error_msg, error_line = sys.exc_info()
            print(f"Error Line: {error_line.tb_lineno}")
            print(f"error type: {error_type}")
            print(f"Reason: {error_msg}")


    def save_model(self):
        try:
            with open("AdaBoostModel.pkl","wb") as f:
                pickle.dump(self.cls,f)

            with open("encoder.pkl", "wb") as f:
                pickle.dump(self.encoder, f)
        except Exception as e:
            error_type,error_msg,error_line = sys.exc_info()
            print(f"Error Line: {error_line.tb_lineno}")
            print(f"error type: {error_type}")
            print(f"Reason: {error_msg}")

if __name__ == "__main__":
    try:
        dataset = r"D:\ProjectsFolder\MLprojects\MiniProject3\updated_heart_disease.csv"
        adaboost = LogisticModel(dataset)
        adaboost.training()
        adaboost.train_metrics()
        adaboost.testing()
        adaboost.test_metrics()
        adaboost.sample_input()
        adaboost.save_model()

    except Exception as e:
        error_type,error_msg,error_line = sys.exc_info()
        print(f"Error is from {error_line.tb_lineno} due to {error_type}")
        print(f"Reason: {error_msg}")
