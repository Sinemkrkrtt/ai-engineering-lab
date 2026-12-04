from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

class CaliforniaHousingData:
    def __init__(self):
        self.df=None

    def load(self):
        try:
            veri = fetch_california_housing(as_frame=True)
            self.df = veri.frame
            return self.df
        except FileNotFoundError:
            print(f"File not found.")
            return None

    def verı_yukle(self):
        y = self.df['MedHouseVal']
        x = self.df.drop('MedHouseVal', axis=1)
        return x,y

    def veriyi_hazirla(self, x, y):
        x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.7, random_state=42)
        ss= StandardScaler()
        x_train =ss.fit_transform(x_train)
        x_test = ss.transform(x_test)

        return x_train, x_test, y_train, y_test

    def model_egit_ve_degerlendir(self, model, x_train, x_test, y_train, y_test):
        model.fit(x_train, y_train)

        y_tahmin = model.predict(x_test)
        mae = mean_absolute_error(y_test, y_tahmin)

        train_score = model.score(x_train, y_train)
        test_score = model.score(x_test, y_test)

        return train_score, test_score, mae





            





