import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression

class SalesPredictor:
    def __init__(self,data_path):
        self.data_path = data_path
        self.df = None

    def load(self):
        try:
            self.df = pd.read_csv(self.data_path, encoding="unicode_escape")
            return self.df
        except FileNotFoundError:
            print(f"File not found: {self.data_path}")
            return None

    def prepare_features(self):
        self.df['InvoiceDate'] = pd.to_datetime(self.df['InvoiceDate'])
        self.df['Month'] = self.df['InvoiceDate'].dt.month
        self.df['Hour'] = self.df['InvoiceDate'].dt.hour
        self.df = self.df.drop(columns=['InvoiceNo','StockCode','Description','InvoiceDate', 'CustomerID','TotalRevenue'])

        y = self.df[['Quantity']]
        x = self.df.drop('Quantity', axis=1)
        return x,y

    def preprocess_and_split(self,x ,y):
        x_train, x_test, y_train, y_test = train_test_split(x, y,test_size=0.2, random_state=42)

        ohe = OneHotEncoder(handle_unknown='ignore')
        a_train= ohe.fit_transform(x_train[['Country']]).toarray()
        a_test = ohe.transform(x_test[['Country']]).toarray()

        ss = StandardScaler()
        b_train = ss.fit_transform(x_train[['UnitPrice', 'Month', 'Hour']]) 
        b_test = ss.transform(x_test[['UnitPrice', 'Month', 'Hour']]) 

        x_train = pd.concat([pd.DataFrame(a_train), pd.DataFrame(b_train)], axis=1,ignore_index=True)
        x_test = pd.concat([pd.DataFrame(a_test), pd.DataFrame(b_test)], axis=1,ignore_index=True)

        return x_train, x_test, y_train, y_test

    def train_and_evaluate(self,x_train, x_test, y_train, y_test):
        lm = LinearRegression()
        model = lm.fit(x_train, y_train)
        return model.score(x_test, y_test)



