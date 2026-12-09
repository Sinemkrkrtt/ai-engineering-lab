import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score,classification_report

df = pd.read_csv('churn.csv')

df= df.dropna()
df= df.drop_duplicates()

df= df.drop(columns=['customerID','TotalCharges'])

df = pd.get_dummies(df, drop_first=True)

y = df['Churn_Yes']
x= df.drop('Churn_Yes', axis=1)

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.7, random_state=42)

log= LogisticRegression(max_iter=1000)
model0=log.fit(x_train,y_train)
y_pred0= model0.predict(x_test)
score0test=model0.score(x_test,y_test)
score0train=model0.score(x_train,y_train)


rf= RandomForestClassifier(n_estimators=100, random_state=42,max_depth=5)
model1= rf.fit(x_train,y_train)
y_pred1=model1.predict(x_test)
score1test=model1.score(x_test,y_test)
score1train= model1.score(x_train,y_train)

model2= xgb.XGBClassifier(max_depth=3, learning_rate=0.1, n_estimators=100, random_state=42)
model2.fit(x_train,y_train)
y_pred2=model2.predict(x_test)
score2test=model2.score(x_test,y_test)
score2train=model2.score(x_train,y_train)

# print("=== Logistic Regression ===")
# print(score0test)
# print(score0train)
# print("=== Random Forest ===")
# print(score1test)
# print(score1train)
# print("=== XGBoost ===")
# print(score2test)
# print(score2train)

scores0= cross_val_score(model0,x,y,cv=5)
scores1=cross_val_score(model1,x,y,cv=5)
scores2=cross_val_score(model2,x,y,cv=5)

# print("=== Logistic Regression ===")
# print(scores0)
# print(scores0.mean())
# print("=== Random Forest ===")
# print(scores1)
# print(scores1.mean())
# print("=== XGBoost ===")
# print(scores2)
# print(scores2.mean())

matrix0= confusion_matrix(y_test,y_pred0)
matrix1= confusion_matrix(y_test,y_pred1)
matrix2= confusion_matrix(y_test,y_pred2)

# print("=== Logistic Regression ===")
# print(matrix0)
# print("=== Random Forest ===")
# print(matrix1)
# print("=== XGBoost ===")
# print(matrix2)


precision0=precision_score(y_test,y_pred0)
recall0=recall_score(y_test,y_pred0)
f1score0=f1_score(y_test,y_pred0)

precision1=precision_score(y_test,y_pred1)
recall1=recall_score(y_test,y_pred1)
f1score1=f1_score(y_test,y_pred1)

precision2=precision_score(y_test,y_pred2)
recall2=recall_score(y_test,y_pred2)
f1score2=f1_score(y_test,y_pred2)

# print("=== Logistic Regression ===")
# print(classification_report(y_test,y_pred0))    
# print("=== Random Forest ===")
# print(classification_report(y_test,y_pred1))
# print("=== XGBoost ===")
# print(classification_report(y_test,y_pred2))


