import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
import joblib

df = pd.DataFrame({
    'Yillik_Harcama': [
        45000, 1200, 32000, 2500, 48000, 
        1800, 27000, 3100, 999999, 1500,  
        41000, 2200, 36000, 1900, 50000, 
        2800, 29000, 888888, 43000, 1400   #
    ],
    'Islem_Sayisi': [
        85, 3, 60, 5, 92, 
        4, 52, 6, 1, 2, 
        78, 5, 65, 3, 95, 
        7, 55, 2, 80, 3
    ],
    'Musteri_Yorumu': [
        "harika hizmet çok memnunum",
        "uygulama sürekli çöküyor berbat",
        "hızlı teslimat kaliteli ürünler teşekkürler",
        "kargo çok geç geldi hiç memnun kalmadım",
        "müşteri hizmetleri çok ilgili harika deneyim",
        "ürün bozuk çıktı iade süreci berbat",
        "fiyatlar uygun ve güvenilir alışveriş",
        "hesabım sebepsiz kapandı çok kötü",
        "şüpheli işlem yüksek tutarlı deneme",
        "kimseye tavsiye etmem tam bir hayal kırıklığı",
        "her zaman buradan alışveriş yapıyorum süper",
        "ödeme ekranında sürekli hata veriyor",
        "paketleme özenli ve hızlı kargo",
        "destek ekibi hiç yardımcı olmadı berbat",
        "kalite ve hız mükemmel çok memnunum",
        "yanlış ürün gönderildi iptal edeceğim",
        "sorunsuz alışveriş teşekkür ederim",
        "olağandışı yüksek harcama bot işlemi",
        "çok hızlı ve güvenilir platform harika",
        "üyeliğimi iptal edeceğim hizmet çok kötü"
    ],
    'Churn': [
        0, 1, 0, 1, 0, 
        1, 0, 1, 1, 1, 
        0, 1, 0, 1, 0, 
        1, 0, 1, 0, 1
    ]
})

y = df['Churn']
x = df[['Yillik_Harcama','Islem_Sayisi']]

iso = IsolationForest(n_estimators=200, contamination=0.1, random_state=42)
predict = iso.fit_predict(x)
df['anomalies'] = np.where(predict==-1,1,0)


ss = StandardScaler()
x_scaled = ss.fit_transform(x)

kmeans = KMeans(n_clusters = 3, random_state=42, n_init=10)
df['Segment'] = kmeans.fit_predict(x_scaled)


x = df['Musteri_Yorumu']
y=df['Churn']

x_train,x_test,y_train,y_test = train_test_split(x,y,train_size=0.6,random_state=42,stratify=y)

pipe = Pipeline([
    ('count_vectorizer',CountVectorizer(dtype=np.float32)),
    ('LGBM', LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    min_child_samples=1,
    min_data_in_bin=1,
    verbose=-1,
    random_state=42
))
])

pipe.fit(x_train,y_train)

predict = pipe.predict(x_test)

accuracy = accuracy_score(y_test,predict)

joblib.dump(pipe,'model.joblib')
loading_model=joblib.load('model.joblib')
pred= loading_model.predict(["hizmet çok kötü iptal edeceğim"])

print("Anomaliler:\n", df[df['anomalies'] == 1][['Yillik_Harcama', 'Islem_Sayisi']])
print("Test Accuracy:", accuracy)
print("Yeni yorum tahmini:", pred)



