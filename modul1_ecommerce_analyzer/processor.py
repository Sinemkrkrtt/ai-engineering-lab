import pandas as pd
import numpy as np
import json
import os

class DataLoader:
    def __init__(self,file_path):
        self.file_path = file_path

    def load_data(self):
        try:
          df = pd.read_csv(self.file_path, encoding="unicode_escape")
          print(f"Veri başarıyla yüklendi. Boyut: {df.shape}")
          return df
        except FileNotFoundError:
            print(f"File not found: {self.file_path}")
            return None

    def get_initial_stats(self, df):
        return{
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates":int(df.duplicated().sum())
        }

class DataCleaner:
    def __init__(self,df):
        self.df = df.copy()

    def remove_duplicates(self):
        self.df.drop_duplicates(inplace=True)
        return self

    def handle_missing_values(self):
        self.df.dropna(subset=["CustomerID", "Description"],inplace=True)
        return self

    def fix_data_types(self):
        self.df["InvoiceDate"] = pd.to_datetime(self.df["InvoiceDate"])
        self.df["CustomerID"] = self.df["CustomerID"].astype(int)
        return self

    def create_features(self):
        self.df["TotalRevenue"] = self.df["Quantity"] * self.df["UnitPrice"]
        return self

    def get_data(self):
        return self.df

class AnomalyDetector:
    def __init__(self,df):
        self.df = df.copy()

    def filter_invalid_transactions(self):
        self.df = (self.df[(self.df["Quantity"] > 0) & (self.df["UnitPrice"] > 0)])
        return self 

    def detect_price_anomalies(self):
        prices = self.df["UnitPrice"].to_numpy()
        mean_prices = np.mean(prices)
        std_prices = np.std(prices)
        threshold = mean_prices + (std_prices * 3)
        anomalies_df = self.df[self.df["UnitPrice"] > threshold]
        normal_df= self.df[self.df["UnitPrice"] <= threshold]
        return normal_df,anomalies_df

class ReportGenerator:
    def __init__(self,clean_df, anomalies_df):
        self.clean_df = clean_df
        self.anomalies_df = anomalies_df

    def generate_summary(self):
        return{
        "total_valid_transactions": int(len(self.clean_df)),
        "total_anomalies_detected": int(len(self.anomalies_df)),
        "total_revenue": round(float(self.clean_df["TotalRevenue"].sum()), 2),
        "top_5_countries": self.clean_df.groupby("Country")["TotalRevenue"].sum().sort_values(ascending=False).head(5).round(2).to_dict(),
        "top_5_products": self.clean_df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(5).to_dict()
        }

    def export_results(self, output_dir="output"):
        os.makedirs(output_dir, exist_ok=True)
        self.clean_df.to_csv(f"{output_dir}/cleaned_sales.csv", index=False)

        summary = self.generate_summary()
        with open(f"{output_dir}/summary_report.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=4)

        print(f"Raporlar başarıyla '{output_dir}/' klasörüne kaydedildi.")


