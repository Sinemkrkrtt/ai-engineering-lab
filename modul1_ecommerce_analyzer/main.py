from processor import DataLoader, DataCleaner, AnomalyDetector, ReportGenerator
from ml_prep import SalesPredictor

if __name__== "__main__":
    loader = DataLoader("data/raw_sales.csv")
    raw_df = loader.load_data()

    if raw_df is not None:   
        cleaner= DataCleaner(raw_df)
        clean_df=(
            cleaner.remove_duplicates()
            .handle_missing_values()
            .fix_data_types()           
            .create_features()
            .get_data()
        )

        detector = AnomalyDetector(clean_df)
        final_df, anomalies_df= (
            detector.filter_invalid_transactions()
            .detect_price_anomalies()
        )

        reporter= ReportGenerator(final_df, anomalies_df)
        reporter.export_results(output_dir="output")

        predictor = SalesPredictor("output/cleaned_sales.csv")
        predictor.load()
        x,y = predictor.prepare_features()
        x_train, x_test, y_train, y_test = predictor.preprocess_and_split(x, y)
        score = predictor.train_and_evaluate(x_train, x_test, y_train, y_test)
        print(f"Model R^2 score: {score:.4f}")



  
    
