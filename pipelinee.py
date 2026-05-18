import pandas as pd
from feature_engineering.feature_engineering import feature_engineering
from data.data_ingestion import ingest_data
from preprocessing.preprocessing import preprocess_data
from models.train import train
from models.evaluation import evaluate
from pipeline.sklearn_pipeline import build_churn_pipeline

def run_pipeline():
    print("=" * 50)
    print("Step 1: Data Ingestion")
    ingest_data()
    df = pd.read_csv("data/ingested/train.csv")
    
    print("Step 2: Feature Engineering")
    df = feature_engineering(df)
    
    print("\nStep 3: Preprocessing")
    train_df, test_df, cat_features, num_features = preprocess_data(df, is_train=True)
    print(train_df.dtypes)
    pipeline = build_churn_pipeline(num_features, cat_features)

    print("\nStep 4: Training")
    run_id = train(pipeline, train_df)

    print("\nStep 5: Evaluation")
    evaluate(test_df, run_id)

    print("\nNext steps:")
    print("  Make the s3 bucket with:\n\n  aws s3 mb s3://leohasan-bucket --region us-east-1\n\n  and upload with:")
    print(f"\n  aws s3 cp artifacts/model.tar.gz s3://leohasan-bucket/churn/model.tar.gz\n")

if __name__ == "__main__":
    run_pipeline()