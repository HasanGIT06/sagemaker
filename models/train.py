import mlflow
import mlflow.sklearn
import joblib
import os
import tarfile

def train(pipeline, train_scaled):
    mlflow.set_tracking_uri("sqlite:///../mlflow.db")
    X_train = train_scaled.drop("Transported", axis = 1)
    y_train = train_scaled["Transported"]

    with mlflow.start_run() as run:

        pipeline.fit(X_train, y_train)

        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("C", 0.03)
        mlflow.log_param("solver", "liblinear")
        mlflow.log_param("penalty", "l2")
        mlflow.log_param("max_iter", 491)

        mlflow.sklearn.log_model(pipeline, "model")

        os.makedirs("artifacts", exist_ok=True)
        joblib.dump(pipeline, "artifacts/model.pkl")

        with tarfile.open("artifacts/model.tar.gz", "w:gz") as tar:
            tar.add("artifacts/model.pkl", arcname="model.pkl")

        print("Model trained and packaged")
        return run.info.run_id

if __name__ == "__main__":
    train(None)