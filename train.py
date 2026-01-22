import mlflow
import mlflow.sklearn 
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error , r2_score
from sklearn.linear_model import LinearRegression , Ridge
from sklearn.ensemble import RandomForestRegressor , GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


from data.load_data import load_dataset

mlflow.set_experiment("seoul-bike-demand")

df = load_dataset()

X = df.drop(columns = ["Target" ,"Date"])
y = df["Target"]

categorical_cols = ["Seasons" , "Holiday" , "Functioning Day"]

numeric_cols = [
    "Hour",
    "Temperature", 
    "Humidity",
    "Wind speed", 
    "Visibility",
    "Dew point temperature",
    "Solar Radiation",
    "Rainfall"]

X_train , X_test , y_train , y_test = train_test_split(
    X , y , test_size= 0.2 , random_state=42
)

preprocessor = ColumnTransformer(
    transformers= [
        ("num" , StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)


models = {
    "LinearRegression" : LinearRegression(),
    "Ridge" : Ridge(alpha=1.0),
    "RandomForest" : RandomForestRegressor(n_estimators=100 , random_state=42),
    "GradientBoosting" : GradientBoostingRegressor(random_state=42)
}

best_rmse = float("inf")
best_model = None

for name , model in models.items():
    with mlflow.start_run(run_name = name):

        pipeline = Pipeline([
            ("preproceesor" , preprocessor),
            ("model" , model)
        ])

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test , preds))
        r2 = r2_score(y_test , preds) 

        mlflow.log_metric("RMSE" , rmse )
        mlflow.log_metric("R2" , r2)

        mlflow.sklearn.log_model(
            sk_model = pipeline, 
            artifact_path = "model"

        )

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline

joblib.dump(best_model, "model.pkl")
print(f"Best Model Saved As Model.pkl | RMSE : {best_rmse:.2f}")

