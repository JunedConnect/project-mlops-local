import numpy as np
from sklearn.datasets import fetch_california_housing # https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def main():
    # 1. Load the data. X = the 8 input columns, y = the house price.
    X, y = fetch_california_housing(return_X_y=True, as_frame=True)

    # 2. Split: 80% for the model to learn from, 20% held back for testing.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Create the model and train it.
    model = RandomForestRegressor(n_estimators=100, max_depth=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. Predict prices for the test data the model has never seen.
    predictions = model.predict(X_test)

    # 5. Score it: RMSE is the typical size of the error, in units of $100,000.
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"RMSE: {rmse:.3f}")
    print("Training completed")


if __name__ == "__main__":
    main()
