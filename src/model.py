import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

def train_and_save_model(data_path="data/iris.csv", model_path="models/model.pkl"):
    """Trains a simple Logistic Regression model."""
    df = pd.read_csv(data_path)
    X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    
    joblib.dump(model, model_path)
    print(f"Model trained and saved to {model_path}")
    
    # Simple evaluation for staging purposes
    score = model.score(X_test, y_test)
    print(f"Test Score: {score:.4f}")
    
if __name__ == "__main__":
    train_and_save_model()
