import pandas as pd
from sklearn.datasets import load_iris

def load_and_save_data(output_path="data/iris.csv"):
    """Loads Iris dataset and saves it to disk."""
    iris = load_iris(as_frame=True)
    df = iris.frame
    df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'target']
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")

if __name__ == "__main__":
    load_and_save_data()
