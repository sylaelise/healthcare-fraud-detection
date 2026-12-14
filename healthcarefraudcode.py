import pandas as pd
from pathlib import Path

data_path = Path(__file__).parent / "healthcare_fraud_detection(in).csv"

claims = pd.read_csv(data_path)

print(claims.head())
print(claims.shape)