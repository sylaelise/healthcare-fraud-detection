
import pandas as pd
import requests
from pathlib import Path

# Load the original dataset
folder = Path(__file__).parent
df = pd.read_csv(folder / "healthcare_fraud_detection(in).csv")

# Get unique diagnosis codes
codes = df["Diagnosis_Code"].dropna().unique()

# API URL
url = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search"

results = []

# Collect diagnosis descriptions from the API
for code in codes:
    response = requests.get(
        url,
        params={
            "terms": code,
            "sf": "code",
            "df": "code,name",
            "maxList": 500
        },
        timeout=30
    )

    response.raise_for_status()
    data = response.json()

    description = "No exact match found"

    for item in data[3]:
        if item[0] == code:
            description = item[1]
            break

    results.append({
        "Diagnosis_Code": code,
        "Diagnosis_Description": description
    })

# Convert API results into a DataFrame
diagnosis_data = pd.DataFrame(results)

# Display collected data
print(diagnosis_data.to_string(index=False))

# Save API data to a new CSV file
diagnosis_data.to_csv(
    folder / "diagnosis_descriptions.csv",
    index=False
)

print("API data collection complete!")
