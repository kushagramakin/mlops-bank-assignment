import os
import shutil
import pandas as pd
import great_expectations as gx

def run_validation():
    # Paths matching your folder structure
    raw_path = os.path.join("data", "raw", "bank-additional.csv")
    valid_dir = os.path.join("data", "raw", "valid")
    invalid_dir = os.path.join("data", "raw", "invalid")

    if not os.path.exists(raw_path):
        print(f"No raw data found at {raw_path}")
        return

    print("Starting Data Quality Validation...")
    
    # Read the data and wrap it directly in a Great Expectations DataFrame
    df = pd.read_csv(raw_path)
    ge_df = gx.from_pandas(df)
    
    # Rule 1: Columns must match exactly what the model expects
    expected_columns = ["age", "job", "marital", "education", "default", "housing", "loan", 
                        "contact", "month", "day_of_week", "duration", "campaign", "pdays", 
                        "previous", "poutcome", "emp.var.rate", "cons.price.idx", 
                        "cons.conf.idx", "euribor3m", "nr.employed", "y"]
    
    res1 = ge_df.expect_table_columns_to_match_ordered_list(column_list=expected_columns)
    
    # Rule 2: Age shouldn't be negative or unrealistically high
    res2 = ge_df.expect_column_values_to_be_between(column="age", min_value=18, max_value=120)
    
    # Rule 3: Target variable 'y' must only contain 'yes' or 'no'
    res3 = ge_df.expect_column_values_to_be_in_set(column="y", value_set=["yes", "no"])

    # Evaluate overall success
    success = res1.success and res2.success and res3.success
    
    filename = os.path.basename(raw_path)
    if success:
        print("✅ Data Quality Validation Passed! Moving to valid folder...")
        shutil.move(raw_path, os.path.join(valid_dir, filename))
    else:
        print("❌ Data Quality Validation Failed! Moving to invalid folder...")
        shutil.move(raw_path, os.path.join(invalid_dir, filename))

if __name__ == "__main__":
    run_validation()