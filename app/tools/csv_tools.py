import os
from typing import Optional, List, Dict, Any
import pandas as pd
from langchain_core.tools import tool


UPLOADS_DIR = os.getenv("UPLOADS_DIR", "/app/uploads")


@tool
def analyze_table(filename: str, directory: Optional[str] = None) -> str:
    target_dir = directory or UPLOADS_DIR
    file_path = os.path.join(target_dir, filename)

    try:
        if not os.path.exists(file_path):
            return f"File not found: {filename}"

        df = pd.read_csv(file_path)

        summary = f"CSV File: {filename}\n"
        summary += f"Number of rows: {len(df)}\n"
        summary += f"Number of columns: {len(df.columns)}\n"
        summary += f"\nColumns:\n"

        for col in df.columns:
            dtype = df[col].dtype
            null_count = df[col].isnull().sum()
            summary += f"  - {col} ({dtype})"
            if null_count > 0:
                summary += f" - {null_count} null values"
            summary += "\n"

        summary += f"\nFirst few rows:\n{df.head(3).to_string()}"

        return summary

    except Exception as e:
        return f"Error analyzing table {filename}: {str(e)}"


@tool
def show_top_rows(filename: str, n: int = 10, directory: Optional[str] = None) -> str:
    target_dir = directory or UPLOADS_DIR
    file_path = os.path.join(target_dir, filename)

    try:
        if not os.path.exists(file_path):
            return f"File not found: {filename}"

        df = pd.read_csv(file_path)

        if len(df) == 0:
            return f"The file {filename} is empty."

        n = min(n, len(df))
        result = f"Top {n} rows of {filename}:\n\n"
        result += df.head(n).to_string()

        return result

    except Exception as e:
        return f"Error reading table {filename}: {str(e)}"


@tool
def classify_columns(filename: str, directory: Optional[str] = None) -> str:
    target_dir = directory or UPLOADS_DIR
    file_path = os.path.join(target_dir, filename)

    try:
        if not os.path.exists(file_path):
            return f"File not found: {filename}"

        df = pd.read_csv(file_path)

        if len(df) == 0:
            return f"The file {filename} is empty."

        result = f"Column classification for {filename}:\n\n"

        for col in df.columns:
            result += f"Column: {col}\n"
            result += f"  Data Type: {df[col].dtype}\n"

            # Infer content type
            null_count = df[col].isnull().sum()
            unique_count = df[col].nunique()
            total_count = len(df)

            result += f"  Null Values: {null_count} ({null_count/total_count*100:.1f}%)\n"
            result += f"  Unique Values: {unique_count} ({unique_count/total_count*100:.1f}%)\n"

            # Content type inference
            if df[col].dtype in ['int64', 'float64']:
                if unique_count / total_count < 0.05:
                    content_type = "Categorical (numeric)"
                else:
                    content_type = "Numeric"

                result += f"  Min: {df[col].min()}\n"
                result += f"  Max: {df[col].max()}\n"
                result += f"  Mean: {df[col].mean():.2f}\n"

            elif df[col].dtype == 'object':
                # Try to parse as datetime
                try:
                    pd.to_datetime(df[col], errors='raise')
                    content_type = "DateTime"
                except:
                    if unique_count / total_count < 0.05:
                        content_type = "Categorical"
                    else:
                        content_type = "Text"

            else:
                content_type = "Unknown"

            result += f"  Content Type: {content_type}\n"

            # Sample values
            sample_values = df[col].dropna().head(3).tolist()
            result += f"  Sample Values: {sample_values}\n\n"

        return result

    except Exception as e:
        return f"Error classifying columns in {filename}: {str(e)}"


@tool
def add_column_to_csv(
    filename: str,
    new_column_name: str,
    formula: str,
    output_filename: str,
    directory: Optional[str] = None
) -> str:
    target_dir = directory or UPLOADS_DIR
    input_path = os.path.join(target_dir, filename)
    output_path = os.path.join(target_dir, output_filename)

    try:
        if not os.path.exists(input_path):
            return f"File not found: {filename}"

        df = pd.read_csv(input_path)

        # Evaluate formula for each row
        try:
            df[new_column_name] = df.apply(lambda row: eval(formula), axis=1)
        except Exception as e:
            return f"Error evaluating formula: {str(e)}"

        # Save to output file
        df.to_csv(output_path, index=False)

        return f"Successfully added column '{new_column_name}' and saved to {output_filename}"

    except Exception as e:
        return f"Error adding column to {filename}: {str(e)}"


@tool
def filter_csv(
    filename: str,
    condition: str,
    output_filename: str,
    directory: Optional[str] = None
) -> str:
    target_dir = directory or UPLOADS_DIR
    input_path = os.path.join(target_dir, filename)
    output_path = os.path.join(target_dir, output_filename)

    try:
        if not os.path.exists(input_path):
            return f"File not found: {filename}"

        df = pd.read_csv(input_path)

        # Filter rows
        try:
            filtered_df = df[df.apply(lambda row: eval(condition), axis=1)]
        except Exception as e:
            return f"Error evaluating condition: {str(e)}"

        # Save to output file
        filtered_df.to_csv(output_path, index=False)

        return f"Successfully filtered {len(filtered_df)} rows and saved to {output_filename}"

    except Exception as e:
        return f"Error filtering {filename}: {str(e)}"


@tool
def get_top_rows_by_column(
    filename: str,
    column: str,
    n: int = 1,
    condition: str = "",
    output_filename: str = "",
    directory: Optional[str] = None
) -> str:
    target_dir = directory or UPLOADS_DIR
    input_path = os.path.join(target_dir, filename)

    try:
        if not os.path.exists(input_path):
            return f"File not found: {filename}"

        df = pd.read_csv(input_path)

        # Apply filter condition if provided
        if condition:
            try:
                df = df[df.apply(lambda row: eval(condition), axis=1)]
            except Exception as e:
                return f"Error evaluating condition: {str(e)}"

        if len(df) == 0:
            return "No rows match the filter condition"

        # Sort by column and get top N
        if column not in df.columns:
            return f"Column '{column}' not found in {filename}"

        top_df = df.nlargest(n, column)

        # Save or return
        if output_filename:
            output_path = os.path.join(target_dir, output_filename)
            top_df.to_csv(output_path, index=False)
            return f"Successfully saved top {len(top_df)} row(s) to {output_filename}"
        else:
            return f"Top {n} row(s) by {column}:\n\n" + top_df.to_string()

    except Exception as e:
        return f"Error getting top rows from {filename}: {str(e)}"


@tool
def get_csv_statistics(filename: str, directory: Optional[str] = None) -> str:
    target_dir = directory or UPLOADS_DIR
    file_path = os.path.join(target_dir, filename)

    try:
        if not os.path.exists(file_path):
            return f"File not found: {filename}"

        df = pd.read_csv(file_path)

        if len(df) == 0:
            return f"The file {filename} is empty."

        # Get statistics for numeric columns
        numeric_df = df.select_dtypes(include=['int64', 'float64'])

        if numeric_df.empty:
            return f"No numeric columns found in {filename}"

        result = f"Statistical summary for {filename}:\n\n"
        result += numeric_df.describe().to_string()

        return result

    except Exception as e:
        return f"Error getting statistics for {filename}: {str(e)}"


@tool
def query_csv(
    filename: str,
    condition: str,
    directory: Optional[str] = None
) -> str:
    target_dir = directory or UPLOADS_DIR
    file_path = os.path.join(target_dir, filename)

    try:
        if not os.path.exists(file_path):
            return f"File not found: {filename}"

        df = pd.read_csv(file_path)

        if len(df) == 0:
            return f"The file {filename} is empty."

        # Filter rows
        try:
            filtered_df = df[df.apply(lambda row: eval(condition), axis=1)]
        except Exception as e:
            return f"Error evaluating condition: {str(e)}"

        if len(filtered_df) == 0:
            return f"No rows match the condition: {condition}"

        result = f"Found {len(filtered_df)} rows matching condition: {condition}\n\n"
        result += filtered_df.to_string()

        return result

    except Exception as e:
        return f"Error querying {filename}: {str(e)}"


# List of tools that require approval
APPROVAL_REQUIRED_TOOLS = ["add_column_to_csv", "filter_csv", "get_top_rows_by_column"]


def get_csv_tools() -> List:
    return [
        analyze_table,
        show_top_rows,
        classify_columns,
        add_column_to_csv,
        filter_csv,
        get_csv_statistics,
        query_csv,
        get_top_rows_by_column
    ]
