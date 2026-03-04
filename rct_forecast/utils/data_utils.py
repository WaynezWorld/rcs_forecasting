"""
Data utilities for RCT forecast project
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
import logging

logger = logging.getLogger(__name__)


def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Perform basic data quality checks
    
    Args:
        df: DataFrame to check
        
    Returns:
        Dictionary with data quality metrics
    """
    
    quality_report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024,
        'null_counts': df.isnull().sum().to_dict(),
        'null_percentages': (df.isnull().sum() / len(df) * 100).to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'data_types': df.dtypes.to_dict()
    }
    
    # Numeric column statistics
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    if len(numeric_columns) > 0:
        quality_report['numeric_stats'] = df[numeric_columns].describe().to_dict()
    
    # Date column info
    date_columns = df.select_dtypes(include=['datetime64']).columns
    if len(date_columns) > 0:
        date_info = {}
        for col in date_columns:
            date_info[col] = {
                'min_date': df[col].min(),
                'max_date': df[col].max(),
                'date_range_days': (df[col].max() - df[col].min()).days
            }
        quality_report['date_info'] = date_info
    
    return quality_report


def clean_currency_column(series: pd.Series) -> pd.Series:
    """
    Clean currency column by removing symbols and converting to numeric
    
    Args:
        series: Series with currency values
        
    Returns:
        Cleaned numeric series
    """
    if series.dtype == 'object':
        # Remove currency symbols and commas
        cleaned = (series.astype(str)
                  .str.replace(r'[$,£€¥]', '', regex=True)
                  .str.replace(r'[()]', '', regex=True)
                  .str.strip())
        
        # Convert to numeric
        return pd.to_numeric(cleaned, errors='coerce')
    
    return series


def handle_outliers(series: pd.Series, method: str = 'iqr', 
                   factor: float = 1.5) -> pd.Series:
    """
    Handle outliers in a numeric series
    
    Args:
        series: Numeric series
        method: Method to use ('iqr', 'zscore')
        factor: Factor for outlier detection
        
    Returns:
        Series with outliers handled
    """
    
    if method == 'iqr':
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        
        # Cap outliers
        return series.clip(lower=lower_bound, upper=upper_bound)
    
    elif method == 'zscore':
        mean = series.mean()
        std = series.std()
        
        # Cap values beyond factor standard deviations
        lower_bound = mean - factor * std
        upper_bound = mean + factor * std
        
        return series.clip(lower=lower_bound, upper=upper_bound)
    
    else:
        raise ValueError(f"Unknown outlier method: {method}")


def aggregate_by_period(df: pd.DataFrame, date_column: str, 
                       target_column: str, group_columns: List[str] = None,
                       period: str = 'M', agg_func: str = 'sum') -> pd.DataFrame:
    """
    Aggregate data by time period
    
    Args:
        df: Input DataFrame
        date_column: Name of date column
        target_column: Name of target column to aggregate
        group_columns: Additional columns to group by
        period: Time period ('M' for month, 'Q' for quarter, 'Y' for year)
        agg_func: Aggregation function ('sum', 'mean', 'count')
        
    Returns:
        Aggregated DataFrame
    """
    
    df_copy = df.copy()
    
    # Ensure date column is datetime
    df_copy[date_column] = pd.to_datetime(df_copy[date_column])
    
    # Create period column
    if period == 'M':
        period_col = df_copy[date_column].dt.to_period('M')
    elif period == 'Q':
        period_col = df_copy[date_column].dt.to_period('Q')
    elif period == 'Y':
        period_col = df_copy[date_column].dt.to_period('Y')
    else:
        raise ValueError(f"Unsupported period: {period}")
    
    df_copy['period'] = period_col
    
    # Define grouping columns
    group_cols = ['period']
    if group_columns:
        group_cols.extend(group_columns)
    
    # Aggregate
    if agg_func == 'sum':
        result = df_copy.groupby(group_cols)[target_column].sum().reset_index()
    elif agg_func == 'mean':
        result = df_copy.groupby(group_cols)[target_column].mean().reset_index()
    elif agg_func == 'count':
        result = df_copy.groupby(group_cols)[target_column].count().reset_index()
    else:
        raise ValueError(f"Unsupported aggregation function: {agg_func}")
    
    # Convert period back to datetime
    result[date_column] = result['period'].dt.start_time
    result = result.drop('period', axis=1)
    
    return result


def fill_missing_periods(df: pd.DataFrame, date_column: str, 
                        group_columns: List[str] = None,
                        freq: str = 'MS') -> pd.DataFrame:
    """
    Fill missing time periods in the data
    
    Args:
        df: Input DataFrame
        date_column: Name of date column
        group_columns: Columns to group by when filling
        freq: Frequency for missing periods ('MS' for month start)
        
    Returns:
        DataFrame with missing periods filled
    """
    
    df_copy = df.copy()
    df_copy[date_column] = pd.to_datetime(df_copy[date_column])
    
    if group_columns:
        # Fill missing periods for each group
        filled_dfs = []
        
        for group_vals, group_df in df_copy.groupby(group_columns):
            # Create complete date range for this group
            date_range = pd.date_range(
                start=group_df[date_column].min(),
                end=group_df[date_column].max(),
                freq=freq
            )
            
            # Create complete DataFrame for this group
            complete_df = pd.DataFrame({date_column: date_range})
            
            # Add group columns
            if isinstance(group_vals, tuple):
                for i, col in enumerate(group_columns):
                    complete_df[col] = group_vals[i]
            else:
                complete_df[group_columns[0]] = group_vals
            
            # Merge with original data
            merged_df = complete_df.merge(group_df, on=[date_column] + group_columns, how='left')
            filled_dfs.append(merged_df)
        
        result = pd.concat(filled_dfs, ignore_index=True)
    
    else:
        # Fill missing periods globally
        date_range = pd.date_range(
            start=df_copy[date_column].min(),
            end=df_copy[date_column].max(),
            freq=freq
        )
        
        complete_df = pd.DataFrame({date_column: date_range})
        result = complete_df.merge(df_copy, on=date_column, how='left')
    
    return result.sort_values(date_column).reset_index(drop=True)


def calculate_growth_rates(df: pd.DataFrame, value_column: str, 
                          date_column: str, group_columns: List[str] = None,
                          periods: int = 1) -> pd.DataFrame:
    """
    Calculate growth rates for time series data
    
    Args:
        df: Input DataFrame
        value_column: Column with values to calculate growth for
        date_column: Date column for sorting
        group_columns: Columns to group by for growth calculation
        periods: Number of periods for growth calculation
        
    Returns:
        DataFrame with growth rate columns added
    """
    
    df_copy = df.copy()
    df_copy = df_copy.sort_values([date_column] + (group_columns or []))
    
    if group_columns:
        # Calculate growth rates within groups
        df_copy[f'{value_column}_growth_rate'] = (
            df_copy.groupby(group_columns)[value_column]
            .pct_change(periods=periods)
        )
        
        df_copy[f'{value_column}_growth_absolute'] = (
            df_copy.groupby(group_columns)[value_column]
            .diff(periods=periods)
        )
    else:
        # Calculate growth rates globally
        df_copy[f'{value_column}_growth_rate'] = (
            df_copy[value_column].pct_change(periods=periods)
        )
        
        df_copy[f'{value_column}_growth_absolute'] = (
            df_copy[value_column].diff(periods=periods)
        )
    
    return df_copy


def detect_seasonality(df: pd.DataFrame, value_column: str, 
                      date_column: str, period: int = 12) -> Dict[str, Any]:
    """
    Detect seasonality patterns in time series data
    
    Args:
        df: Input DataFrame
        value_column: Column with values to analyze
        date_column: Date column
        period: Expected seasonal period (12 for monthly data)
        
    Returns:
        Dictionary with seasonality information
    """
    
    df_copy = df.copy()
    df_copy[date_column] = pd.to_datetime(df_copy[date_column])
    df_copy = df_copy.sort_values(date_column)
    
    # Simple seasonal decomposition approach
    values = df_copy[value_column].dropna()
    
    if len(values) < 2 * period:
        return {
            'seasonal_strength': 0,
            'has_seasonality': False,
            'message': f'Insufficient data for seasonality detection (need at least {2 * period} points)'
        }
    
    # Calculate seasonal indices
    seasonal_indices = []
    for i in range(period):
        season_values = values[i::period]
        if len(season_values) > 0:
            seasonal_indices.append(season_values.mean())
        else:
            seasonal_indices.append(0)
    
    # Calculate seasonal strength
    overall_mean = values.mean()
    seasonal_variation = np.std(seasonal_indices)
    overall_variation = np.std(values)
    
    seasonal_strength = seasonal_variation / overall_variation if overall_variation > 0 else 0
    
    return {
        'seasonal_strength': seasonal_strength,
        'has_seasonality': seasonal_strength > 0.1,  # Threshold can be adjusted
        'seasonal_indices': seasonal_indices,
        'overall_mean': overall_mean,
        'seasonal_variation': seasonal_variation,
        'overall_variation': overall_variation
    }