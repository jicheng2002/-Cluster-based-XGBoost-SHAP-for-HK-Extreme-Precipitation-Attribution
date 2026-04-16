import os
import pandas as pd

def calculate_precipitation_indices(input_csv_folder, output_base_path):
    """
    Batch calculates nine precipitation indices (PI, Pmx, P5days, P95, P99, 
    Days50, Days25, CRD, DatPmx) and stores the results in a structured directory.

    Args:
        input_csv_folder (str): Path to the folder containing source CSV files.
        output_base_path (str): The root directory path for all output results.
    """
    # 1. Define all nine indices and their corresponding folder names
    indices = [
        'PI', 'Pmx', 'P5days', 'P95', 'P99',  # Magnitude
        'Days50', 'Days25',                   # Frequency
        'CRD',                                # Duration
        'DatPmx'                              # Timing
    ]
    
    # 2. Create output directories for all indices
    print("Creating output directories...")
    for index_name in indices:
        os.makedirs(os.path.join(output_base_path, index_name), exist_ok=True)
    print(f"All output directories are ready under '{output_base_path}'.")

    # 3. Get all CSV files from the source folder
    try:
        csv_files = [f for f in os.listdir(input_csv_folder) if f.endswith('.csv')]
        if not csv_files:
            print(f"Warning: No CSV files found in the directory '{input_csv_folder}'.")
            return
    except FileNotFoundError:
        print(f"Error: Source directory not found at '{input_csv_folder}'. Please check the path.")
        return

    # 4. Loop through each station's CSV file for calculation
    for csv_file in csv_files:
        print(f"\n--- Processing station: {csv_file} ---")
        input_filepath = os.path.join(input_csv_folder, csv_file)
        
        try:
            # --- Robust Data Loading and Pre-processing ---
            df = pd.read_csv(input_filepath, header=None, names=['Date', 'Hour', 'Rainfall_mm', 'IsIncomplete'])
            df['Date'] = pd.to_datetime(df['Date'], format='%Y%m%d', errors='coerce')
            df['Rainfall_mm'] = pd.to_numeric(df['Rainfall_mm'], errors='coerce')
            df.dropna(subset=['Date', 'Rainfall_mm'], inplace=True)

            if df.empty:
                print(f"Warning: No valid data found in {csv_file} after cleaning. Skipping file.")
                continue

            df['Hour'] = df['Hour'].astype(int).replace(24, 0)
            df['DateTime'] = df['Date'] + pd.to_timedelta(df['Hour'], unit='h')
            df.set_index('DateTime', inplace=True)

            # --- Aggregate data by day ---
            daily_precip = df['Rainfall_mm'].resample('D').sum()
            
            # --- Calculate all nine indices by year ---
            # 1. Magnitude Indices
            yearly_pi = daily_precip.resample('Y').mean()
            yearly_pmx = daily_precip.resample('Y').max()
            rolling_5day_sum = daily_precip.rolling(window=5, min_periods=5).sum()
            yearly_p5days = rolling_5day_sum.resample('Y').max()
            
            wet_days = daily_precip[daily_precip > 0]
            yearly_p95 = wet_days.resample('Y').apply(lambda x: x.quantile(0.95) if not x.empty else None)
            yearly_p99 = wet_days.resample('Y').apply(lambda x: x.quantile(0.99) if not x.empty else None)
            
            # 2. Frequency Indices (NEW)
            yearly_days50 = (daily_precip >= 50).resample('Y').sum().astype(int)
            yearly_days25 = (daily_precip >= 25).resample('Y').sum().astype(int)
            
            # 3. Duration Index
            is_wet = daily_precip > 0
            wet_day_groups = (is_wet.diff() != 0).cumsum()
            consecutive_counts = is_wet.groupby(wet_day_groups).cumsum()
            yearly_crd = consecutive_counts.resample('Y').max()

            # 4. Timing Index
            date_of_max_precip = daily_precip.resample('Y').apply(lambda x: x.idxmax() if not x.dropna().empty else pd.NaT)
            yearly_datpmx = date_of_max_precip.dt.dayofyear

            # --- Organize and save results ---
            results = {
                'PI': yearly_pi, 'Pmx': yearly_pmx, 'P5days': yearly_p5days,
                'P95': yearly_p95, 'P99': yearly_p99, 'Days50': yearly_days50,
                'Days25': yearly_days25, 'CRD': yearly_crd, 'DatPmx': yearly_datpmx
            }
            
            for index_name, data_series in results.items():
                result_df = pd.DataFrame({
                    'Year': data_series.index.year,
                    index_name: data_series.values
                })
                
                output_path = os.path.join(output_base_path, index_name, csv_file)
                result_df.to_csv(output_path, index=False, float_format='%.4f')
            
            print(f"All nine indices for station {csv_file} have been calculated and saved.")

        except Exception as e:
            print(f"An unexpected error occurred while processing {csv_file}: {e}")

    print("\n======================================")
    print("All station data processing is complete!")
    print(f"Results have been saved to: {output_base_path}")
    print("======================================")


# --- How to use ---
if __name__ == "__main__":
    # Source folder containing your precipitation CSV files
    source_csv_folder = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\HKO-data-CSV"

    # The base directory where index folders (PI, Pmx, etc.) will be created
    output_base_directory = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Pre_Index"
    
    # Run the main function
    calculate_precipitation_indices(source_csv_folder, output_base_directory)