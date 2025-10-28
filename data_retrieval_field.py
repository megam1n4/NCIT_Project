import requests
from sqlalchemy import create_engine, text
import pandas as pd
import time
from io import StringIO
from datetime import timedelta
import os
from dotenv import load_dotenv
import logging

# --- Data Retrieval Period (Easily modifiable) ---
START_DATE = "2025-10-08 00:00:00"
END_DATE = "2025-10-09 23:59:59"

# Load environment variables
dotenv_path = os.path.join(os.path.dirname(__file__), "credentials.env")
load_dotenv(dotenv_path)

# Database and API Configurations
ZENTRA_API_KEY = os.getenv('ZENTRA_API_KEY')
THINGSPEAK_API_KEY = os.getenv('THINGSPEAK_API_KEY_FIELD')
DATABASE_CONFIG = {
    'user': os.getenv('DB_USER'),
    'password': os.getenv('DB_PASSWORD'),
    'host': os.getenv('DB_HOST'),  
    'database': 'iot_field',
    'port': os.getenv('DB_PORT') 
}

connection_string = (
    f"mysql+pymysql://{DATABASE_CONFIG['user']}:{DATABASE_CONFIG['password']}@"
    f"{DATABASE_CONFIG['host']}:{DATABASE_CONFIG['port']}/{DATABASE_CONFIG['database']}"
)

# Create a database engine for the iot_field schema
engine = create_engine(connection_string)

ZENTRA_API_URL = "https://zentracloud.com/api/v4/get_readings/"
THINGSPEAK_CHANNEL_ID_FIELD = '3048887'
THINGSPEAK_API_URL_FIELD = f'https://api.thingspeak.com/channels/{THINGSPEAK_CHANNEL_ID_FIELD}/feeds.json'
ZENTRA_DEVICE_SN_1 = "z6-15099"
ZENTRA_DEVICE_SN_2 = "z6-29158"

# --- ZentraCloud Functions (Working and untouched) ---
def zentra_retrieve_data_for_period(device_sn, period_start, period_end):
    """Retrieves ZentraCloud data for a given device and time period."""
    headers = {
        "Authorization": f"Token {ZENTRA_API_KEY}",
        "accept": "application/json"
    }
    
    page_num = 1
    per_page = 2000
    all_data = []

    while True:
        params = {
            "device_sn": device_sn,
            "start_date": period_start,
            "end_date": period_end,
            "output_format": "df",
            "page_num": page_num,
            "per_page": per_page,
            "sort_by": "desc"
        }
        
        response = requests.get(ZENTRA_API_URL, headers=headers, params=params)
        if response.status_code == 429:
            print("ZENTRA rate limit reached. Waiting for 62 seconds...")
            time.sleep(62)
            continue
        elif response.status_code != 200:
            print(f"Error retrieving ZENTRA data: {response.status_code}")
            break

        try:
            content = response.json()
            if 'data' in content and content['data']:
                df = pd.read_json(StringIO(content['data']), orient='split')
                if df.empty:
                    break
                all_data.append(df)
                page_num += 1
            else:
                break
        except Exception as e:
            print(f"Error processing ZENTRA data: {e}")
            break

    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print("\n--- Raw ZENTRA Data Fetched ---")
        print(f"Columns fetched: {combined_df.columns.tolist()}")
        return combined_df
    return pd.DataFrame()

def zentra_pivot_and_insert_readings(df, device_sn, db_engine):
    """Pivots ZentraCloud data and inserts it into the corresponding table, filtering for specific metrics."""
    if df.empty or 'datetime' not in df.columns:
        print(f"Error: DataFrame for {device_sn} is empty or missing 'datetime'.")
        return

    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce', utc=True)
    df['timestamp'] = df['datetime'].dt.tz_convert('America/Chicago')
    df['timestamp'] = df['timestamp'].dt.floor('h')
    
    df_filtered = df[df['sensor_name'].isin(['TEROS 11', 'TEROS 21'])].copy()

    if df_filtered.empty:
        print(f"No TEROS 11 or TEROS 21 data found for {device_sn}.")
        return

    df_filtered['unique_sensor'] = df_filtered['sensor_name'] + '_Port_' + df_filtered['port_num'].astype(str) + '_' + df_filtered['measurement']
    df_pivot = df_filtered.pivot_table(index='timestamp', columns='unique_sensor', values='value', aggfunc='mean').reset_index()
    
    df_db = pd.DataFrame()
    df_db['timestamp'] = df_pivot['timestamp'].dt.tz_localize(None)

    if device_sn == ZENTRA_DEVICE_SN_1:
        table_name = 'z6-15099_w-t&c-b-2_readings'
        df_db['TEROS_11_-_Water_Content_Port_3'] = df_pivot.get('TEROS 11_Port_3_Water Content', pd.NA)
        df_db['TEROS_11_-_Water_Content_Port_5'] = df_pivot.get('TEROS 11_Port_5_Water Content', pd.NA)
        df_db['TEROS_21_-_Matric_Potential_Port_4'] = df_pivot.get('TEROS 21_Port_4_Matric Potential', pd.NA)
        df_db['TEROS_21_-_Matric_Potential_Port_6'] = df_pivot.get('TEROS 21_Port_6_Matric Potential', pd.NA)
    else:
        table_name = 'z6-29158_c-t-2_env_readings'
        df_db['TEROS_11_-_Water_Content_Port_1'] = df_pivot.get('TEROS 11_Port_1_Water Content', pd.NA)
        df_db['TEROS_11_-_Water_Content_Port_3'] = df_pivot.get('TEROS 11_Port_3_Water Content', pd.NA)
        df_db['TEROS_21_-_Matric_Potential_Port_2'] = df_pivot.get('TEROS 21_Port_2_Matric Potential', pd.NA)
        df_db['TEROS_21_-_Matric_Potential_Port_4'] = df_pivot.get('TEROS 21_Port_4_Matric Potential', pd.NA)

    df_db = df_db.round(2)

    print("\n--- Data Ready for Database Insertion ---")
    print(f"Inserting into table: {table_name}")

    try:
        with db_engine.connect() as conn:
            temp_table_name = f"temp_{table_name.lower()}"
            df_db.to_sql(temp_table_name, con=conn, if_exists='replace', index=False)
            
            cols = ", ".join([f"`{c}`" for c in df_db.columns])
            update_cols = ", ".join([f"`{c}`=VALUES(`{c}`)" for c in df_db.columns if c != 'timestamp'])
            
            insert_query = text(f"""
                INSERT INTO `{table_name}` ({cols})
                SELECT {cols} FROM `{temp_table_name}`
                ON DUPLICATE KEY UPDATE 
                {update_cols}
            """)
            
            conn.execute(insert_query)
            conn.commit()
            
            conn.execute(text(f"DROP TABLE `{temp_table_name}`"))
            conn.commit()
            
        print(f"ZENTRA data for {device_sn} inserted successfully.")
    except Exception as e:
        print(f"Error inserting ZENTRA data for {device_sn}: {e}")

def thingspeak_find_nearest_hour_readings(df):
    """
    Finds the nearest reading to the top of each hour for ThingSpeak data.
    """
    min_time = df['timestamp'].min().floor('h')
    max_time = df['timestamp'].max().floor('h')
    timezone = df['timestamp'].dt.tz
    
    perfect_hours = pd.date_range(
        start=min_time,
        end=max_time,
        freq='H',
        tz=timezone
    )
    
    nearest_readings = []
    
    for perfect_hour in perfect_hours:
        time_diff = abs(df['timestamp'] - perfect_hour)
        closest_idx = time_diff.idxmin()
        closest_reading = df.loc[closest_idx].copy()
        closest_reading['timestamp'] = perfect_hour
        nearest_readings.append(closest_reading)
    
    result_df = pd.DataFrame(nearest_readings)
    return result_df

def thingspeak_retrieve_data_for_period(start_date, end_date):
    """Retrieves ThingSpeak data for a given channel and time period."""
    print(f"\nRequesting ThingSpeak URL: {THINGSPEAK_API_URL_FIELD}")
    params = {
        'api_key': THINGSPEAK_API_KEY,
        'start': start_date,
        'end': end_date,
        'results': 8000
    }
    
    try:
        response = requests.get(THINGSPEAK_API_URL_FIELD, params=params)
        if response.status_code != 200:
            print(f"Error retrieving ThingSpeak data: {response.status_code}")
            return pd.DataFrame()
        
        content = response.json()
        if 'feeds' in content and content['feeds']:
            df = pd.DataFrame(content['feeds'])
            df['timestamp'] = pd.to_datetime(df['created_at']).dt.tz_convert('America/Chicago')
            df = thingspeak_find_nearest_hour_readings(df)
            df['Pitch'] = pd.to_numeric(df['field1'], errors='coerce')
            df['Roll'] = pd.to_numeric(df['field2'], errors='coerce')

            columns_to_drop = ['created_at', 'entry_id', 'field1', 'field2']
            if 'field3' in df.columns:
                columns_to_drop.append('field3')
            df = df.drop(columns_to_drop, axis=1)

            df = df.round(2)
            print("\n--- Raw ThingSpeak Data Fetched ---")
            print(f"Columns: {df.columns.tolist()}")
            return df
        else:
            print("No ThingSpeak data found.")
            return pd.DataFrame()
    except Exception as e:
        print(f"Error processing ThingSpeak data: {e}")
        return pd.DataFrame()

def thingspeak_insert_readings(df, db_engine):
    """Inserts ThingSpeak data into the NewThingSpeak table."""
    if df.empty:
        print("No ThingSpeak data to insert.")
        return
        
    try:
        df['timestamp'] = df['timestamp'].dt.tz_localize(None)
        with db_engine.connect() as conn:
            temp_table_name = "temp_newthingspeak"
            df.to_sql(temp_table_name, con=conn, if_exists='replace', index=False)
            
            insert_query = text(f"""
                INSERT INTO newthingspeak (timestamp, Pitch, Roll)
                SELECT timestamp, Pitch, Roll FROM {temp_table_name}
                ON DUPLICATE KEY UPDATE 
                Pitch = VALUES(Pitch),
                Roll = VALUES(Roll)
            """)
            
            conn.execute(insert_query)
            conn.commit()
            
            conn.execute(text(f"DROP TABLE {temp_table_name}"))
            conn.commit()
            
        print(f"Successfully processed {len(df)} ThingSpeak readings.")
    except Exception as e:
        print(f"Error inserting ThingSpeak data: {e}")

def zentra_retrieve_data_in_weekly_segments(device_sn, start_date, end_date):
    date_ranges = pd.date_range(start=start_date, end=end_date, freq='7D').tolist()
    if pd.to_datetime(end_date) not in date_ranges:
        date_ranges.append(pd.to_datetime(end_date))
    
    for i in range(len(date_ranges) - 1):
        if i > 0:
            period_start = (date_ranges[i] + timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M:%S')
        else:
            period_start = date_ranges[i].strftime('%Y-%m-%d %H:%M:%S')
        period_end = date_ranges[i + 1].strftime('%Y-%m-%d %H:%M:%S')
        
        print(f"\nRetrieving ZENTRA data for period: {period_start} to {period_end}...")
        readings_df = zentra_retrieve_data_for_period(device_sn, period_start, period_end)
        
        if not readings_df.empty:
            zentra_pivot_and_insert_readings(readings_df, device_sn, engine)
        else:
            print(f"No ZENTRA data retrieved for period: {period_start} to {period_end}.")
        
        time.sleep(1)

def thingspeak_retrieve_data_in_weekly_segments(start_date, end_date):
    date_ranges = pd.date_range(start=start_date, end=end_date, freq='7D').tolist()
    if pd.to_datetime(end_date) not in date_ranges:
        date_ranges.append(pd.to_datetime(end_date))
    
    for i in range(len(date_ranges) - 1):
        if i > 0:
            period_start = (date_ranges[i] + timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M:%S')
        else:
            period_start = date_ranges[i].strftime('%Y-%m-%d %H:%M:%S')
        period_end = date_ranges[i + 1].strftime('%Y-%m-%d %H:%M:%S')
        
        print(f"\nRetrieving ThingSpeak data for period: {period_start} to {period_end}...")
        readings_df = thingspeak_retrieve_data_for_period(period_start, period_end)
        
        if not readings_df.empty:
            thingspeak_insert_readings(readings_df, engine)
        else:
            print(f"No ThingSpeak data retrieved for period: {period_start} to {period_end}.")
        
        time.sleep(1)

# This block is what is executed when you run the script directly.
if __name__ == "__main__":
    zentra_retrieve_data_in_weekly_segments(ZENTRA_DEVICE_SN_1, START_DATE, END_DATE)
    zentra_retrieve_data_in_weekly_segments(ZENTRA_DEVICE_SN_2, START_DATE, END_DATE)
    thingspeak_retrieve_data_in_weekly_segments(START_DATE, END_DATE)

# These functions are for the web API endpoints in app.py.
def get_zentracloud_data_from_db_field(start_date, end_date, db_engine, table_name):
    """
    Retrieves ZentraCloud field sensor data from the database.
    """
    try:
        with db_engine.connect() as conn:
            query = text(f"""
                SELECT *
                FROM `{table_name}`
                WHERE timestamp BETWEEN :start_date AND :end_date
                ORDER BY timestamp ASC
            """)
            df = pd.read_sql(query, conn, params={"start_date": start_date, "end_date": end_date})
            
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df.dropna(subset=['timestamp'], inplace=True)
        df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
        
        return df
    except Exception as e:
        logging.error(f"Error in get_zentracloud_data_from_db_field for table {table_name}: {str(e)}")
        return pd.DataFrame()

def get_thingspeak_data_from_db_field(start_date, end_date, db_engine):
    """
    Retrieves ThingSpeak field data from the database.
    """
    try:
        with db_engine.connect() as conn:
            query = text("""
                SELECT *
                FROM `newthingspeak`
                WHERE timestamp BETWEEN :start_date AND :end_date
                ORDER BY timestamp ASC
            """)
            df = pd.read_sql(query, conn, params={"start_date": start_date, "end_date": end_date})
        
        if 'id' in df.columns:
            df = df.drop(['id'], axis=1)
        
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df.dropna(subset=['timestamp'], inplace=True)
        df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
        
        return df
    except Exception as e:
        logging.error(f"Error in get_thingspeak_data_from_db_field: {str(e)}")
        return pd.DataFrame()