import pandas as pd
import numpy as np
import os
import vitaldb
import datetime
from tqdm import tqdm
from pathlib import Path
from scipy.signal import resample
import neurokit2 as nk
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.signal import butter, filtfilt
import traceback




def detect_peaks(ppg_signal, height_thresh=20, distance_thresh=int(0.8 * 100)):
    peaks = []
    for i in range(1, len(ppg_signal) - 1):
        # 1. Local maximum check
        if ppg_signal[i - 1] < ppg_signal[i] and ppg_signal[i] > ppg_signal[i + 1]:
            # 2. Height and Distance threshold check
            if ppg_signal[i] > height_thresh:
                if len(peaks) == 0 or (i - peaks[-1]) > distance_thresh:
                    peaks.append(i)
    return peaks
    


def detect_peaks_nk(ppg_signal, sampling_rate=100):
    # Clean the signal (recommended step)
    ppg_cleaned = nk.ppg_clean(ppg_signal, sampling_rate=sampling_rate)

    # Detect peaks
    signals, info = nk.ppg_peaks(ppg_cleaned, sampling_rate=sampling_rate)

    # Extract peak indices
    peaks = info["PPG_Peaks"]

    return peaks

def butter_bandpass_filter(data, lowcut=0.5, highcut=8.0, fs=100.0, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y



def get_ppg(subject_id, dir_path):
    file_path = Path(dir_path) / f"{int(subject_id):04d}.vital"

    if not file_path.exists():
        return None
        
    vitaldb_vital_df = vitaldb.VitalFile(str(file_path))


    sensors = vitaldb_vital_df.get_track_names()
    ppg_sensor = "SNUADC/PLETH"
    filtered_sensors = [sensor for sensor in sensors if ppg_sensor in sensor.upper()]

    if len(filtered_sensors) == 0:
        return None

    df = vitaldb_vital_df.to_pandas(
        track_names=[ppg_sensor,],
        interval=1/100,
        return_timestamp=False
    )


    try:
        return df.get("SNUADC/PLETH")
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None




def get_gluc(subject_id):
    """
    Example return for subject_id 1
    dt is seconds since start
    caseid	dt	    name	result
    1   	3060	gluc	154.0
    1   	4628	gluc	182.0
    1   	12614	gluc	198.0
    1   	8921	gluc	210.0
    """
    df = gluc_all[gluc_all["caseid"] == subject_id]
    return df.reset_index(drop=True)



def segmentation(subject_id, dir_path):
    fs = 100
    ppg = get_ppg(subject_id, dir_path)
    
    if ppg is None or ppg.empty:
        return []
    
    ppg = ppg.ffill().bfill() 
    ppg = ppg.values
    

    ppg = butter_bandpass_filter(ppg, lowcut=0.5, highcut=8.0, fs=fs, order=3)
    
    
    signals, info = nk.ppg_process(ppg, sampling_rate=fs)
    cleaned = signals["PPG_Clean"].values
    # peaks = info["PPG_Peaks"]
    
    
    gluc_df = get_gluc(subject_id)
    if gluc_df.empty:
        return []

    segments = []
    segment_duration = 8*60 # one side seconds
    segment_len = segment_duration * fs

    for index, row in gluc_df.iterrows():
        dt_index = int(row["dt"]*fs)

        if dt_index<0 or dt_index>=len(cleaned): 
            continue # skip

        min_index = dt_index - segment_len
        max_index = dt_index + segment_len

        if min_index < 0 or max_index >= len(cleaned):
            continue

        segment = cleaned[min_index:max_index]

        if len(segment) != 2 * segment_len:
            continue

        segments.append((row["dt"], segment, row["result"]))
    
    return segments




def extract_clean_cycles(segment, sampling_rate=100, window_sec=1.0, similarity_thresh=0.85):
    """
    Extract physiological cycles from a PPG segment.

    Parameters:
    - segment: 1D array (PPG signal)
    - sampling_rate: Hz
    - window_sec: length of each cycle window (seconds)
    - similarity_thresh: cosine similarity threshold

    Returns:
    - clean_cycles: list of high-quality cycles (numpy arrays)
    """

    # --- Step 1: Preprocess signal ---
    if detect_peaks_method == "th":
        peaks = detect_peaks(segment)
        
    elif detect_peaks_method == "nk":
        peaks = detect_peaks_nk(segment, sampling_rate=sampling_rate)
    
    else:
        raise Exception("Invalid peak detection method")

    # --- Step 2: Extract 1-second windows around peaks ---
    half_window = int((window_sec * sampling_rate) / 2)
    cycles = []

    for p in peaks:
        start = p - half_window
        end = p + half_window

        # Skip if window goes out of bounds
        if start < 0 or end >= len(segment):
            continue

        window = segment[start:end]
       
        if detect_peaks_method == "th":
            window_peaks = detect_peaks(window)
        elif detect_peaks_method == "nk":
            window_peaks = detect_peaks_nk(window, sampling_rate=sampling_rate)

        # window_peaks = detect_peaks(window)

        # Should only be 1 peak in the window
        if len(window_peaks) == 1:
            cycles.append(window)
        else:
            print("window_peaks!=1")
    
        

    if len(cycles) == 0:
        return []

    # --- Step 3: Create template (average waveform) ---
    cycles_array = np.array(cycles)
    template = np.mean(cycles_array, axis=0)

    # Normalize template
    template = template / np.linalg.norm(template)

    # --- Step 4: Cosine similarity filtering ---
    clean_cycles = []

    for cycle in cycles_array:
        norm_cycle = cycle / np.linalg.norm(cycle)

        sim = cosine_similarity(
            norm_cycle.reshape(1, -1),
            template.reshape(1, -1)
        )[0][0]

        if sim >= similarity_thresh:
            clean_cycles.append(cycle)

    return clean_cycles



def get_subject_dataset(subject_id, dir_path):
    segments = segmentation(subject_id, dir_path)
    
    if len(segments) == 0:
        print(f"No valid segments for subject_id: {int(subject_id):04d}")
        return None
    else:
        print(f"{len(segments)} valid segments for subject_id: {int(subject_id):04d}")


    data = []
    for i in range(len(segments)):
        dt = segments[i][0]
        segment = segments[i][1]
        glucose_value = segments[i][2]

        cycles = extract_clean_cycles(segment, sampling_rate=100)
        print(f"Total clean cycles: {len(cycles)} Subject: {subject_id} Segment: {i}")

        for cycle in cycles:
            data.append({
                "dt": dt,
                "cycle": cycle,
                "glucose_value": glucose_value,
            })

    df_subject = pd.DataFrame(data)

    return df_subject




def process_subject(subject_id, dir_path):
    try:
        df_subject = get_subject_dataset(subject_id, dir_path)

        if df_subject is None or len(df_subject) == 0:
            return None

        df_subject["subject_id"] = subject_id
        return df_subject

    except Exception as e:
        print(f"Skipping {subject_id}")
        traceback.print_exc()
        return None



## Multi-Thread Exceution
def get_dataset(dir_path, max_workers=None):
    if max_workers is None:
        max_workers = os.cpu_count() or 1
        max_workers = max(1, max_workers - 1)  # Leave one CPU free

    
    files = os.listdir(dir_path)
    ids = sorted(int(f.split('.')[0]) for f in files if f.endswith('.vital')) # [:10]

    all_dfs = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_subject, sid, dir_path): sid for sid in ids}

        for future in tqdm(as_completed(futures), total=len(futures)):
            result = future.result()
            if result is not None:
                all_dfs.append(result)

    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.sort_values(by=['subject_id', 'dt', 'glucose_value'], inplace=True)
    
    return final_df






### Paths setup
vitaldb_path = Path("/mnt/project2/DST-SERB/AIIMS-data/Dataset_open/vitaldb")
lab_data_path = vitaldb_path / "lab_data.csv"
dir_path = vitaldb_path / "vital_files/"

lab_data_df = pd.read_csv(lab_data_path)
gluc_all = lab_data_df[lab_data_df['name'] == 'gluc']
gluc_all = gluc_all.drop_duplicates(subset=["caseid", "dt", "result"])
gluc_all = gluc_all.sort_values(by=['caseid', 'dt'])



dataset_file = "dataset_full.parquet"

detect_peaks_method="th"     # "th" for threshold based peak detection, "nk" for neurokit based peak detection  

if __name__ == "__main__": 
    dataset_df = get_dataset(str(dir_path))
    
    if not dataset_df.empty:
        dataset_df.to_parquet(dataset_file, index=False)
        print(f"Dataset successfully generated and saved to {dataset_file}")
    else:
        print("No data extracted. Please check file paths and data integrity.")
