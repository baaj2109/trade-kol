import json
import os
import pandas as pd
import logging

def load_profiles(prof_dir="crypto-kol-quant/profiles_v2/"):
    """
    Load all trader profiles from the specified directory.
    """
    profiles = {}
    if not os.path.exists(prof_dir):
        return profiles
        
    for f in sorted(os.listdir(prof_dir)):
        if not f.endswith('.json'):
            continue
        try:
            with open(os.path.join(prof_dir, f), 'r') as file:
                profiles[f.replace('.json', '')] = json.load(file)
        except json.JSONDecodeError as e:
            logging.warning(f"Failed to decode JSON for file {f}: {e}")
            continue
    return profiles

def load_ic_weights(ic_path="crypto-kol-quant/quant_factors/trader_composite_ic.csv"):
    """
    Load IC weights from the specified CSV file and set 'handle' as the index.
    """
    if not os.path.exists(ic_path):
        return pd.DataFrame(columns=['handle', 'ic_30d']).set_index('handle')
    return pd.read_csv(ic_path).set_index('handle')
