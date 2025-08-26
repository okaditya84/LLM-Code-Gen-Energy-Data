#!/usr/bin/env python3
"""
Download UCI Household Power Consumption Dataset with alternative sources
"""
import requests
import zipfile
import os
import urllib3
from pathlib import Path

# Disable SSL warnings for this specific case
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def download_dataset():
    """Download and extract the UCI Household Power Consumption dataset"""
    
    # Alternative URLs to try
    urls = [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip",
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/household_power_consumption.zip"
    ]
    
    # Create data directory if it doesn't exist
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    zip_path = data_dir / "household_power_consumption.zip"
    txt_path = data_dir / "household_power_consumption.txt"
    
    # Check if file already exists
    if txt_path.exists():
        print(f"Dataset already exists at {txt_path}")
        return str(txt_path)
    
    print("Downloading UCI Household Power Consumption dataset...")
    
    for i, url in enumerate(urls):
        try:
            print(f"Trying URL {i+1}: {url}")
            
            # Download the zip file with SSL verification disabled
            response = requests.get(url, stream=True, verify=False, timeout=30)
            response.raise_for_status()
            
            # Save the zip file
            with open(zip_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print(f"Downloaded {zip_path}")
            
            # Extract the zip file
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(data_dir)
            
            print(f"Extracted to {data_dir}")
            
            # Remove the zip file to save space
            zip_path.unlink()
            
            print(f"Dataset ready at {txt_path}")
            return str(txt_path)
            
        except Exception as e:
            print(f"Failed with URL {i+1}: {e}")
            if zip_path.exists():
                zip_path.unlink()
            continue
    
    # If all URLs fail, return None
    print("All download attempts failed. Please check your internet connection or try again later.")
    return None

if __name__ == "__main__":
    dataset_path = download_dataset()
    if dataset_path:
        print(f"✓ Dataset ready at: {dataset_path}")
    else:
        print("✗ Failed to prepare dataset")
