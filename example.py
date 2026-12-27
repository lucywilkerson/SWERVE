# Example script to download processed SWERVE data locally
# Downloads all available data for a given source, event, class, or type
# Example usage from the command line:
# python example.py --source NERC
# python example.py --event 2015-03-17
# python example.py --class measured
# python example.py --type GIC
# For list of available sources, events, classes, or types, use:
# python list.py source
# python list.py event
# python list.py class
# python list.py type

local_dir = "example_data" # Replace with name of local directory to save downloaded SWERVE files

import csv
import io
from urllib.request import Request, urlopen

def _cli():
    import argparse
    # Parse command line arguments for source, event, class, and type
    parser = argparse.ArgumentParser(description="Download processed SWERVE data.")
    parser.add_argument("--source", help="Data source, e.g. NERC. For list of data sources, use 'python list.py source'")
    parser.add_argument("--event", help="Event date, e.g. 2015-03-17. For list of events, use 'python list.py event'")
    parser.add_argument("--class", dest="data_class", help="Data class, e.g. measured. For list of data classes, use 'python list.py class'")
    parser.add_argument("--type", dest="data_type", help="Data type, e.g. GIC. For list of data types, use 'python list.py type'")
    args = parser.parse_args() 
    return args

def get_data(source=None, event=None, data_class=None, data_type=None, update=False):
    # Download data for the specified source, event, class, and type
    # If data has already been downloaded locally, skip downloading unless update is True
    
    return

# Read GitHub listing, look for processed data with specified source, event, class, or type
args = _cli()
# Open info.csv from the GitHub repository and read its contents
info_url = (
        "https://api.github.com/repos/lucywilkerson/SWERVE/"
        "contents/info/all/info.csv"
    )
request = Request(
        info_url, headers={"Accept": "application/vnd.github.raw+json"}
    )
with urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8-sig")
rows = csv.DictReader(io.StringIO(text))
# Define url for data repo
data_url = (
        "https://api.github.com/repos/lucywilkerson/SWERVE-data/"
)
# Import quote function for URL encoding
from urllib.parse import quote
filters = {
    "data_source": args.source,
    "event": args.event,
    "data_class": args.data_class,
    "data_type": args.data_type,
}
# Filter rows from info file based on command line arguments and find matching site IDs/paths
paths = {}
for row in rows:
    if not all(
        value is None or row[column] == value
        for column, value in filters.items()
    ):
        continue
    site = row["site_id"].lower().replace(" ", "")
    filename = (
        f"{row['data_type']}_{row['data_class']}_{row['data_source']}.pkl"
    )
    path = f"data_processed/{row['event']}/sites/{site}/data/{filename}"
    paths[path] = row
if not paths:
    print("No matching data found in info.csv.\n")
    exit(1)


# Download and read processed files into pandas DataFrames
import os
import pandas as pd
import pickle
# Check if local directory exists, create if not
if not os.path.exists(local_dir):
    os.makedirs(local_dir, exist_ok=True)
# Loop over each path and download the corresponding .pkl file
for path in sorted(paths):
    # Build URL for the current path
    url = data_url + "contents/" + quote(path, safe="/")
    destination = os.path.join(local_dir, *path.split("/")[1:])
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    # Download .pkl file
    print(f"Downloading {url}")
    request = Request(
        url, headers={"Accept": "application/vnd.github.raw+json"}
    )
    with urlopen(request, timeout=30) as response:
        content = response.read()
    with open(destination, "wb") as f:
        f.write(content)
    # Read the downloaded file into a pandas DataFrame
    with open(destination, "rb") as f:
        data = pickle.load(f)
    source_data = data[paths[path]["data_source"]]
    original = source_data["original"]
    modified = source_data["modified"]
    df_original = pd.DataFrame(
        original["data"],
        index=pd.to_datetime(original["time"]),
        columns=original["labels"],
    )
    df_modified = pd.DataFrame(
        modified["data"],
        index=pd.to_datetime(modified["time"]),
        columns=modified["labels"],
    )
    df = pd.concat(
        {"original": df_original, "modified": df_modified},
        axis=1,
    )
    df.index.name = "time"
    df.attrs.update(paths[path])
    # Print DataFrame
    metadata = df.attrs
    print(
        f"Dataframe for site: {metadata['site_id']}/"
        f"{metadata['data_source']}/{metadata['data_type']}/"
        f"{metadata['data_class']}"
    )
    print(df)