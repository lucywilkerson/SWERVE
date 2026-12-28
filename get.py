# Downloads all available data for a given source, event, class, or type
# Example usage from the command line:
# python get.py --source <source_name>
# python get.py --event <event_name>
# python get.py --class <class_name>
# python get.py --type <type_name>

import os
import pickle
import csv
import io
from urllib.request import Request, urlopen

local_dir = "example_data" # Replace with name of local directory to save downloaded SWERVE files

def _print_data_df(data_df):
    if len(data_df) <= 15:
        print(data_df.to_string())
    else:
        valid_positions = range(len(data_df))
        if "modified" in data_df.columns:
            valid_positions = (
                data_df["modified"].notna().any(axis=1).to_numpy().nonzero()[0].tolist()
            )
            if not valid_positions:
                valid_positions = range(len(data_df))
        middle_start = max(0, len(valid_positions) // 2 - 2)
        middle = set(valid_positions[middle_start:middle_start + 5])
        positions = sorted(set(range(5)) | middle | set(range(len(data_df) - 5, len(data_df))))
        preview = data_df.iloc[positions]
        lines = preview.to_string().splitlines()
        header_count = len(lines) - len(preview)
        output = lines[:header_count]
        previous = -1
        for position, line in zip(positions, lines[header_count:]):
            if position > previous + 1 and not (position in middle and previous in middle):
                output.append("...")
            output.append(line)
            previous = position
        print("\n".join(output))
    print(f"\n[{len(data_df)} rows x {len(data_df.columns)} columns]")


def get_data(source=None, event=None, data_class=None, data_type=None, df=False, update=False):
    # Download data for the specified source, event, class, and type
    # If data has already been downloaded locally, skip downloading unless update is True

    def _read(fpath, furl, update):
        if os.path.exists(fpath) and update == False:
            pass
        else:
            # Download .pkl file
            os.makedirs(os.path.dirname(fpath), exist_ok=True)
            print(f"Downloading {furl}")
            request = Request(
                furl, headers={"Accept": "application/vnd.github.raw+json"}
            )
            with urlopen(request, timeout=30) as response:
                content = response.read()
            with open(fpath, "wb") as f:
                f.write(content)
        # Load the downloaded or existing .pkl file
        with open(fpath, "rb") as f:
            data = pickle.load(f)
        return data

    def _write_data_df(data):
        import pandas as pd
        source_data = data[paths[path]["data_source"]]
        original = source_data["original"]
        modified = source_data["modified"]
        original_labels = list(original["labels"])
        if (
            paths[path]["data_type"] == "B"
            and original["data"].shape[1] == 3
            and len(original_labels) == 4
            and original_labels[-1] == "B_H"
        ):
            print(
                f"{path}: ignoring the extra B_H label in original "
                "three-column data from a legacy cache."
            )
            original_labels = original_labels[:3]
        df_original = pd.DataFrame(
            original["data"],
            index=pd.to_datetime(original["time"]),
            columns=original_labels,
        )
        df_modified = pd.DataFrame(
            modified["data"],
            index=pd.to_datetime(modified["time"]),
            columns=modified["labels"],
        )
        data_df = pd.concat(
            {"original": df_original, "modified": df_modified},
            axis=1,
        )
        data_df.index.name = "time"
        data_df.attrs.update(paths[path])
        return data_df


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
        "data_source": source,
        "event": event,
        "data_class": data_class,
        "data_type": data_type,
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
        
    # Define local file path for the downloaded data
    if not os.path.exists(local_dir):
        os.makedirs(local_dir, exist_ok=True)

    # Loop over paths and download each file if necessary
    for path in sorted(paths):
        # Build URL and file path for the current data file
        furl = data_url + "contents/" + quote(path, safe="/")
        fpath = os.path.join(local_dir, *path.split("/")[1:])
        data = _read(fpath, furl, update)

        if df == True:
            data_df = _write_data_df(data)
            # Print DataFrame
            metadata = data_df.attrs
            print(
                f"Dataframe for site: {metadata['site_id']}/"
                f"{metadata['data_source']}/{metadata['data_type']}/"
                f"{metadata['data_class']}"
            )
            _print_data_df(data_df)
            
    return data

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

if __name__ == "__main__":
    args = _cli()
    get_data(
        source=args.source,
        event=args.event,
        data_class=args.data_class,
        data_type=args.data_type,
        df=True, update=False
    )