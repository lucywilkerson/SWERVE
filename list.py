# Takes inputs of source, event, class, or type
# Queries the SWERVE GitHub API repository
# Outputs list of sources, events, data classes, and data sources available depending on input
# for example, list_element(source) outputs list of all sources
# Example usage from the command line:
# python list.py source
# python list.py event
# python list.py class
# python list.py type

import csv
import io
from urllib.request import Request, urlopen


def list_element(element):
    columns = {
        "source": "data_source",
        "event": "event",
        "class": "data_class",
        "type": "data_type",
    }
    if element not in columns:
        raise ValueError(
            "Invalid element type. Must be 'source', 'event', 'class', or 'type'."
        )

    url = (
        "https://api.github.com/repos/lucywilkerson/SWERVE/"
        "contents/info/all/info.csv"
    )
    request = Request(
        url, headers={"Accept": "application/vnd.github.raw+json"}
    )
    with urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8-sig")

    rows = csv.DictReader(io.StringIO(text))
    column = columns[element]
    return sorted({row[column] for row in rows if row[column]})

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python list.py <element>")
        print("Where <element> is one of 'source', 'event', 'class', or 'type'")
        sys.exit(1)
    element = sys.argv[1]
    try:
        results = list_element(element)
        for item in results:
            print(item)
    except ValueError as e:
        print(e)
        sys.exit(1)