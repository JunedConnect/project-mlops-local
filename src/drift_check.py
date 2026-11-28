import pandas as pd

import pandas.core.dtypes.common as pandas_common
from pandas.api.types import pandas_dtype

pandas_common.infer_dtype_from_object = lambda obj: pandas_dtype(obj).type

from evidently import Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402


def main():
    # 1. Read the two files that already exist. Nothing is created or changed here.
    # reference.csv = the normal sklearn data, drifted.csv = the same data with
    # MedInc doubled and HouseAge plus 20.
    reference = pd.read_csv("data/reference.csv")
    drifted = pd.read_csv("data/drifted.csv")

    # 2. Evidently compares the two tables, column by column, and saves a report.
    # drift_share=0.2: if 20% or more of the columns drifted, the dataset has drifted.
    report = Report([DataDriftPreset(drift_share=0.2)])
    result = report.run(current_data=drifted, reference_data=reference)
    result.save_html("drift_report.html")

    # 3. Print the overall result. The first metric is the count of drifted columns.
    overall = result.dict()["metrics"][0]["value"]
    print(f"{int(overall['count'])} of {len(reference.columns)} features drifted")
    print("DATASET DRIFT DETECTED" if overall["share"] >= 0.2 else "No dataset drift")
    print("Open drift_report.html in your browser")


if __name__ == "__main__":
    main()
