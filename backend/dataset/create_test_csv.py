from __future__ import annotations

import os
import pandas as pd


def collect_case_days(split_root: str) -> set[str]:
    case_days: set[str] = set()
    if not os.path.isdir(split_root):
        return case_days
    
    #Goes throught the test directory to find all case_day folders

    for case_name in os.listdir(split_root):
        # Look at each case folder
        case_path = os.path.join(split_root, case_name)
        # Joins their pathes ex: dataset/test/case123
        if not os.path.isdir(case_path):
            # Skip non-directory files (not existing)
            continue
        for day_name in os.listdir(case_path):
            # Look at each day folder within the case folder ex: case123/day0
            day_path = os.path.join(case_path, day_name)
            if os.path.isdir(day_path):
                case_days.add(day_name)
    return case_days


def main() -> None:
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_path = os.path.join(base_dir, "dataset", "train.csv")
    test_root = os.path.join(base_dir, "dataset", "test")
    output_path = os.path.join(base_dir, "dataset", "test.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"train.csv not found at {csv_path}")
    if not os.path.isdir(test_root):
        raise FileNotFoundError(f"Test directory not found at {test_root}")

    print("Loading train.csv ...")
    df = pd.read_csv(csv_path)
    print(f"Total rows: {len(df)}")

    print("Collecting case/day identifiers from dataset/test ...")
    test_case_days = collect_case_days(test_root)
    # Look like {'case123_day0', 'case456_day1', ...}
    # the df looks like id,mask
    if not test_case_days:
        raise RuntimeError("No case_day folders found under dataset/test")
    print(f"Found {len(test_case_days)} unique case_day folders in test split")

    # Each id looks like case123_day0_slice_0001 → split at _slice_
    df["case_day"] = df["id"].str.split("_slice_").str[0]
    # Now both have a case_day column to match on
    mask = df["case_day"].isin(test_case_days)
    # match and drop the case_day column
    test_df = df[mask].drop(columns=["case_day"])

    if test_df.empty:
        raise RuntimeError("No rows matched the discovered test case/day folders.")

    print(f"Writing {len(test_df)} rows to {output_path}")
    test_df.to_csv(output_path, index=False)
    print("Done. You can now point evaluation to dataset/test.csv")


if __name__ == "__main__":
    main()
