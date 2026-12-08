"""Load the MRL Eye dataset into 5-frame sequences and report the train/test split.

Usage: python main.py /path/to/mrlEyes_2018_01
"""

import os
import sys

from data_loader import EyeStateDataLoader

SUBJECT_COUNT = 37  # The dataset has one folder per subject: s0001 to s0037.
SEQUENCE_LENGTH = 5


def main(dataset_dir):
    folder_paths = [os.path.join(dataset_dir, f"s{i:04d}") for i in range(1, SUBJECT_COUNT + 1)]
    data_loader = EyeStateDataLoader(folder_paths, SEQUENCE_LENGTH)
    X_train, X_test, y_train, y_test = data_loader.load_data()

    print("Number of Training Sequences:", len(X_train))
    print("Number of Testing Sequences:", len(X_test))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.strip().splitlines()[-1])
    main(sys.argv[1])
