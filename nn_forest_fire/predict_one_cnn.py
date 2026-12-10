"""
Ca predict_one.py, dar rulează doar rețeaua CNN.

    python nn_forest_fire/predict_one_cnn.py my_grid.txt --steps 3
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict_one import main  # noqa: E402

if __name__ == "__main__":
    main(default_model="cnn")
