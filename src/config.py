"""Central place for file paths and constants shared across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = ROOT / "data" / "raw" / "properties.csv"
PROCESSED_DATA_PATH = ROOT / "data" / "processed" / "properties_clean.csv"
DATA_REPORT_PATH = ROOT / "data" / "processed" / "data_report.json"

MODEL_PATH = ROOT / "models" / "rental_match_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
FIGURES_DIR = ROOT / "outputs" / "visualisations"

RANDOM_STATE = 42
TEST_SIZE = 0.25      # share of *properties* held out for the final test
CV_FOLDS = 5          # cross-validation folds
CV_REPEATS = 3        # repeated with different shuffles: 15 train/test runs per model

# Approximate centre point (latitude, longitude) of each area. Used only to compute
# straight-line distances between areas; they are rough reference points, not
# addresses. "Thika Road" is a corridor, represented by a point near Kahawa/Githurai.
AREA_COORDINATES = {
    "Kilimani": (-1.2896, 36.7843),
    "Kileleshwa": (-1.2797, 36.7793),
    "Westlands": (-1.2659, 36.8045),
    "Karen": (-1.3192, 36.7076),
    "Ruiru": (-1.1460, 36.9609),
    "Ruaka": (-1.2055, 36.7795),
    "Kasarani": (-1.2216, 36.8975),
    "Roysambu": (-1.2187, 36.8862),
    "Embakasi": (-1.3170, 36.9100),
    "South B": (-1.3100, 36.8370),
    "South C": (-1.3190, 36.8250),
    "Lavington": (-1.2800, 36.7690),
    "Parklands": (-1.2610, 36.8180),
    "Ngong Road": (-1.3000, 36.7630),
    "Lang'ata": (-1.3360, 36.7620),
    "Donholm": (-1.2960, 36.8890),
    "Thika Road": (-1.1950, 36.9230),
    "Rongai": (-1.3960, 36.7450),
    "Syokimau": (-1.3620, 36.9380),
    "Kitengela": (-1.4760, 36.9600),
}
