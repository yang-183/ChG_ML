"""Fixed settings for strict-ternary n/Tg candidate screening."""

FAMILIES = {
    "As-Se-Tl": ("As", "Se", "Tl"),
    "As-Ge-Se": ("As", "Ge", "Se"),
    "Ge-S-Se": ("Ge", "S", "Se"),
    "As-Ge-S": ("As", "Ge", "S"),
}

PROPERTIES = ("RefractiveIndex", "Tg")
GRID_STEP = 0.02
COMPOSITION_DECIMALS = 3
K_NEIGHBORS = 5
KNN_PERCENTILE = 0.95
KNN_QUANTILE_METHOD = "linear"
ZERO_TOLERANCE = 1e-12
HULL_RANK_TOLERANCE = 1e-12
HULL_MEMBERSHIP_TOLERANCE = 1e-10

