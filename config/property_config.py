"""
Property configuration for 7 glass properties.
Each property has specific IQR k-value and training space settings.
"""

PROPERTY_CONFIGS = {
    "Tg": {
        "target_col": "Tg",
        "data_filename": "Tg.csv",
        "iqr_k": 1.5,
        "iqr_space": "original",
        "training_space": "original",
        "display_name": "Tg",
        "unit": "K",
    },
    "CTE": {
        "target_col": "CTE",
        "data_filename": "CTE.csv",
        "iqr_k": 3.0,
        "iqr_space": "log10",
        "training_space": "log10",
        "display_name": "CTE",
        "unit": "K\u207b\u00b9",
    },
    "YM": {
        "target_col": "YoungModulus",
        "data_filename": "YoungModulus.csv",
        "iqr_k": 3.0,
        "iqr_space": "log10",
        "training_space": "log10",
        "display_name": "Young's Modulus",
        "unit": "GPa",
    },
    "Density293K": {
        "target_col": "Density293K",
        "data_filename": "Density293K.csv",
        "iqr_k": 1.5,
        "iqr_space": "original",
        "training_space": "original",
        "display_name": "Density",
        "unit": "g/cm\u00b3",
    },
    "Microhardness": {
        "target_col": "Microhardness",
        "data_filename": "Microhardness.csv",
        "iqr_k": 1.5,
        "iqr_space": "original",
        "training_space": "original",
        "display_name": "Microhardness",
        "unit": "GPa",
    },
    "RefractiveIndex": {
        "target_col": "RefractiveIndex",
        "data_filename": "RefractiveIndex.csv",
        "iqr_k": 1.5,
        "iqr_space": "original",
        "training_space": "original",
        "display_name": "Refractive Index",
        "unit": "",
    },
    "ShearModulus": {
        "target_col": "ShearModulus",
        "data_filename": "ShearModulus.csv",
        "iqr_k": 1.5,
        "iqr_space": "original",
        "training_space": "original",
        "display_name": "Shear Modulus",
        "unit": "GPa",
    },
}

ALL_PROPERTIES = list(PROPERTY_CONFIGS.keys())
