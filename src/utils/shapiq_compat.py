"""ShapIQ compatibility patches for XGBoost + pandas"""
import re
import inspect

from src.utils.path_display import sanitize_text


def apply_shapiq_patches():
    """Apply runtime patches for ShapIQ compatibility."""
    try:
        from shapiq.explainer.tree.conversion import xgboost as shapiq_xgb_conv
        import shapiq.explainer.tree.validation as shapiq_validation

        # Check if already patched
        if getattr(shapiq_xgb_conv, "_INTERCEPT_PATCHED", False):
            return True

        src = inspect.getsource(shapiq_xgb_conv.convert_xgboost_booster)

        # Check if already has float conversion
        if "float(intercept)" in src:
            shapiq_xgb_conv._INTERCEPT_PATCHED = True
            return True

        # Find and patch the intercept /= n_trees line
        pattern = r"(^\s*)intercept\s*/=\s*n_trees\s*$"
        m = re.search(pattern, src, flags=re.MULTILINE)
        if not m:
            return False

        indent = m.group(1)
        patched = re.sub(
            pattern,
            indent + "intercept = float(intercept)\n" + indent + "intercept /= n_trees",
            src,
            flags=re.MULTILINE
        )

        # Add future annotations if needed
        if "from __future__ import annotations" not in patched:
            patched = "from __future__ import annotations\n" + patched

        # Execute patched code
        exec(patched, shapiq_xgb_conv.__dict__)

        # Update validation module
        shapiq_validation.convert_xgboost_booster = shapiq_xgb_conv.convert_xgboost_booster

        shapiq_xgb_conv._INTERCEPT_PATCHED = True

        print("ShapIQ XGBoost patches applied successfully")
        return True

    except Exception as e:
        print(f"ShapIQ patch failed: {sanitize_text(e)}")
        import traceback
        print(sanitize_text(traceback.format_exc()))
        return False
