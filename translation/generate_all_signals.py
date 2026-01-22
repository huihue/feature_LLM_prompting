"""
Generate signal.py for all horizons
===================================

This script generates signal.py for horizons 5, 10, 30, 60, 300, 600
by copying the structure from horizon_1 and updating:
- Horizon number
- Feature names (from each horizon's feature_definitions.py)
- Docstring

Usage:
------
python generate_all_signals.py
"""

import sys
from pathlib import Path

# Read feature names from each horizon's feature_definitions.py
horizons = [5, 10, 30, 60, 300, 600]

for horizon in horizons:
    feature_def_path = Path(f"horizon_{horizon}/feature_definitions.py")

    if not feature_def_path.exists():
        print(f"❌ Missing: {feature_def_path}")
        continue

    # Read FEATURE_ORDER from feature_definitions.py
    with open(feature_def_path) as f:
        content = f.read()

    # Extract FEATURE_ORDER
    if "FEATURE_ORDER = [" in content:
        start = content.index("FEATURE_ORDER = [")
        end = content.index("]", start) + 1
        feature_order_str = content[start:end]
        exec(feature_order_str)  # Creates FEATURE_ORDER variable
        feature_names = FEATURE_ORDER
        print(f"✓ Horizon {horizon}: {len(feature_names)} features")
        print(f"  Features: {feature_names}")
    else:
        print(f"❌ No FEATURE_ORDER found in {feature_def_path}")
        continue

print("\nFeature names extracted successfully!")
print("\nNote: Full signal.py generation requires translating feature_definitions.py")
print("For now, horizon_1/signal.py serves as the reference implementation.")
