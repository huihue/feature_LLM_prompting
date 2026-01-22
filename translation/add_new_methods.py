"""
Add New Feature Methods to Horizon Signal Files
================================================

Adds missing feature computation methods to horizons 30, 60, 300, 600.
"""

import re
from pathlib import Path

# Load method definitions
from new_feature_methods import (
    SHARED_HELPER,
    IMBALANCE_ACCELERATION_5S,
    IMBALANCE_ACCELERATION_30S,
    IMBALANCE_ACCELERATION_60S,
    SELL_BUY_IMBALANCE_600S,
    INTRADAY_RETURN_MOMENTUM_1S,
)

# Define which methods each horizon needs
HORIZON_METHODS = {
    30: {
        'shared': ['_compute_orderbook_imbalance'],
        'features': ['compute_imbalance_acceleration_60s', 'compute_sell_buy_imbalance_600s']
    },
    60: {
        'shared': ['_compute_orderbook_imbalance'],
        'features': ['compute_imbalance_acceleration_30s', 'compute_sell_buy_imbalance_600s']
    },
    300: {
        'shared': ['_compute_orderbook_imbalance'],
        'features': ['compute_imbalance_acceleration_30s', 'compute_sell_buy_imbalance_600s']
    },
    600: {
        'shared': ['_compute_orderbook_imbalance'],
        'features': ['compute_imbalance_acceleration_5s', 'compute_sell_buy_imbalance_600s',
                     'compute_intraday_return_momentum_1s']
    },
}

# Map method names to their code
METHOD_CODE = {
    '_compute_orderbook_imbalance': SHARED_HELPER,
    'compute_imbalance_acceleration_5s': IMBALANCE_ACCELERATION_5S,
    'compute_imbalance_acceleration_30s': IMBALANCE_ACCELERATION_30S,
    'compute_imbalance_acceleration_60s': IMBALANCE_ACCELERATION_60S,
    'compute_sell_buy_imbalance_600s': SELL_BUY_IMBALANCE_600S,
    'compute_intraday_return_momentum_1s': INTRADAY_RETURN_MOMENTUM_1S,
}


def add_methods_to_horizon(horizon):
    """Add missing methods to a horizon's signal.py"""
    print(f"\n{'='*80}")
    print(f"Processing Horizon {horizon}")
    print(f"{'='*80}")

    signal_path = Path(f"horizon_{horizon}/signal.py")

    if not signal_path.exists():
        print(f"  ❌ Missing: {signal_path}")
        return False

    # Read the file
    with open(signal_path) as f:
        content = f.read()

    methods_to_add = HORIZON_METHODS[horizon]

    # Add shared helpers after _compute_deep_skew
    for shared_method in methods_to_add['shared']:
        if shared_method not in content:
            print(f"  Adding shared method: {shared_method}")

            # Find where to insert (after _compute_deep_skew)
            pattern = r'(def _compute_deep_skew\(self.*?\n        return .*?\n)'
            match = re.search(pattern, content, re.DOTALL)

            if match:
                insert_pos = match.end()
                method_code = METHOD_CODE[shared_method]
                content = content[:insert_pos] + "\n" + method_code + content[insert_pos:]
                print(f"    ✓ Added after _compute_deep_skew")
            else:
                print(f"    ⚠ Could not find insertion point for {shared_method}")
        else:
            print(f"  ✓ Already has: {shared_method}")

    # Add feature methods before TARGET COMPUTATION section
    for feature_method in methods_to_add['features']:
        if feature_method not in content:
            print(f"  Adding feature method: {feature_method}")

            # Find where to insert (before TARGET COMPUTATION)
            pattern = r'\n# =+\n# 5\. TARGET COMPUTATION\n# =+\n'
            match = re.search(pattern, content)

            if match:
                insert_pos = match.start()
                method_code = METHOD_CODE[feature_method]
                content = content[:insert_pos] + "\n" + method_code + "\n" + content[insert_pos:]
                print(f"    ✓ Added before TARGET COMPUTATION")
            else:
                print(f"    ⚠ Could not find TARGET COMPUTATION section")
        else:
            print(f"  ✓ Already has: {feature_method}")

    # Write back
    with open(signal_path, 'w') as f:
        f.write(content)

    print(f"  ✓ Updated: {signal_path}")
    return True


def main():
    print("="*80)
    print("ADDING NEW FEATURE METHODS TO HORIZONS 30, 60, 300, 600")
    print("="*80)

    success_count = 0
    for horizon in [30, 60, 300, 600]:
        if add_methods_to_horizon(horizon):
            success_count += 1

    print("\n" + "="*80)
    print(f"COMPLETE: {success_count}/4 horizons updated")
    print("="*80)
    print("\nNext: Test each horizon with:")
    print("  python test_training.py --horizon 30 --n-samples 3000")
    print("  python test_training.py --horizon 60 --n-samples 3000")
    print("  python test_training.py --horizon 300 --n-samples 3000")
    print("  python test_training.py --horizon 600 --n-samples 3000")


if __name__ == "__main__":
    main()
