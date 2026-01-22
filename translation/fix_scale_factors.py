"""
Fix TARGET_SCALE_FACTORS in all signal.py files
================================================

Each horizon should only have its own scale factor, not the entire dictionary.
"""

import re
from pathlib import Path

# Scale factors by horizon
SCALE_FACTORS = {
    1: 2000,
    5: 1000,
    10: 700,
    30: 400,
    60: 250,
    300: 125,
    600: 100,
}

def fix_scale_factor(horizon):
    """Fix the scale factor in a horizon's signal.py"""
    signal_path = Path(f"horizon_{horizon}/signal.py")

    if not signal_path.exists():
        print(f"❌ Missing: {signal_path}")
        return False

    print(f"Processing horizon {horizon}...")

    with open(signal_path) as f:
        content = f.read()

    scale_factor = SCALE_FACTORS[horizon]

    # Replace the dictionary with a single constant
    old_pattern = re.compile(
        r'# Target scale factors by horizon\s*\n'
        r'TARGET_SCALE_FACTORS = \{[^}]+\}\s*\n\s*\n',
        re.MULTILINE
    )

    new_text = f'# Target scale factor for this horizon ({horizon} second{"s" if horizon > 1 else ""})\n'
    new_text += f'TARGET_SCALE_FACTOR = {scale_factor}\n\n'

    content = old_pattern.sub(new_text, content)

    # Replace the .get() call with direct constant usage
    content = content.replace(
        'scale_factor = TARGET_SCALE_FACTORS.get(horizon, 100)',
        'scale_factor = TARGET_SCALE_FACTOR'
    )

    with open(signal_path, 'w') as f:
        f.write(content)

    print(f"  ✓ Updated horizon {horizon}: scale factor = {scale_factor}")
    return True


def main():
    print("=" * 80)
    print("FIXING TARGET_SCALE_FACTORS IN ALL HORIZONS")
    print("=" * 80)
    print()

    success_count = 0
    for horizon in [5, 10, 30, 60, 300, 600]:  # Skip 1, already done
        if fix_scale_factor(horizon):
            success_count += 1

    print()
    print("=" * 80)
    print(f"COMPLETE: {success_count}/6 horizons updated")
    print("=" * 80)


if __name__ == "__main__":
    main()
