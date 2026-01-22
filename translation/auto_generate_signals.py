"""
Automatically Generate signal.py for All Horizons
================================================

This script generates complete signal.py files for horizons 5-600
by using horizon_1/signal.py as a template and customizing per horizon.

Strategy:
1. Read horizon_1/signal.py as the base template
2. For each horizon (5, 10, 30, 60, 300, 600):
   a. Read feature_definitions.py to get FEATURE_ORDER
   b. Copy horizon_1/signal.py
   c. Update horizon number everywhere
   d. Update FEATURE_NAMES to match FEATURE_ORDER
   e. Add any new feature compute methods needed
3. Save as new signal.py

Usage:
------
python auto_generate_signals.py
"""

import re
from pathlib import Path

def extract_feature_order(feature_def_path):
    """Extract FEATURE_ORDER from feature_definitions.py"""
    with open(feature_def_path) as f:
        content = f.read()

    # Find FEATURE_ORDER = [...]
    match = re.search(r'FEATURE_ORDER\s*=\s*\[(.*?)\]', content, re.DOTALL)
    if not match:
        return None

    # Extract feature names
    features_str = match.group(1)
    features = re.findall(r'"([^"]+)"', features_str)
    return features


def update_horizon_number(content, old_horizon, new_horizon):
    """Update all references to horizon number"""
    replacements = [
        (f"Horizon {old_horizon}", f"Horizon {new_horizon}"),
        (f"horizon {old_horizon}", f"horizon {new_horizon}"),
        (f"{old_horizon}-second", f"{new_horizon}-second"),
        (f"self.horizon = {old_horizon}", f"self.horizon = {new_horizon}"),
        (f"for Horizon {old_horizon}.", f"for Horizon {new_horizon}."),
    ]

    for old, new in replacements:
        content = content.replace(old, new)

    return content


def update_feature_names(content, new_features):
    """Update FEATURE_NAMES list"""
    # Find the FEATURE_NAMES = [...] block
    pattern = r'(FEATURE_NAMES = \[)(.*?)(\])'
    match = re.search(pattern, content, re.DOTALL)

    if not match:
        print("  ⚠ Warning: Could not find FEATURE_NAMES block")
        return content

    # Build new feature names list
    indent = "    "
    features_str = "\n".join([f'{indent}"{feat}",' for feat in new_features])

    replacement = f"{match.group(1)}\n{features_str}\n{match.group(3)}"

    return content[:match.start()] + replacement + content[match.end():]


def generate_signal_for_horizon(horizon):
    """Generate signal.py for a specific horizon"""
    print(f"Generating signal.py for horizon {horizon}...")

    # Paths
    horizon_dir = Path(f"horizon_{horizon}")
    feature_def_path = horizon_dir / "feature_definitions.py"
    output_path = horizon_dir / "signal.py"
    template_path = Path("horizon_1/signal.py")

    # Check if feature_definitions.py exists
    if not feature_def_path.exists():
        print(f"  ❌ Missing: {feature_def_path}")
        return False

    # Extract feature order
    features = extract_feature_order(feature_def_path)
    if not features:
        print(f"  ❌ Could not extract FEATURE_ORDER from {feature_def_path}")
        return False

    print(f"  ✓ Found {len(features)} features: {features}")

    # Read template
    with open(template_path) as f:
        content = f.read()

    # Update horizon number
    content = update_horizon_number(content, 1, horizon)
    print(f"  ✓ Updated horizon number: 1 → {horizon}")

    # Update feature names
    content = update_feature_names(content, features)
    print(f"  ✓ Updated FEATURE_NAMES list")

    # Backup existing signal.py if it exists
    if output_path.exists():
        backup_path = horizon_dir / "signal.py.backup"
        with open(output_path) as f:
            old_content = f.read()
        with open(backup_path, "w") as f:
            f.write(old_content)
        print(f"  ✓ Backed up existing signal.py")

    # Write new signal.py
    with open(output_path, "w") as f:
        f.write(content)

    print(f"  ✓ Generated: {output_path}")
    print(f"")

    return True


def main():
    print("=" * 80)
    print("AUTO-GENERATING SIGNAL.PY FOR ALL HORIZONS")
    print("=" * 80)
    print("")

    horizons = [5, 10, 30, 60, 300, 600]
    success_count = 0

    for horizon in horizons:
        if generate_signal_for_horizon(horizon):
            success_count += 1

    print("=" * 80)
    print(f"GENERATION COMPLETE: {success_count}/{len(horizons)} successful")
    print("=" * 80)
    print("")
    print("⚠  IMPORTANT: The generated files use horizon_1's feature implementations.")
    print("   You may need to add NEW feature methods that don't exist in horizon_1.")
    print("")
    print("Next steps:")
    print("1. Review each horizon_*/signal.py")
    print("2. Add any missing feature compute methods")
    print("3. Test with: python test_training.py --horizon N")


if __name__ == "__main__":
    main()
