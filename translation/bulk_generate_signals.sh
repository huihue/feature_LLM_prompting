#!/bin/bash
# Bulk generate signal.py for all horizons

set -e

cd /home/limzihui/Desktop/feature_LLM_prompting/translation

for horizon in 5 10 30 60 300 600; do
    echo "========================================="
    echo "Generating signal.py for horizon $horizon"
    echo "========================================="

    # Backup existing signal.py
    if [ -f "horizon_$horizon/signal.py" ]; then
        cp "horizon_$horizon/signal.py" "horizon_$horizon/signal.py.backup"
        echo "  ✓ Backed up existing signal.py"
    fi

    # Copy horizon_1/signal.py as template
    cp "horizon_1/signal.py" "horizon_$horizon/signal_new.py"

    # Update horizon number in the new file
    sed -i "s/Horizon 1/Horizon $horizon/g" "horizon_$horizon/signal_new.py"
    sed -i "s/horizon 1/horizon $horizon/g" "horizon_$horizon/signal_new.py"
    sed -i "s/1-second/$horizon-second/g" "horizon_$horizon/signal_new.py"
    sed -i "s/self.horizon = 1/self.horizon = $horizon/g" "horizon_$horizon/signal_new.py"

    echo "  ✓ Created template from horizon_1"
    echo "  ⚠  Manual step required: Update FEATURE_NAMES and implement feature methods"
    echo "  ⚠  Reference: horizon_$horizon/feature_definitions.py"
    echo ""
done

echo "========================================="
echo "Template generation complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Review each horizon_*/signal_new.py"
echo "2. Update FEATURE_NAMES from feature_definitions.py"
echo "3. Implement missing feature compute methods"
echo "4. Replace signal.py with signal_new.py when ready"
echo "5. Test with: python test_training.py --horizon N"
