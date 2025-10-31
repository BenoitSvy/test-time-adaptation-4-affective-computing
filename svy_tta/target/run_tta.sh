#!/bin/bash

# Run source-only baseline
echo "Running source-only baseline..."
python target/tta.py target/cfgs/source_only.yaml

# Run batch normalization adaptation
echo "Running batch normalization adaptation..."
python target/tta.py target/cfgs/batch_norm.yaml

# Run TENT adaptation
echo "Running TENT adaptation..."
python target/tta.py target/cfgs/tent.yaml

# Run ViTTA adaptation
echo "Running ViTTA adaptation..."
python target/tta.py target/cfgs/vitta.yaml

echo "All adaptations completed!" 