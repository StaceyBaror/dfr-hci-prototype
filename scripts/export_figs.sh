#!/usr/bin/env bash
set -euo pipefail

# ====== CONFIGURATION ======
# Absolute path to your thesis figures directory on your Mac
THESIS_FIG_DIR="/Users/staceybaror/Documents/thesis/figures"

# Source directory where your plots are stored inside the repo
SRC_DIR="docs/figures"

echo "== DFR-HCI figure export =="
echo "Source:      $SRC_DIR"
echo "Destination: $THESIS_FIG_DIR"
echo

# Ensure source directory exists
if [ ! -d "$SRC_DIR" ]; then
  echo "ERROR: Source directory '$SRC_DIR' does not exist."
  echo "Have you run:  python eval/generate_plots.py  ?"
  exit 1
fi

# Ensure thesis figure directory exists
mkdir -p "$THESIS_FIG_DIR"

# Copy PNGs
cp "$SRC_DIR"/*.png "$THESIS_FIG_DIR"/

echo "Copied the following files:"
ls -1 "$THESIS_FIG_DIR"/*.png

echo
echo "Done. Thesis figures are now updated."

