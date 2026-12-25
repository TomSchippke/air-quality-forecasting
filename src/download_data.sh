#!/bin/bash
# Download the UCI Beijing Multi-Site Air Quality dataset into data/raw/PRSA_Data_20130301-20170228/
set -euo pipefail

mkdir -p data/raw

curl -L --fail -o data/raw/beijing_air.zip \
    https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip

# The UCI archive wraps the data in a second zip (plus a few unrelated files)
unzip -o data/raw/beijing_air.zip -d data/raw/
unzip -o data/raw/PRSA2017_Data_20130301-20170228.zip -d data/raw/

# Keep only the 12 station CSVs
rm -f data/raw/beijing_air.zip data/raw/PRSA2017_Data_20130301-20170228.zip \
      data/raw/data.csv data/raw/test.csv data/raw/*.JPG
rm -rf data/raw/__MACOSX
