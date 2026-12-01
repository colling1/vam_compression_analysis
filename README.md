# vam_compression_analysis
Python data processing script and raw MTS compression datasets for DTU BSc project on VAM
*"Effect of Photoinitiator Concentration and Illumination Intensity on Mechanical Properties in Tomographic Volumetric Additive Manufacturing"*.

## Contents
- `process_compression.py`: Parses raw MTS `.dat` files, applies 610 N load-cell tare and ASTM D695 Annex A1 toe compensation, interpolates curves onto a common 0.01 mm displacement grid, runs Welch's t-tests, and exports plots.
- `data/`: Raw MTS compression `.dat` files for all 10 tested samples (`HPI-HI`, `HPI-LI`, `LPI-HI`, `LPI-LI`).

## How to Run
```bash
pip install numpy pandas matplotlib openpyxl scipy
python process_compression.py
