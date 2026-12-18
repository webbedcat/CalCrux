# Calcrux

**Calcrux** is a Python-based analysis pipeline for processing and analyzing calcium fluorescence transients in human-induced pluripotent stem cell-derived cardiomyocytes (hiPSC-CMs).

The pipeline is designed to process fluorescence microscopy videos in .tiff format, extract signals from manually delieneated ROIs, perform signal processing and calcium transient analysis, and generate quantitative results for downstream analysis.

---

## Features

- **Batch analysis:** Process multiple experimental samples (N1, N2, etc.) automatically.
- **ROI-based analysis:** Analyze average fluorescence signals across ROIs or individual ROIs separately.
- **Signal filtering:** Apply median filtering and Savitzky–Golay smoothing.
- **Fluorescence normalization:** Calculate F/F₀ signals.
- **Baseline and trend correction:** Correct baseline variations and fluorescence drift.
- **Calcium transient fitting:** Perform sigmoid fitting and evaluate fit quality.
- **Automated output:** Export quantitative results and processed signals into Excel workbooks.

---

## Experimental Data Organization

Experimental data are organized according to calcium sensor, pacing frequency, and experimental sample.

```text
data/
└── raw/
    └── hiPSC_CM_sensors/
        └── Calbryte520/
            ├── 1Hz/
            │   ├── N1/
            │   │   ├── beats.tif
            │   │   └── rois.zip
            │   └── N2/
            │
            └── 2Hz/
                ├── N1/
                └── N2/
```

Each experimental sample folder contains:

- **TIFF video:** Raw fluorescence microscopy recording.
- **ROI ZIP archive:** ImageJ/Fiji ROI definitions used for fluorescence extraction.

---

## Repository Structure

```text
Calcrux/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── config/
│   └── default_config.py
│
├── src/
│   ├── main.py
│   └── batch_analysis.py
│
├── data/
│   ├── raw/
│   └── example/
│
├── results/
│
├── figures/
│
└── tests/
```

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd Calcrux
```

Create a Python environment:

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

1. Place the experimental data in the appropriate directory under `data/raw/`, following the required folder structure.
2. Open `src/run_analysis.py` and configure the experimental parameters in the `USER SETTINGS` section.
3. Select the calcium sensor and pacing frequency.
4. Choose the analysis mode:
   - `average`: Analyze average fluorescence across all ROIs.
   - `individual_rois`: Analyze individual ROIs separately.
5. Run the main analysis script from the repository root directory:

   ```bash
   python src/run_analysis.py
   ```

---

## Analysis Parameters

The analysis can be customized using the USER SETTINGS section.

| Parameter | Description |
|---|---|
| `folder_name` | Main experimental data directory |
| `sensors` | Calcium sensors to analyze |
| `pacing` | Pacing condition |
| `pacing_frequency` | Stimulation frequency (Hz) |
| `frame_rate` | Imaging acquisition frame rate |
| `analysis_mode` | Average or individual ROI analysis |
| `filter_flag` | Enable/disable signal filtering |
| `FbyF0_flag` | Enable/disable F/F₀ normalization |
| `trendline_flag` | Enable/disable trendline correction |

---

## Output

The analysis generates Excel workbooks containing quantitative calcium transient measurements and processed fluorescence signals.

Depending on the selected analysis mode, outputs include:

- Extracted calcium transient parameters.
- Average calcium transient signals.
- Fitted calcium transient signals.
- Individual ROI measurements and sample-level averages.

---

## Technologies

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- OpenPyXL

---

## Reproducibility and Data Availability

Analysis parameters are explicitly defined to facilitate reproducibility across experimental conditions.

Large raw experimental recordings may be maintained separately from this repository. Representative example datasets can be provided for testing and demonstration purposes, subject to data-sharing permissions.

---

## Author

**Ursa Maity**

Bruegmann Lab

---

## License

License and
