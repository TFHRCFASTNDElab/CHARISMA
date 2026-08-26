# Data Subfolder Guidelines & Metadata

This directory contains sample dataset(s), data specifications, and external retrieval links for this NDE evaluation project.

---

## Data Storage Rules

To keep the repository fast and lightweight, strictly follow these file size guidelines:

* **Sample Data (< 50 MB):** Place a lightweight, representative sample dataset directly in this folder (e.g., `sample_data.csv` or `sample_scan.h5`). This allows end users and automated CI/CD pipelines to run demo code immediately.
* **Large Datasets (> 50 MB):** Do **NOT** commit large raw NDE files to Git. Host them on external public or institutional repositories (e.g., Zenodo, Figshare, OSF, or agency cloud storage) and provide the access metadata below.

---

## External Dataset Information (For Datasets > 50 MB)

* **Dataset Title:** [e.g., 3D Ground Penetrating Radar Survey of Concrete Bridge Deck]
* **External DOI / URL:** [e.g., https://doi.org/10.5281/zenodo.XXXXX or Cloud Storage Link]
* **Repository Platform:** [e.g., Zenodo / Figshare / AWS S3 / NTL ROSA P / Box]
* **Total File Size:** [e.g., 4.2 GB]
* **Raw File Format(s):** [e.g., `.h5`, `.vol`, `.diconde`, `.csv`, `.mat`]

### Manual Download Instructions
1. Download the full dataset from the DOI/URL link provided above.
2. Unzip or extract the downloaded files directly into this `data/` folder.
3. Confirm that the extracted file names match those expected by `code/main.py`.

---

## Included Sample Data Specifications

Document the parameters of the sample dataset provided directly inside this directory:

| Parameter | Description / Value |
| :--- | :--- |
| **Sample File Name** | `sample_data.csv` (or `.h5` / `.mat`) |
| **File Size** | [e.g., 4.5 MB] |
| **Data Matrix Dimensions** | [e.g., 1000 rows × 12 columns or (X, Y, Z) grid size] |
| **Spatial / Time Resolution** | [e.g., 0.05 m scan spacing / 0.1 ns sampling rate] |
| **Physical Units** | [e.g., Position (m), Depth (mm), Signal Amplitude (mV)] |

---

## Optional Automated Data Download

If an automated fetch script is included in your `code/` directory, users can download the full dataset automatically via command line:

```bash
python code/download_data.py
