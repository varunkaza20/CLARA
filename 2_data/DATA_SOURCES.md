# Data sources

All 18 datasets are public and real; nothing is synthetic. Files come from the Rdatasets collection (<https://github.com/vincentarelbundock/Rdatasets>, `csv/<package>/<item>.csv`), which republishes the data of the R packages listed below under each package's own terms. `1_code/00_prepare_data.py` downloads a missing file; the files here are the exact copies used for the results.

| File (2_data/raw) | R package | Item | Dataset id(s) |
|---|---|---|---|
| `01_MASS_Pima.tr2.csv` | MASS | Pima.tr2 | pima |
| `02_MASS_Pima.te.csv` | MASS | Pima.te | pima |
| `03_OncoDataSets_BreastCancerWI_df.csv` | OncoDataSets | BreastCancerWI_df | wdbc |
| `04_MLDataR_heartdisease.csv` | MLDataR | heartdisease | heart |
| `05_MASS_biopsy.csv` | MASS | biopsy | biopsy |
| `06_MLDataR_diabetes_data.csv` | MLDataR | diabetes_data | sylhet |
| `07_MLDataR_thyroid_disease.csv` | MLDataR | thyroid_disease | thyroid |
| `08_MLDataR_stroke_classification.csv` | MLDataR | stroke_classification | stroke |
| `09_survival_pbc.csv` | survival | pbc | pbc |
| `10_survival_rotterdam.csv` | survival | rotterdam | rotterdam |
| `11_Stat2Data_ICU.csv` | Stat2Data | ICU | icu |
| `12_CardioDataSets_cardiac_failure_df.csv` | CardioDataSets | cardiac_failure_df | cardiac |
| `13_MASS_birthwt.csv` | MASS | birthwt | birthwt |
| `14_OncoDataSets_LungNodulesDetected_df.csv` | OncoDataSets | LungNodulesDetected_df | nodules |
| `15_medicaldata_blood_storage.csv` | medicaldata | blood_storage | prostate |
| `16_MLDataR_long_stayers.csv` | MLDataR | long_stayers | stranded |
| `17_MASS_Melanoma.csv` | MASS | Melanoma | melanoma |
| `18_survival_cancer.csv` | survival | cancer | lungca |
| `19_Stat2Data_NCbirths.csv` | Stat2Data | NCbirths | ncbirths |

## Dataset roles

| # | Id | Role |
|---|---|---|
| 01 | pima | development |
| 02 | wdbc | development |
| 03 | heart | development |
| 04 | biopsy | development |
| 05 | sylhet | first confirmatory wave |
| 06 | thyroid | first confirmatory wave |
| 07 | stroke | first confirmatory wave |
| 08 | pbc | first confirmatory wave |
| 09 | rotterdam | first confirmatory wave |
| 10 | icu | first confirmatory wave |
| 11 | cardiac | second confirmatory wave |
| 12 | birthwt | second confirmatory wave |
| 13 | nodules | second confirmatory wave |
| 14 | prostate | second confirmatory wave |
| 15 | stranded | second confirmatory wave |
| 16 | melanoma | second confirmatory wave |
| 17 | lungca | second confirmatory wave |
| 18 | ncbirths | second confirmatory wave |

The second-wave list, selection rule and primary comparisons were frozen in `3_results/08_wave2_protocol.json` before any model was run on those datasets. Outcome definitions and excluded columns are in `1_code/claralib/data.py`; `2_data/dataset_summary.csv` gives n, p, prevalence and missingness.
