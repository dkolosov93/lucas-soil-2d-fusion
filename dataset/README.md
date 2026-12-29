# Data

Download these files and put them in this folder.

**LUCAS samples** (OSSL version 1.3), from <https://docs.soilspectroscopy.org/datasets/LUCAS.html>:

- `ossl_mir_v1.3.csv`
- `ossl_visnir_v1.3.csv`
- `ossl_soillab_v1.3.csv`
- `ossl_soilsite_v1.3.csv`

**Pretraining samples** (OSSL version 1.2):

- <https://storage.googleapis.com/soilspec4gg-public/ossl_visnir_L0_v1.2.csv.gz>
- <https://storage.googleapis.com/soilspec4gg-public/ossl_mir_L0_v1.2.csv.gz>
- <https://storage.googleapis.com/soilspec4gg-public/ossl_soillab_L1_v1.2.csv.gz>

We use the 589 LUCAS samples that have both spectra, and 13,828 other samples for pretraining.
Olsen P values of 0 are below the detection limit and are set to 5 mg/kg. Clay is treated as missing
when clay, silt and sand are all 0.
