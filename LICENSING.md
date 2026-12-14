# Licensing and attribution

## ChEMBL data

The CSV in `data/raw/` is the ChEMBL activity export supplied for the academic project. It covers target CHEMBL3563 and is preserved byte for byte. The export does not identify its ChEMBL release. The checksum in [references.sha256](references.sha256) identifies the snapshot used here.

ChEMBL data is provided by EMBL-EBI under the Creative Commons Attribution-ShareAlike 3.0 Unported license. The published artifacts in `results/` and `references/qsar_splits_original.csv` are shared under the same terms to the extent that they adapt ChEMBL data. The pipeline adds audit annotations, curates structures and activity measurements, and generates descriptors, predictions, and analysis summaries. [ChEMBL](https://www.ebi.ac.uk/chembl/) · [ChEMBL licensing FAQ](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/general-questions) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

Please cite Zdrazil et al., *The ChEMBL Database in 2023: a drug discovery platform spanning multiple bioactivity data types and time periods*, Nucleic Acids Research 52(D1), D1180–D1192 (2024). [ChEMBL paper](https://doi.org/10.1093/nar/gkad1004)

## Project code, report, and course materials

Copyright © 2026 Davi Yuuhei Momoeda. All rights reserved in the author's original source code, tests, and academic report text.

The code is made available for portfolio review. No software license or permission for commercial use is granted. Commercial use requires prior written permission from the copyright holder. GitHub's terms govern viewing and forking a public repository on the platform. The ChEMBL data remains subject to the terms above. [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

The original KNIME workflow and assignment handout are kept with the academic materials. Their redistribution terms could not be verified.

## Dependencies

Packages are installed from the pinned version list and distributed under their upstream terms. The installed package metadata was reviewed. Major dependencies report BSD-family licenses (RDKit, pandas, scikit-learn, SciPy), a combination of permissive terms (NumPy), the Matplotlib project license (classified as Python Software Foundation License), and MIT (pytest, Ruff). The installed wheels carry their upstream license notices, including terms for bundled components where applicable. No dependency binaries are bundled.
