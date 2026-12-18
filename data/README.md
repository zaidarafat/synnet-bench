# Datasets

Datasets are **not** redistributed in this repository. Place them in the folders
below (relative to the repository root); the chapter scripts and
`synnet.data.load_nslkdd` look here by default.

## NSL-KDD  →  `data/nslkdd/`

Place these three files (from the Canadian Institute for Cybersecurity's NSL-KDD
distribution) here:

    data/nslkdd/KDDTrain+.txt
    data/nslkdd/KDDTest+.txt
    data/nslkdd/KDDTrain+_20Percent.txt

Most chapter scripts use `KDDTrain+.txt`; Chapter 7 uses `KDDTrain+_20Percent.txt`
and `KDDTest+.txt`. See Chapter 18 and Appendix D for the dataset's provenance,
known defects, and citation (Tavallaee et al., 2009).

## CSE-CIC-IDS-2018 (Chapter 8)  →  `data/cicids/`

Chapter 8's modern-data study uses a stratified sample of the web-attack days
(2018-02-22 and 2018-02-23):

    data/cicids/sample.csv

Build it from the full CSE-CIC-IDS-2018 CSVs, or adjust the `DATA` path at the top
of `chapters/ch08_cicids.py` to point at your own file.

## Storing data elsewhere

Every script resolves its data path relative to the repository root, so dropping
the files in the folders above is enough. If you keep the data somewhere else,
edit the `DATA` line at the top of the relevant script (and `DATA` in
`figures/result_plots.py`) to your path.
