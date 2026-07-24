# InSDN dataset placement

The raw InSDN CSV files are **not redistributed** in this repository. Place the following files in one directory before running Phase 1:

- `Normal_data.csv`
- `OVS.csv`
- `metasploitable-2.csv`

The pipeline searches recursively below the path supplied through `--data-root`.

## SHA-256 checksums used in the reported experiment

| Logical source | SHA-256 |
|---|---|
| Normal | `75c5ea5e3526c9500e3d73cbdb11b99ff3fbfb8dac8dff8c39e9dd35d60556b3` |
| OVS | `8b218c16769dea961028d511928e7da139302afe341cea29dd65e526d580e092` |
| Metasploitable | `5cc80c7b5707bf92d3ea501a9af8b488cc4680f0a5b29b5b608e92bbe6e297a7` |

The reported audit found 343,889 raw rows, removed one exact duplicate, and retained 343,888 rows. See `dataset_audit.json` for columns, source counts, labels, and family counts.
