---
trigger: always_on
---

# Scientific Reproducibility & Portability
- **Deterministic Modeling**: Always define a fixed random seed/state (e.g., `random_state=42` or `np.random.seed(42)`) when fitting regressions, LOWESS models, or sampling points.
- **Portable Filepathing**: Never hardcode Windows-specific absolute paths or backslashes (`\`). Use Python's `pathlib.Path` or `os.path.join` to keep the codebase fully functional across Windows, Linux, and macOS.
- **Tabular Schema Assertions**: Validate column data types and mapping categories (e.g., asserting that `Aleket_cnt` is an integer type between 0 and 15) immediately upon loading CSV files from `clean_tables/`.
- **Strict Formula Integrity**: Never substitute proxy bands or fake fallbacks in scientific calculations (e.g., using Red in place of Red Edge for NDRE). If a required band is missing, return `NaN`.
- **API Quota Safeguards**: Always inspect API payload configurations (product bundles, item types) and obtain explicit USER approval before executing order requests that consume API quotas.
