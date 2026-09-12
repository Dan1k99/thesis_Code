# Thesis Scientific Integrity & API Governance

This document defines mandatory, non-negotiable standards for code execution, mathematical modeling, feature engineering, and external API usage within this thesis codebase.

## 1. Strict Scientific & Mathematical Formula Integrity
- **No Proxy Band Substitutions**: Never substitute missing spectral bands, sensors, or spatial variables with proxies or fallbacks (e.g., using `Red` in place of `Red Edge` for NDRE calculation).
- **Explicit NaN Handling**: If a raster dataset or satellite sensor lacks a physical band required for a specific vegetation index or texture metric, that derived feature MUST evaluate to `NaN` / `Null`.
- **Literature Alignment**: Every scientific index, ratio, and texture formula must adhere strictly to established peer-reviewed remote sensing literature.

## 2. API Quota & External Resource Safeguards
- **Pre-Order Validation & Confirmation**: Before placing orders or running scripts that consume external API quotas, credits, or download allowances (specifically Planet Data/Orders API):
  1. Inspect and explicitly verify the exact request payload parameters (`item_type`, `product_bundle`, asset types, clip geometries).
  2. State the total number of scenes/orders and estimated quota consumption to the USER.
  3. **Obtain explicit USER confirmation BEFORE submitting the API order**.
- **No Unverified Default Bundles**: Never assume default API bundle strings (e.g., defaulting to 4-band `analytic_sr_udm2` when 8-band `analytic_8b_sr_udm2` is expected). Always inspect sensor metadata and verify capabilities first.

## 3. Explicit Approval for Pipeline Changes
- **Thesis Standards Alignment**: This codebase directly supports an academic Master's/Ph.D. thesis. Any modification to feature definitions, temporal pruning logic, cloud masking thresholds, or aggregation methods MUST be explicitly presented to and approved by the USER before implementation.
- **Proactive Clarification**: Do not hesitate to ask the USER for clarification when requirements contain ambiguity, trade-offs, or resource implications.

## 4. Zero Silent Data Mutations
- **Log and Surface Errors**: Never mask underlying raster processing failures, missing band exceptions, or spatial mismatches with silent try-except fallbacks or synthetic placeholder values.
