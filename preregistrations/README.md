# Archived Pre-Registered Experimental Protocols

This directory archives byte-for-byte snapshots of all six pre-registered protocol Markdown files at the exact Git commits cited in the Main Text (*Data and Software Availability*) and Supporting Information (Sections S4, S6–S9, S11; Tables S4b, S6a, S9a, S9b, and S11b).

## Why Standalone Repository Packaging Is Used

In the laboratory's multi-project internal Git monorepo, commit SHA-1 hashes bind ancestor directory trees that also contain:
1. An early internal manifest (`membership_audit.csv`) storing target values across all 20,298 QMOF structures (including the 2,030 held-out `test_D` structures, which recorded **zero** model evaluations throughout this study),
2. Third-party copyrighted reference PDFs archived during literature screening, and
3. Unrelated follow-up codebases.

To uphold strict `test_D` non-exposure and copyright compliance on public GitHub, this release is packaged as a clean standalone Git repository while preserving **byte-exact** copies of every pre-registered protocol document together with their cryptographic Git `blob` SHA-1 (`git hash-object`) and `SHA-256` digests in [`PREREGISTRATION_PROVENANCE.json`](PREREGISTRATION_PROVENANCE.json).

## Pre-Registered Git Commits Crosswalk

| Short SHA-1 | Full 40-Character Commit SHA-1 | Commit Timestamp (ISO-8601) | Cited In | Archived Protocol File | Git `blob` SHA-1 (`git hash-object`) |
|---|---|---|---|---|---|
| `08728e0` | `08728e05c0ab9ffec3f34495b71e0966ea27b117` | `2026-11-21T01:10:25+08:00` | SI Tables S9a, S9b (R01) | `amendment_029_external_db_bandgap_aliasing_stats.md` | `3316beeac2c64c7c0d88aef743523d4f19e87fbb` |
| `9e582f8` | `9e582f8656b9953bd9d54e5a45b22f78d24f216e` | `2026-11-22T00:37:55+08:00` | Main Text; SI Tables S4b, S9a, S9b (R02) | `amendment_030_vanilla_cgcnn_3arm_dev_3seed.md` | `1f3734711a6a614e5d60f34f5b3971d09db1aa11` |
| `3332fc4` | `3332fc4b36fada8d626108d4102c8d40ac80a733` | `2026-11-22T00:40:23+08:00` | SI Table S4b (R03 launch receipt) | *(launch receipt commit)* | — |
| `e657ede` | `e657eded1a8c2cf201c7cd5473003c0030a1e06d` | `2026-11-22T23:12:02+08:00` | Main Text; SI Tables S6a, S9a, S9b (R03) | `amendment_031_identity_learning_curve.md` | `f00d0bda723ebf3f0be892c0b140bb0a632c1669` |
| `e0ba597` | `e0ba59790fa183bf49aff451a1370efd89189db7` | `2026-11-23T00:20:15+08:00` | SI Section S9; SI Table S9b (R03) | `amendment_031_resource_addendum.md` | `6f872c320e0f81632571b264b4ebba6fd3f6cdea` |
| `f8f7dba` | `f8f7dbadec23b76a7ad74a7af364cc92691008f8` | `2026-11-23T00:24:33+08:00` | SI Table S9b (R04 JARVIS train archive) | *(JARVIS train-fold archive commit)* | — |
| `89a07c1` | `89a07c12536f0c38ba0a0e85e65087c069c809c1` | `2026-11-23T00:27:31+08:00` | Main Text; SI Tables S9a, S9b (R05), S11b | `amendment_032_matbench_fold0.md` | `41a2bd961b9f8d991bb222216a359c75799e10ba` |
| `4450f33` | `4450f33ecf7ff0ef29ef03b7e800a378def814d5` | `2026-11-23T12:16:17+08:00` | Main Text; SI Section S8; SI Tables S9a, S9b (R06) | `amendment_033_jarvis_testfold.md` | `681b269708fc04f1593dd7624567aad08fec5f33` |
| `85ba88a` | `85ba88a9fcd200b329a5fe9dcdd633d58a6e0980` | `2026-11-23T12:48:33+08:00` | SI Table S9b (R06 JARVIS test report) | *(JARVIS test-fold report commit)* | — |

## Verification Command

```bash
python preregistrations/verify_preregistrations.py
```
