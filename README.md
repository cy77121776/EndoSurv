<p align="center"><strong>ENDOSURV</strong> &nbsp; · &nbsp; Endoscopic follow-up &nbsp; · &nbsp; Competing risks</p>

# Explainable survival learning from endoscopic findings and clinical records for predicting ulcer healing and recurrence in adults with painless duodenal ulcers

When does a painless duodenal ulcer heal, and how long does the same site remain free of recurrence? ENDOSURV fits a separate survival model for each question. Documented healing closes the first observation period and opens the second.

| | Healing | Recurrence |
|---|---|---|
| **Time starts** | Index endoscopy showing an active crater | First endoscopy confirming healing |
| **Event** | S1 or S2 scar, or complete re-epithelialization without a residual crater | A new crater at the previously healed site |
| **Who contributes** | Eligible adults with a painless presentation | Patients with documented healing and subsequent follow-up |

Death competes with each event. Follow-up ends at the last observation or administrative cutoff. The analysis uses observed procedure dates throughout.

## How the model combines clinical evidence

The model adds contributions from endoscopic findings, clinical history, laboratory measurements and treatment over time. Centred splines describe nonlinear associations. A single interaction links the endoscopic and clinical scores. The analysis combines cause-specific hazards into cumulative incidence curves and reports how individual features contribute to the fitted score.

Patients from **MIMIC-IV 3.1** and **MIMIC-IV-Note 2.2** form the development and internal evaluation groups. A 70/30 split preserves calendar era and event strata. Five-fold model selection takes place within development. The three-centre retrospective cohort and the prospective cohort remain separate for external evaluation.

## From records to curves

Use Python 3.11. Run the commands from the project root in an authorized research workspace. The two PhysioNet access pages are in [dataset_urls.txt](dataset_urls.txt). Keep records and run outputs outside the project.

```sh
cd code
python -m pip install -r requirements.txt
python -m endosurv.experiments inventory ../../hosp
python -m endosurv.experiments screen ../../hosp ../../note ../../review
```

**Review before linking.** Examine each candidate admission and text span. Confirm the index presentation, procedure dates, lesion site, exclusions, treatment history and last follow-up. Mark each decision `include` or `exclude`. A procedure code alone cannot establish an endpoint.

```sh
python -m endosurv.experiments link ../../hosp ../../note ../../review ../../cohort
python -m endosurv.experiments study ../../cohort ../../runs --mode cohorts
python -m endosurv.experiments study ../../cohort ../../runs --mode main
```

<details>
<summary><strong>Hospital tables and clinical review</strong></summary>

The reader accepts CSV and gzip-compressed CSV. It links `patients`, `admissions` and `diagnoses_icd` to `procedures_icd` and `d_icd_procedures`. Screening starts with ICD-9-CM 532.x or ICD-10-CM K26.x. Review discharge narratives and any supporting radiology reports against the original procedure records.

Use `index_review.csv` for the patient history and `procedure_review.csv` for the exact lesion excerpts. Character offsets start at zero and exclude the final offset. Use a stable site label across examinations.

The optional `labevents` and `d_labitems` tables supply blood measurements available before endoscopy. Without a precise time, the cutoff is the start of the procedure day. The latest earlier BMI comes from `omr`. Report haemoglobin and albumin in g/L, CRP in mg/L, white blood cells and platelets in 10⁹/L, and creatinine in mg/dL.

</details>

<details>
<summary><strong>Reviewed cohorts and treatment histories</strong></summary>

| File | Contents |
|---|---|
| `encounters.csv` | One index record per patient, including cohort, centre, predictors, exclusions and follow-up |
| `endoscopies.csv` | Study key, day from index, lesion site and reviewed text |
| `changes.csv` | Dated changes in treatment, smoking cessation or medication coverage |
| `dispensing.csv` | Observed dispensing intervals with an inclusive start and exclusive end |

Use a unique study key across cohorts. Day zero is the index examination. Leave unknown predictor values blank. Compute 30-day coverage from verified dispensing intervals or supply reviewed coverage changes.

Add `--retrospective ../../sites` and `--prospective ../../silent` to a study command to read separate centre directories. Use the same four tables in each directory. The main input then contains only the public cohort. Prospective operations and archived risk estimates belong with the prospective records.

</details>

<details>
<summary><strong>Analyses and outputs</strong></summary>

The `cohorts` run summarizes eligibility, case mix and missingness. The `main` run fits both endpoints and compares discrimination, calibration and clinical utility across models. Each mode writes an aggregate JSON file named for that mode.

```sh
python -m endosurv.experiments study ../../cohort ../../runs --mode all
python -m endosurv.experiments tables ../../runs/all.json ../../panels
```

The full analysis adds feature ablations, sensitivity analyses and stability estimates. The tables command exports CSV tables and PNG figures. Paired reader assessments can also be analysed independently with the `readers` command.

[Study settings](code/study.yaml) separate the published design from engineering defaults. [Method references](claim_to_code.json) connect the equations, tables and figures to their implementation.

</details>

---

Clinical records remain subject to the access terms in [LICENSE](LICENSE). The analyses describe associations for research use.
