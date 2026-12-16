# menstrual-aperiodic

Aperiodic (1/f) and neural-timescale analyses of resting-state EEG in relation to hormonal contraceptive (HC) use and menstrual cycle phase. Data: OpenNeuro ds007615 (69 participants: 37 current HC users, 21 past users, 11 never users; eyes-closed and eyes-open recordings).

**Quick orientation:** the current pipeline is `menstrual-preproc-batch.ipynb` -> `menstrual-analysis.ipynb` -> `mechanism3.py`. Most other scripts were written against the earlier pipeline (1-40 Hz bandpass, 1-40 Hz fit) and are marked below.

---

## Current pipeline

| Step | File | What it does |
|---|---|---|
| 1 | `menstrual-preproc-batch.ipynb` | Batch preprocessing for all subjects: 1-100 Hz bandpass, 50/100 Hz notch, resample to 256 Hz, extended-infomax ICA + ICLabel, AutoReject. Epoch length is set by `EPOCH_LEN` (2 s run -> `preproc_bp1-100`, 4 s run -> `preproc_bp1-100_4s`). Subjects with fewer than `MIN_KEPT_EPOCHS` (10) clean epochs are dropped. The 4 s run is eyes-open only. |
| 2 | `menstrual-analysis.ipynb` | Spectral parameterization with specparam on the clean epochs, in fixed and knee mode, 3-40 Hz fit, at both epoch lengths. Saves exponent, offset, knee, knee frequency, R^2, error and `alpha_rel_power` per subject x channel x condition, plus every fitted peak and the full model fits. Cells, in order: (1) main fits, (2) knee diagnostics (is the knee absorbing alpha?), (3) alpha-masked refit (7-14 Hz bridged before fitting), (4) masked vs unmasked comparison and knee-vs-fixed fit gain, (5) subject-level knee-frequency tests (phase, HC vs non-users). |
| 3 | `mechanism3.py` | **New.** Aperiodic exponent by HC formulation (progestin-only vs combined/estrogen-containing) compared with naturally cycling women, on the refit outputs. Includes age and alpha-power adjustment, a never-users-only sensitivity check and a past/never split. Does not use cycle phase. |

`menstrual-preproc.ipynb` is the older single-subject version of the preprocessing (1-40 Hz bandpass, one subject at a time). It is superseded by the batch notebook and is kept for inspecting one subject.

---

## Statistical analyses

| File | Question | Status |
|---|---|---|
| `mechanism.py` | Does cycle phase move the exponent/offset in naturally cycling women (ANOVA, luteal vs first half, ANCOVA + age, day-of-cycle sin/cos)? | Reads the **old** fit (`derivatives/preproc/specparam`). Rerun on the new outputs gave the same conclusion (no significant phase effect); the repo script has not been repointed. |
| `mechanism2.py` | A. phase in HC users and phase x HC. B. formulation, delivery, duration within HC users. C. omnibus model across all women. | Old fit and hard-coded paths. Section B (formulation) is superseded by `mechanism3.py`. Note that phase in HC users is only a self-reported estimate. Needs repointing. |
| `mechanism3.py` | Exponent by formulation vs naturally cycling women (see above). | **Current.** |
| `periodic_analysis.py`, `extract_bandpower.py` | Band-power analyses (canonical and 1/f-adjusted), HC group, phase, formulation; alpha is the headline band. | Old epochs and old fit. Needs rerunning on the new outputs. |
| `classification.ipynb` | Leave-one-subject-out L2 logistic-regression decoding of HC use from aperiodic features, with confound-controlled models. | From the hackathon. **Not** the main analysis. Old outputs. |

### Neural timescales (ACW and knee frequency)

| File | What it does | Status |
|---|---|---|
| `neural_timescales_mechanisms.py` | Phase, HC, formulation and omnibus tests for knee frequency and ACW-0/50/1/e (mirrors `mechanism.py` / `mechanism2.py`). | Reads `acf_timescales.csv` and `knee_frequencies.csv` from the original `preproc` / `preproc_long` folders. |
| `neural_timescales_classification.py` | HC decoding from timescale metrics (mirrors `classification.ipynb`). | Same inputs. Not the main analysis. |
| `neural_timescales_figures_HD.py` | Figures for the timescale metrics. | Same inputs. |

The code that creates `acf_timescales.csv` and `knee_frequencies.csv` is not in this repo, so these scripts need those files regenerated from the new clean epochs before they can be rerun.

---

## Figures and presentation files

| File | Contents |
|---|---|
| `figures.ipynb`, `figures_HD.ipynb` | Presentation figures (HD version saves 300-DPI PNGs). Built from the old outputs. |
| `periodic_fig.py` | Figures for the band-power analyses (old outputs). |
| `methodfig.py`, `methodfig2.py` | Method/pipeline figures from sub-01. Annotations still say "bandpass 1-40, fit 1-40" and should be updated to the current settings. |
| `int_parameters_table.png` / `.pdf` | Table of intrinsic-timescale parameters for the paper. Use the PNG for Google Docs. |
| `hc_aperiodic_deck.pptx`, `presentation_outline_and_background.md` | Presentation deck and its outline. |

---

## Data versions (derivatives folders)

| Folder | Bandpass | Epochs | Notes |
|---|---|---|---|
| `derivatives/preproc` | 1-40 Hz | 2 s | Original pipeline. `specparam/` holds the original fixed-mode fit (1-40 Hz). |
| `derivatives/preproc_long` | original pipeline | 4 s | Used by the timescale scripts for the 4 s window. |
| `derivatives/preproc_bp1-100` | 1-100 Hz | 2 s | Current. Eyes-closed and eyes-open. |
| `derivatives/preproc_bp1-100_4s` | 1-100 Hz | 4 s | Current. Eyes-open only. |

Current specparam outputs live inside the current folders, one subfolder per run:
`specparam_{2s|4s}_{fixed|knee}_{lo}-{hi}Hz[_alphamask7-14]/`
containing `aperiodic_per_subject_channel.csv`, `periodic_peaks.csv`, `models/` (full saved fits), `reports/` and a run summary. `mechanism3.py` writes to `derivatives/mechanism3_results/`.

---

## Analysis decisions (so scripts stay consistent)

- **Fit range 3-40 Hz.** The 1-40 Hz fit sat on the 1-40 Hz filter edges. A fixed-mode fit should not be extended toward 100 Hz.
- **Eyes-open is the primary condition.** HC users have more alpha, which can tilt the fit, so `alpha_rel_power` is saved and used as a covariate.
- **Fixed vs knee mode.** The knee-mode exponent is the slope above the knee and is not comparable to the fixed-mode exponent. Use fixed mode for the exponent and knee mode only for knee frequency (`knee_freq = knee ** (1 / exponent)`).
- **Knee frequency is analysed per subject** (median across channels of log10 knee frequency), because per-channel values are noisy. The alpha-masked refit is the sensitivity check.
- **Groups.** `participants.tsv` `group`: 1 = current HC, 2 = past HC, 3 = never. "Naturally cycling" = groups 2 + 3. Formulation (`hc_usage.tsv` `main_prev`: 1 = progestin-only, 2 = combined) is only defined for current users; it is missing for everyone else and must not be coded as 0.
- **Cycle phase** (`mens_phase`) is only analysed in naturally cycling women (n = 27). For HC users it is a self-reported estimate.

## Notes

- Older scripts (`mechanism*.py`, `periodic_*.py`, `extract_bandpower.py`, `methodfig*.py`) contain hard-coded sandbox paths (`/sessions/...`). Edit the path variables at the top before running them.
- `participants.tsv` and `phenotype/*.tsv` come from the ds007615 download.
