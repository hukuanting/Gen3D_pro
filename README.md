# AptaGen-3D

AptaGen-3D is a structure-aware research platform for aptamer design. It combines protein–nucleic-acid interface analysis, sequence generation and ranking, explainability, and in-silico PK/ADMET checks in one reproducible Python project.

The repository contains both a local Streamlit exhibition interface and the research pipelines behind it. The default exhibition case uses a thrombin / HD22 complex and bundled structure-analysis tables, so the scientific story can be reviewed without downloading model checkpoints.

## Run the offline demo

Use Python 3.10 or newer. The lightweight dependency file is enough for the reference viewer and the PBPK/ADMET demonstration:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-demo.txt
streamlit run 08_application/app.py --server.port 8501
```

Open `http://127.0.0.1:8501/?demo=1`. On Windows, `08_application/run_ui.bat` performs the same launch with the active Conda/Python environment.

See the [five-minute walkthrough](docs/DEMO_GUIDE.md) for the demo flow and the evidence used at each step.

The demo provides:

- an interactive residue-level 3D view of the thrombin / HD22 reference complex;
- automatic interface-residue detection and geometry QC;
- six candidate structures linked to the stored SPR evidence table;
- sequence composition, developability gates, structure metrics, and XAI outputs;
- an optional paired PBPK/ADMET simulation that writes only to the ignored `06_inference/outputs/` directory.

The reference case is an evidence browser, not a claim that a model checkpoint is present. Live sequence generation and docking require the local data and checkpoints described below.

## Full research environment

Install the complete training and structure-simulation stack with:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
```

The default test command uses the paths in [pytest.ini](pytest.ini), including the evidence catalog and reporting study. Tests requiring local research tables skip when those inputs are absent. The vendored `third_party/fpocket-master/tests/` suite is not part of this command because it requires the upstream native `bin/fpocket` executable.

## Project map

See [workspace layout](docs/LOCAL_LAYOUT.md) for the physical directories and import namespace.

| Path | Role |
| --- | --- |
| `06_inference/inference/` | Inference modules |
| `08_application/app.py` | Streamlit exhibition and live-analysis entry point |
| `08_application/ui/` | Pure presentation, structure parsing, charts, and scientific display contracts |
| `04_model_training/core/` | Experiment presets and shared structure utilities |
| `02_data_processing/data_prep/` | Dataset construction, contact supervision, and hard-negative pipelines |
| `02_data_processing/archive/` and `configs/archive.toml` | Unified access, index and validation of the raw structure archive ([guide](docs/raw-archive.md)) |
| `04_model_training/modeling/` | Configurations, datasets, models, trainers and tests |
| `02_data_processing/preprocessing/`, `02_data_processing/feature_extraction/`, and `07_validation/docking/` | Structure preparation, feature extraction, and docking |
| `07_validation/xai/` and `07_validation/xai_reports/` | Explainability pipelines and generated evidence reports |
| `07_validation/admet/` | Deterministic whole-body PBPK/ADMET simulation and ranking |
| `experiments/sandbox/` | Experimental diffusion-generator prototype kept separate from production training code |
| `06_inference/inference_data/` | Small structure fixtures and ApoE structural-analysis example |
| `09_publication/paper/` | Research analysis scripts and reports, including the demo tables in `09_publication/paper/analysis/` |
| `09_publication/thesis_assets/` | Curated thesis figures, tables, and insertion snippets |
| `docs/` | Exhibition guide and layout notes |
| `third_party/APBS-3.0.0_Windows/` and `third_party/fpocket-master/` | Bundled third-party structure-analysis tools |

The experiment presets live in `04_model_training/core/experiment_settings.py`. They define data contracts, staged training semantics, checkpoints, and output locations rather than hiding them inside the UI.

### Research documents

- [Cross-material evidence catalog and publication reporting study](docs/molecular-evidence.md) compares the coverage of local DNA and RNA records with published aggregate structure counts. The study evaluates whether a numeric field was recorded. It does not evaluate molecular binding or generation quality.

- [System Technical Overview](docs/System%20Technical%20Overview.md)
- [Conditional generator thesis draft](09_publication/thesis/conditional_generator_thesis_section.md)
- [Scorer–generator system thesis draft](09_publication/thesis/scorer_generator_system_thesis_section.md)
- [Structure prediction analysis](09_publication/paper/analysis/README_structure_prediction_metrics.md)
- [Explainability reports](07_validation/xai_reports/README_XAI_EXPLAINABLE.md)

## Cloud Demo

The repository is ready for Streamlit Community Cloud. Create an app from `08_application/app.py` on the pushed branch and select `requirements-demo.txt` in the deployment settings. The app URL can then be shared with `?demo=1` appended.

The full `requirements.txt` intentionally includes PyTorch Geometric, ESM, OpenMM, and training dependencies. It is appropriate for a research workstation, but the lightweight demo file keeps a public reference viewer fast to provision. Cloud runtimes do not contain the ignored `01_raw_data/` and `03_training_data/`, `05_model_output/checkpoints/`, or `06_inference/outputs/` directories, so live checkpoint inference is disabled until those artifacts are mounted or supplied separately.

## Scientific scope

The interface separates structural evidence, learned scores, developability heuristics, and PBPK proxies. Predicted interface geometry, apparent Kd values, pLDDT/ipTM, XAI attributions, and simulated exposure are computational evidence; they are not substitutes for SPR, biochemical replication, pharmacology, or toxicity experiments. The generation pipeline therefore keeps length/GC/homopolymer gates and reports the relevant uncertainty and failure state instead of presenting a computational rank as biological validation.

## Repository boundaries

Large raw datasets, MSA files, checkpoints, generated results, temporary uploads, and local presentation exports remain ignored. The repository keeps source code, tests, compact reports, and the small deterministic fixtures needed for the public demo. Store model/data artifacts in a release, object store, or mounted research workspace and record their paths in the experiment configuration.

Local research inputs belong in `01_raw_data/` and `03_training_data/`, model weights in `05_model_output/checkpoints/`, and run outputs in `06_inference/outputs/`. These directories can contain work that is only available on the current machine. The demo reads its bundled fixtures from `06_inference/inference_data/` and `09_publication/paper/`.

## License

See [LICENSE](LICENSE). The bundled `fpocket-master` component retains its upstream licensing and notices.
