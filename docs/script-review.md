# Python 逐檔靜態清單（185 檔）

行號指向待查位置。命中規則不等於有錯，空白也不代表通過科學審查。排除第三方工具、環境、上傳及輸出。

| 檔案 | 行數 | 最長函式 | 複查項目 |
|---|---:|---|---|
| `scripts.py` | 9 | — | — |
| `02_data_processing/data_prep/__init__.py` | 1 | — | — |
| `02_data_processing/data_prep/build_finetune_feature_dataset.py` | 1408 | main L891–1404 | 靜默略過例外 L118；刪除操作 L917,947；逐列迴圈 L1035,1040 |
| `02_data_processing/data_prep/build_finetune_hard_negatives.py` | 451 | main L209–447 | 靜默略過例外 L36；逐列迴圈 L252,301；刪除操作 L338 |
| `02_data_processing/data_prep/build_finetune_master_metadata.py` | 440 | main L271–436 | 逐列迴圈 L47,297,361 |
| `02_data_processing/data_prep/build_finetune_site_mapping.py` | 375 | main L223–371 | 逐列迴圈 L241,248 |
| `02_data_processing/data_prep/build_lock_feature_dataset.py` | 3516 | build_dataset L2626–3374 | 靜默略過例外 L460,2988,3256；刪除操作 L2690,2987,3241；抽樣或切分 L2710 |
| `02_data_processing/data_prep/build_nt_contact_supervision.py` | 124 | build_nt_supervision L27–111 | 逐列迴圈 L70,81 |
| `02_data_processing/data_prep/build_pretrain_hard_negatives.py` | 1923 | build_negatives_by_dna_key L601–1125 | 刪除操作 L134,206,209；逐列迴圈 L310,313,742,886,942,1269,1401,1442,1457,1544；抽樣或切分 L1423；靜默略過例外 L175,182,202,207,695 |
| `02_data_processing/data_prep/run_pretrain_dataset_pipeline.py` | 795 | main L448–791 | 逐列迴圈 L49,73；刪除操作 L96,554,756,785；靜默略過例外 L188,230,309,320,786 |
| `02_data_processing/feature_extraction/00_extract_DNA.py` | 114 | main L76–111 | — |
| `02_data_processing/feature_extraction/01_clean.py` | 233 | clean_full_protein L40–199 | 靜默略過例外 L193；刪除操作 L192 |
| `02_data_processing/feature_extraction/02_minimized.py` | 158 | minimize_protein L43–124 | — |
| `02_data_processing/feature_extraction/03_interface.py` | 351 | extract_interface L193–277 | 靜默略過例外 L156；刪除操作 L155 |
| `02_data_processing/feature_extraction/04_features.py` | 279 | pdb_to_graph L65–158 | — |
| `02_data_processing/feature_extraction/05_integrate_esm2.py` | 322 | process_single_fragment L107–252 | 未指定權重載入模式 L123,144；靜默略過例外 L74 |
| `02_data_processing/feature_extraction/__init__.py` | 15 | — | — |
| `02_data_processing/feature_extraction/calculate_electric.py` | 504 | pdb_to_pqr L50–143 | 靜默略過例外 L109；刪除操作 L108 |
| `02_data_processing/feature_extraction/calculate_hydrogenbond.py` | 282 | parse_pqr_line L36–133 | — |
| `02_data_processing/feature_extraction/calculate_hydrophobicity.py` | 128 | calculate_hydrophobicity L52–95 | — |
| `02_data_processing/feature_extraction/calculate_pocket.py` | 220 | run_fpocket_docker L31–79 | 刪除操作 L68,114 |
| `02_data_processing/feature_extraction/calculate_sas.py` | 197 | calculate_sasa_biopython L38–90 | — |
| `02_data_processing/feature_extraction/generate_esm_embeddings.py` | 507 | generate_embedding L163–304 | — |
| `02_data_processing/feature_extraction/generate_pqr.py` | 137 | pdb_to_pqr L47–85 | — |
| `02_data_processing/feature_extraction/integrate_esm2_core.py` | 214 | process_single_fragment L79–214 | 未指定權重載入模式 L96,114；靜默略過例外 L49 |
| `02_data_processing/feature_extraction/recover_features.py` | 94 | main L36–91 | — |
| `02_data_processing/preprocessing/config.py` | 198 | check_dependencies L66–125 | — |
| `02_data_processing/preprocessing/extract_aptamer_sequences.py` | 128 | extract_aptamer_sequences L63–120 | 靜默略過例外 L116 |
| `02_data_processing/preprocessing/extract_dna_structure.py` | 122 | main L66–119 | 逐列迴圈 L91 |
| `02_data_processing/preprocessing/extract_pretrain_structure.py` | 89 | extract_single L23–63 | 逐列迴圈 L77 |
| `02_data_processing/preprocessing/extract_protein_sequences.py` | 98 | extract_protein_sequences L8–77 | — |
| `02_data_processing/preprocessing/prepare_finetuning_data.py` | 1007 | sanitize_pdb_file L130–277 | 靜默略過例外 L379,384,472,589；刪除操作 L378,383,471,586,588 |
| `02_data_processing/preprocessing/prepare_pretraining_data.py` | 316 | build_graph L61–143 | — |
| `02_data_processing/preprocessing/process_antigen.py` | 137 | main L53–134 | — |
| `02_data_processing/utils/check_pdb_downloads.py` | 239 | save_report_txt L169–207 | — |
| `02_data_processing/utils/cif_to_pdb.py` | 37 | convert_directory L13–27 | — |
| `02_data_processing/utils/clean_pretrain_dataset.py` | 101 | main L26–97 | 刪除操作 L80 |
| `02_data_processing/utils/delete_extra_pdb_files.py` | 271 | main L215–267 | 刪除操作 L141 |
| `02_data_processing/utils/dna_builder.py` | 68 | generate_dna_pdb_full L20–65 | — |
| `02_data_processing/utils/inspect_npy.py` | 57 | inspect_grid L9–46 | — |
| `04_model_training/core/__init__.py` | 1 | — | — |
| `04_model_training/core/experiment_settings.py` | 1243 | _deep_update L679–685 | — |
| `04_model_training/core/structure_loading.py` | 162 | _load_structure_from_mmcif_dict L56–143 | — |
| `04_model_training/core/tmp.py` | 76 | visualize_samples L7–52 | — |
| `04_model_training/modeling/__init__.py` | 18 | — | — |
| `04_model_training/modeling/_inspect_data.py` | 23 | — | — |
| `04_model_training/modeling/config/__init__.py` | 33 | — | — |
| `04_model_training/modeling/config/diffusion_config.py` | 129 | from_dict L123–129 | — |
| `04_model_training/modeling/config/generator_config.py` | 260 | from_dict L107–113 | — |
| `04_model_training/modeling/config/model_config.py` | 324 | from_dict L236–246 | — |
| `04_model_training/modeling/data/__init__.py` | 67 | — | — |
| `04_model_training/modeling/data/collators.py` | 219 | collate_pretrain_pairs L107–154 | — |
| `04_model_training/modeling/data/diffusion_generator_data.py` | 213 | __init__ L76–116 | 抽樣或切分 L114 |
| `04_model_training/modeling/data/finetune_dataset.py` | 224 | _load_finetune_graph L49–77 | — |
| `04_model_training/modeling/data/generator_data.py` | 445 | __init__ L148–194 | 靜默略過例外 L289 |
| `04_model_training/modeling/data/integrity.py` | 79 | grouped_holdout L26–61 | — |
| `04_model_training/modeling/data/pretrain_dataset.py` | 412 | __init__ L118–216 | 逐列迴圈 L186,237；抽樣或切分 L149 |
| `04_model_training/modeling/data/schema_validator.py` | 409 | validate_pretrain_data L254–330 | 逐列迴圈 L124；抽樣或切分 L92 |
| `04_model_training/modeling/data/sequence_utils.py` | 245 | compute_folding_features L126–175 | — |
| `04_model_training/modeling/evaluation/__init__.py` | 7 | — | — |
| `04_model_training/modeling/evaluation/metrics.py` | 94 | compute_kd_metrics L65–94 | — |
| `04_model_training/modeling/interfaces/__init__.py` | 3 | — | — |
| `04_model_training/modeling/interfaces/generator_interface.py` | 103 | generate_and_rerank L78–103 | — |
| `04_model_training/modeling/losses/__init__.py` | 21 | — | — |
| `04_model_training/modeling/losses/generator_losses.py` | 94 | dpo_loss L49–71 | — |
| `04_model_training/modeling/losses/loss_combiner.py` | 415 | __call__ L199–311 | — |
| `04_model_training/modeling/losses/parent_marginal.py` | 23 | parent_marginal_nll L5–23 | — |
| `04_model_training/modeling/losses/ranking_losses.py` | 93 | margin_ranking_loss L14–58 | — |
| `04_model_training/modeling/losses/rdrop.py` | 15 | compute_rdrop_loss L7–15 | — |
| `04_model_training/modeling/losses/regression_losses.py` | 66 | kd_regression_loss L22–46 | — |
| `04_model_training/modeling/losses/sequence_losses.py` | 115 | seq_map_contrastive_loss L18–77 | — |
| `04_model_training/modeling/models/__init__.py` | 23 | — | — |
| `04_model_training/modeling/models/diffusion_generator_model.py` | 355 | denoising_loss L216–288 | — |
| `04_model_training/modeling/models/dna_tower.py` | 238 | encode L148–238 | — |
| `04_model_training/modeling/models/dual_tower.py` | 130 | forward L90–130 | — |
| `04_model_training/modeling/models/generator_model.py` | 584 | beam_search L472–566 | — |
| `04_model_training/modeling/models/heads.py` | 90 | __init__ L22–29 | — |
| `04_model_training/modeling/models/protein_tower.py` | 263 | forward L107–139 | — |
| `04_model_training/modeling/tests/__init__.py` | 1 | — | — |
| `04_model_training/modeling/tests/test_diffusion_generator.py` | 141 | test_dataset_resolves_graph_path_fallback_and_collates L75–114 | 抽樣或切分 L70；刪除操作 L78,114,119,137 |
| `04_model_training/modeling/tests/test_generator_data.py` | 190 | test_conditional_dataset_full_view_disables_crop L46–82 | 刪除操作 L51,82,89,110,117,139 |
| `04_model_training/modeling/tests/test_generator_integration.py` | 1177 | test_build_dpo_preferences_uses_specificity_reward_when_offtargets_present L498–588 | 刪除操作 L44 |
| `04_model_training/modeling/tests/test_generator_model.py` | 75 | test_conditioned_forward_shapes L20–40 | — |
| `04_model_training/modeling/tests/test_integrity.py` | 68 | test_parent_marginal_nll L55–68 | 刪除操作 L25 |
| `04_model_training/modeling/tests/test_schema_validator.py` | 97 | test_finetune_validator_audits_split_and_negative_contracts L14–93 | 刪除操作 L19,93 |
| `04_model_training/modeling/tests/test_structure_loading.py` | 85 | test_load_structure_supports_mmcif_without_atom_site_id L70–81 | 刪除操作 L56,58 |
| `04_model_training/modeling/training/__init__.py` | 29 | — | — |
| `04_model_training/modeling/training/diffusion_generator_trainer.py` | 629 | run L492–629 | 抽樣或切分 L98,102,142,147,152,451 |
| `04_model_training/modeling/training/finetune_runner.py` | 676 | run L364–676 | — |
| `04_model_training/modeling/training/generator_trainer.py` | 1508 | run L1076–1241 | 逐列迴圈 L252,271,334；抽樣或切分 L105,577 |
| `04_model_training/modeling/training/memory_bank.py` | 38 | push L24–34 | — |
| `04_model_training/modeling/training/pretrain_runner.py` | 391 | run L199–391 | — |
| `04_model_training/modeling/training/scheduler.py` | 36 | get_lr_scheduler L12–36 | — |
| `04_model_training/modeling/utils/__init__.py` | 17 | — | — |
| `04_model_training/modeling/utils/checkpoint.py` | 179 | restore_models L127–179 | — |
| `04_model_training/modeling/utils/ema.py` | 41 | __init__ L17–22 | — |
| `04_model_training/modeling/utils/generator_metrics.py` | 112 | compute_sequence_metrics L30–66 | — |
| `04_model_training/modeling/utils/optim.py` | 36 | build_adamw_param_groups L13–36 | — |
| `04_model_training/modeling/utils/seed.py` | 62 | restore_rng_state L51–62 | — |
| `04_model_training/modeling/utils/training_artifacts.py` | 126 | save_training_plots L99–126 | — |
| `04_model_training/training/train_finetune.py` | 36 | — | — |
| `04_model_training/training/train_generator_diffusion.py` | 64 | — | — |
| `04_model_training/training/train_generator_dpo.py` | 78 | — | — |
| `04_model_training/training/train_generator_finetune.py` | 49 | — | — |
| `04_model_training/training/train_generator_pretrain.py` | 49 | — | — |
| `04_model_training/training/train_pretrain.py` | 36 | — | — |
| `06_inference/inference/__init__.py` | 6 | — | — |
| `06_inference/inference/design_pipeline.py` | 1162 | run_design L697–1091 | 逐列迴圈 L671 |
| `06_inference/inference/diffusion_generator_inference.py` | 144 | generate L63–113 | 抽樣或切分 L94 |
| `06_inference/inference/generator_inference.py` | 496 | score_sequences L208–282 | 靜默略過例外 L421 |
| `06_inference/inference/predictor.py` | 147 | __init__ L27–75 | — |
| `06_inference/inference_data/apoe_structure_analysis/analyze_apoe_aptamer.py` | 310 | analyze L161–228 | 逐列迴圈 L269 |
| `06_inference/inference_data/apoe_structure_analysis/tests/test_analyze_apoe_aptamer.py` | 18 | test_kabsch_recovers_rigid_rotation_and_translation L7–13 | — |
| `07_validation/admet/aptamer(old).py` | 2053 | plot_pk_curves L1232–1349 | — |
| `07_validation/admet/aptamerpk.py` | 557 | extract L190–254 | — |
| `07_validation/admet/compartments.py` | 143 | — | — |
| `07_validation/admet/draw_confusion_matrix.py` | 77 | main L37–73 | — |
| `07_validation/admet/normalization.py` | 25 | build_suv_like_outputs L13–21 | — |
| `07_validation/admet/ode_system.py` | 212 | _ode L114–208 | — |
| `07_validation/admet/parameter_inference.py` | 201 | fit_optional_tac_parameters L70–115 | — |
| `07_validation/admet/ranking.py` | 42 | rank_aptamers L13–42 | — |
| `07_validation/admet/visualization.py` | 258 | plot_auc_confusion_matrix L114–177 | — |
| `07_validation/docking/parameterized_docking.py` | 1431 | run_fast_guided_docking L770–1401 | 靜默略過例外 L799 |
| `07_validation/docking/pipeline_openmm.py` | 169 | step_3_run_simulation L69–137 | — |
| `07_validation/docking/prep_docking.py` | 84 | generate_dna_pdb L53–81 | — |
| `07_validation/validation/analyze_structure_simple.py` | 188 | nussinov L23–75 | — |
| `07_validation/validation/audit_overlap.py` | 58 | audit L13–54 | 抽樣或切分 L48 |
| `07_validation/validation/build_scorer_pretrain_legacy_plot.py` | 120 | plot_curve L41–74 | — |
| `07_validation/validation/build_thesis_4_1_assets.py` | 457 | write_readme L397–439 | — |
| `07_validation/validation/build_thesis_4_1_key_figures.py` | 184 | write_text_assets L89–153 | — |
| `07_validation/validation/build_thesis_4_1_method_model_curves.py` | 273 | write_tex L203–241 | — |
| `07_validation/validation/build_thesis_4_2_screening_pk_admet_assets.py` | 628 | write_results_text L433–571 | — |
| `07_validation/validation/build_thesis_len1_40_admet_figures.py` | 413 | plot_time_curves L180–269 | 逐列迴圈 L107 |
| `07_validation/validation/check_official_training_ready.py` | 50 | main L21–46 | — |
| `07_validation/validation/plot_training_history.py` | 68 | main L15–64 | — |
| `07_validation/validation/protein_nucleic_binding_report.py` | 357 | analyze L200–279 | — |
| `07_validation/validation/review_scripts.py` | 54 | inspect_file L10–36 | — |
| `07_validation/xai/__init__.py` | 5 | — | — |
| `07_validation/xai/assemble_panel.py` | 20 | main L10–12 | — |
| `07_validation/xai/common.py` | 238 | load_xai_sample_rows L104–173 | 逐列迴圈 L158,185；抽樣或切分 L172 |
| `07_validation/xai/conditioning_validation.py` | 399 | run_conditioning_validation L261–357 | 靜默略過例外 L248；逐列迴圈 L293；抽樣或切分 L105 |
| `07_validation/xai/generator_attn_extractor.py` | 74 | get_aggregated_heatmap L58–73 | — |
| `07_validation/xai/group_ablation.py` | 406 | run_group_ablation L250–376 | 逐列迴圈 L188,273 |
| `07_validation/xai/plot_generator_attn.py` | 30 | main L16–21 | — |
| `07_validation/xai/plot_scorer_shap.py` | 29 | main L17–21 | — |
| `07_validation/xai/residue_ablation.py` | 296 | run_residue_ablation L165–268 | 靜默略過例外 L140；逐列迴圈 L189 |
| `07_validation/xai/run_generator_attn.py` | 131 | main L44–106 | — |
| `07_validation/xai/run_scorer_shap.py` | 80 | main L29–67 | — |
| `07_validation/xai/run_task_spec.py` | 72 | main L17–49 | — |
| `07_validation/xai/scorer_shap_wrapper.py` | 41 | forward L28–41 | — |
| `07_validation/xai/sequence_metrics.py` | 79 | _levenshtein_distance_fallback L13–36 | — |
| `07_validation/xai/tests/__init__.py` | 1 | — | — |
| `07_validation/xai/tests/test_sequence_metrics.py` | 27 | test_residue_classification L20–23 | — |
| `07_validation/xai/visualization/__init__.py` | 10 | — | — |
| `07_validation/xai/visualization/ablation.py` | 190 | render_ablation_figures L69–190 | 逐列迴圈 L130 |
| `07_validation/xai/visualization/attention.py` | 103 | plot_single_heatmap L22–47 | — |
| `07_validation/xai/visualization/conditioning.py` | 254 | render_conditioning_figures L96–254 | — |
| `07_validation/xai/visualization/panel.py` | 64 | render_combined_xai_panel L20–64 | — |
| `07_validation/xai/visualization/shap.py` | 85 | render_scorer_shap_figures L17–85 | — |
| `07_validation/xai/visualization/style.py` | 77 | save_figure L39–60 | — |
| `07_validation/xai_reports/advanced_xai_analysis.py` | 1075 | run_embedding_modality_analysis L476–601 | 逐列迴圈 L699 |
| `07_validation/xai_reports/all_site_xai_annotator.py` | 121 | annotate_ranked_table L29–84 | 逐列迴圈 L50 |
| `07_validation/xai_reports/conditional_generation_xai.py` | 398 | write_report L275–341 | — |
| `07_validation/xai_reports/explainable/01_scorer_shap/regenerate_shap_beeswarm.py` | 163 | main L82–159 | — |
| `07_validation/xai_reports/explainable/02_generator_attention/contact_aware_attention.py` | 305 | _analyze_site L159–228 | — |
| `07_validation/xai_reports/explainable/03_dna_latent_space/visualize_dna_latent_space.py` | 556 | main L469–552 | — |
| `07_validation/xai_reports/explainable/04_kd_validation/embedding_diagnostics.py` | 245 | load_embeddings L36–71 | — |
| `07_validation/xai_reports/explainable/04_kd_validation/visualize_kd.py` | 421 | main L360–418 | 逐列迴圈 L168；未指定權重載入模式 L171 |
| `07_validation/xai_reports/explainable/05_e2e_behavior_validation/run_golden_case_inference.py` | 110 | main L69–106 | 未指定權重載入模式 L76 |
| `07_validation/xai_reports/explainable/06_publication_xai_panel/build_publication_panel.py` | 219 | render_final_defense_panel L155–193 | — |
| `07_validation/xai_reports/explainable/07_rule_based_site_feature_validation/rule_based_site_feature_validation.py` | 375 | write_report L287–339 | 未指定權重載入模式 L79；逐列迴圈 L250,307,310,321 |
| `07_validation/xai_reports/explainable/08_conditioned_null_generation/conditioned_null_generation.py` | 484 | main L377–480 | 逐列迴圈 L82 |
| `07_validation/xai_reports/explainable/08_conditioned_vs_null/conditioned_vs_null.py` | 473 | main L136–323 | — |
| `07_validation/xai_reports/explainable/09_residue_ablation/residue_ablation.py` | 380 | main L111–292 | — |
| `07_validation/xai_reports/explainable/09_residue_ablation/residue_ablation_xai.py` | 407 | build_ablation_tables L191–253 | 逐列迴圈 L81 |
| `07_validation/xai_reports/gradient_attribution.py` | 171 | main L98–154 | — |
| `07_validation/xai_reports/residue_level_xai.py` | 604 | main L478–600 | — |
| `08_application/app.py` | 1404 | render_design_input L545–800 | 刪除操作 L235；逐列迴圈 L1225 |
| `08_application/ui/__init__.py` | 2 | — | — |
| `08_application/ui/charts.py` | 303 | sequence_matrix_figure L111–147 | — |
| `08_application/ui/science.py` | 119 | filter_developable_candidates L91–119 | — |
| `08_application/ui/structure_viz.py` | 526 | build_structure_figure L390–514 | — |
| `08_application/ui/theme.py` | 99 | inject_theme L10–69 | — |
| `09_publication/paper/analyze_af_structures.py` | 1055 | analyze_model L674–819 | 逐列迴圈 L906 |
| `09_publication/paper/analyze_affinity_metrics.py` | 287 | analyze_case L88–160 | 逐列迴圈 L207 |
