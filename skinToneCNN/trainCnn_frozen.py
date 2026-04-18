from skin_tone_experiment import DATASET_NAMES, ExperimentConfig, run_experiment


if __name__ == "__main__":
    run_experiment(
        ExperimentConfig(
            experiment_name="ablation_large_cheeks_frozen",
            model_name="mobilenet_v3_large",
            dataset_names=DATASET_NAMES,
            use_cheek_roi=True,
            full_fine_tuning=False,
        )
    )
