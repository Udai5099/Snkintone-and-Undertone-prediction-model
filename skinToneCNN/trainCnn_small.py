from skin_tone_experiment import DATASET_NAMES, ExperimentConfig, run_experiment


if __name__ == "__main__":
    run_experiment(
        ExperimentConfig(
            experiment_name="ablation_small_cheeks_fullft",
            model_name="mobilenet_v3_small",
            dataset_names=DATASET_NAMES,
            use_cheek_roi=True,
            full_fine_tuning=True,
            img_size=128,
            batch_size=64,
            classifier_hidden=128,
        )
    )
