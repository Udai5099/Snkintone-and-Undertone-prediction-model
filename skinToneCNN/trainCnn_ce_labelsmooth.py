from skin_tone_experiment import DATASET_NAMES, ExperimentConfig, run_experiment


if __name__ == "__main__":
    run_experiment(
        ExperimentConfig(
            experiment_name="baseline_ce_labelsmooth",
            model_name="mobilenet_v3_large",
            loss_name="cross_entropy",
            dataset_names=DATASET_NAMES,
            label_smoothing=0.05,
            use_class_weights=False,
            use_weighted_sampler=False,
            use_cheek_roi=True,
            full_fine_tuning=True,
        )
    )
