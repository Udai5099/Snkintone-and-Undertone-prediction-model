from skin_tone_experiment import DATASET_NAMES, ExperimentConfig, run_experiment


if __name__ == "__main__":
    run_experiment(
        ExperimentConfig(
            experiment_name="baseline_focal",
            model_name="mobilenet_v3_large",
            loss_name="focal_cross_entropy",
            dataset_names=DATASET_NAMES,
            label_smoothing=0.0,
            use_class_weights=True,
            use_weighted_sampler=False,
            use_cheek_roi=True,
            full_fine_tuning=True,
        )
    )
