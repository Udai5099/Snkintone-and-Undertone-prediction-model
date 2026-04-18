from skin_tone_experiment import DATASET_NAMES, ExperimentConfig, run_experiment


if __name__ == "__main__":
    run_experiment(
        ExperimentConfig(
            experiment_name="ablation_resnet50_cheeks_fullft",
            model_name="resnet50",
            dataset_names=DATASET_NAMES,
            use_cheek_roi=True,
            full_fine_tuning=True,
            img_size=224,
            batch_size=24,
            classifier_hidden=256,
            dropout=0.3,
        )
    )
