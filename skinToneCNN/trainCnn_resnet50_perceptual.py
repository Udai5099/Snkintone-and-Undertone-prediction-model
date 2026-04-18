from skin_tone_experiment import DATASET_NAMES, ExperimentConfig, run_experiment


if __name__ == "__main__":
    run_experiment(
        ExperimentConfig(
            experiment_name="resnet50_perceptual",
            model_name="resnet50",
            loss_name="skin_tone_perceptual",
            dataset_names=DATASET_NAMES,
            use_class_weights=True,
            use_weighted_sampler=True,
            use_cheek_roi=True,
            full_fine_tuning=True,
            img_size=224,
            batch_size=24,
            classifier_hidden=256,
            dropout=0.3,
        )
    )
