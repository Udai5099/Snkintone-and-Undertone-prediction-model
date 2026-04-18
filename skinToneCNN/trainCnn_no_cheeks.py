from skin_tone_experiment import DATASET_NAMES, ExperimentConfig, run_experiment


if __name__ == "__main__":
    run_experiment(
        ExperimentConfig(
            loss_name="skin_tone_perceptual",
            experiment_name="ablation_large_face_fullft",
            model_name="mobilenet_v3_large",
            dataset_names=DATASET_NAMES,
            use_cheek_roi=False,
            full_fine_tuning=True,
        )
    )
