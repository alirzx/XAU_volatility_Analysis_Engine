import subprocess


def run(cmd):
    print(f"\n>>> {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def main():

    # 1. features already built (your pipeline exists)
    # run("python -m src.pipelines.build_feature_pipeline")

    # 2. sequence generation
    run("python -m src.sequence.builders.multi_time_frame_builder")

    # 3. split
    run("python -m src.data.splitters.time_series_split")

    # 4. train
    run("python -m src.training.train_multibranch_lstm")

    # 5. evaluation
    run("python -m src.evaluation.run_evaluation")


if __name__ == "__main__":
    main()