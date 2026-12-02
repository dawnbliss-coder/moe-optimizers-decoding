import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="ANLP Assignment 2 entrypoint")
    parser.add_argument(
        "--part",
        choices=["1", "2", "3"],
        required=True,
        help="Which assignment part to run (1=MoE, 2=Optimizers, 3=Decoding)",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file")
    args = parser.parse_args()

    if args.part == "1":
        from src.part1.train import main as run
    elif args.part == "2":
        from src.part2.train import main as run
    else:
        from src.part3.evaluate import main as run

    run(args.config)


if __name__ == "__main__":
    main()
