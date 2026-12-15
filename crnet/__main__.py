"""Command-line entry point for training and evaluation."""

import argparse
import logging
from datetime import datetime
from pathlib import Path

from .config import DATASETS


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate CRnet.")
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    args = parser.parse_args()

    from .data import XlsaDataset

    args.log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    log_path = args.log_dir / "{}-{}-{}.log".format(
        args.dataset, args.command, timestamp
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(str(log_path), encoding="utf-8"),
        ],
    )
    logger = logging.getLogger(__name__)

    config = DATASETS[args.dataset]
    data_dir = args.data_root / args.dataset
    logger.info(
        "CRnet | command=%s dataset=%s gpu=%d data=%s log=%s",
        args.command,
        args.dataset,
        args.gpu,
        data_dir,
        log_path,
    )
    dataset = XlsaDataset(data_dir, config.attribute_scale)
    checkpoint_paths = (
        args.model_dir / "{}_CM.pkl".format(args.dataset),
        args.model_dir / "{}_RM.pkl".format(args.dataset),
    )

    if args.command == "train":
        from .train import train

        args.model_dir.mkdir(parents=True, exist_ok=True)
        train(dataset, config, checkpoint_paths, args.gpu)
    else:
        from .evaluate import evaluate_checkpoint

        evaluate_checkpoint(dataset, checkpoint_paths, args.gpu)


if __name__ == "__main__":
    main()
