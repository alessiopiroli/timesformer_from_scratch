import argparse

from timesformer.trainer.trainer import Trainer
from timesformer.utils.misc import load_config


def main(args):
    cfg = load_config(args.cfg)
    trainer = Trainer(cfg)
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "cfg", type=str, nargs="?", default="timesformer/config/timesformer_config.yaml", help="cfg path"
    )
    args = parser.parse_args()
    main(args)
