import argparse

from timesformer.utils.misc import load_config
from timesformer.visualizer.visualizer import Visualizer


def main(args):
    cfg = load_config(args.cfg)
    visualizer = Visualizer(cfg)
    visualizer.visualize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "cfg", type=str, nargs="?", default="timesformer/config/timesformer_config.yaml", help="cfg path"
    )
    args = parser.parse_args()
    main(args)
