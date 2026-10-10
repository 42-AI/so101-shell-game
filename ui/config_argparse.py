import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--cpu",
                    action="store_true",
                    help="Switch to CPU. If not provided, use GPU by default.")
parser.add_argument("--camera-index",
                    type=int,
                    default=1,
                    help="Camera index to use. Defaults to 1.")
args = parser.parse_args()
