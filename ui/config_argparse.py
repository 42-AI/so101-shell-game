import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--cpu",
                    action="store_true",
                    help="Switch to CPU. If not provided, use GPU by default.")
parser.add_argument("--camera-index",
                    type=lambda v: int(v) if v.isdigit() else v,
                    default=1,
                    help="Camera index or device path (e.g. /dev/video20). "
                         "Defaults to 1.")
parser.add_argument("--shared-camera",
                    action="store_true",
                    help="The camera is a copy made by scripts/iphone_split.sh: "
                         "keep it open while lerobot-rollout runs.")
args = parser.parse_args()
