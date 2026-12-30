"""Convert a trained checkpoint to the half-precision file the browser loads.

The file is one JSON string holding base64, because some static hosts (claude.ai artifacts) refuse to serve .bin files.

    python -m guandan_rl.export_web_net models/guandan_v6b/best.pt ../guandan/site/nets/v6.json
"""

import base64
import json
import sys

import numpy as np
import torch


def main() -> None:
    source, target = sys.argv[1:3]
    weights = {k: v.numpy() for k, v in torch.load(source, map_location="cpu", weights_only=True)["model"].items()}
    header = json.dumps([[k, list(v.shape)] for k, v in weights.items()]).encode()
    header += b" " * (-len(header) % 4)
    data = len(header).to_bytes(4, "little") + header
    data += b"".join(np.ascontiguousarray(v, dtype="<f2").tobytes() for v in weights.values())
    with open(target, "w") as f:
        json.dump(base64.b64encode(data).decode(), f)


if __name__ == "__main__":
    main()
