"""Cross-check one complete, fixed well per model with the original R1 forward pass."""

from infer import FAMS, SC, windows, norm, model, inputs, predict
import torch
import numpy as np


def check():
    for f in FAMS:
        if f == "Linear":
            continue
        # Compare against unmodified windows.predict_segment on all four scenarios.
        s = inputs("1519321059")
        net = model(f, 0)
        for sc in SC:
            g = getattr(s, sc)
            full = windows.predict_segment(net, s, g, torch.device("cpu"))
            sparse = predict(net, s, g)
            m = g[:, None] & s.y_eval
            error = np.abs((full - sparse) * norm.y_std)
            print(f, sc, int(m.sum()), error[m].max(), flush=True)
            assert np.max(error[m]) < 0.001


if __name__ == "__main__":
    check()
