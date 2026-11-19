"""Check that the venv works: Python >= 3.11 and LightGBM loads and trains."""
import sys

import numpy as np


def main() -> None:
    assert sys.version_info >= (3, 11), sys.version
    import lightgbm as lgb
    import pandas as pd
    import sklearn

    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=2000)
    m = lgb.train({"verbose": -1, "num_threads": 2}, lgb.Dataset(X, y), num_boost_round=20)
    assert np.corrcoef(m.predict(X), y)[0, 1] > 0.9
    print(f"OK python {sys.version.split()[0]}, pandas {pd.__version__}, sklearn {sklearn.__version__}, "
          f"lightgbm {lgb.__version__} (OpenMP threads work)")


if __name__ == "__main__":
    main()
