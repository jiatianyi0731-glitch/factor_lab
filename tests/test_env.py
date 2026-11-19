"""The venv can import and train LightGBM (libomp rpath fix, see README 环境搭建)."""
from tools.check_env import main


def test_lightgbm_works():
    main()
