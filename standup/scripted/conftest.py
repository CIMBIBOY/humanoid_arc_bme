"""pytest collection rules of standup/scripted (the restored experiment scripts and their tests)."""
# sim_runner_test.py and the night/front lab scripts named like tests (f1_test.py, test_chain.py, test_roll.py) are command-line
# scripts: they read sys.argv and run MuJoCo simulations at import time, so pytest must not import them.
collect_ignore = ["sim_runner_test.py", "night/front/f1_test.py", "night/front/test_chain.py", "night/front/test_roll.py"]

