"""End-to-end: Monte Carlo + nominal flight -> results/, figures/, README.md."""
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import monte_carlo, plots, make_readme

if __name__ == "__main__":
    s = monte_carlo.main()
    plots.main()
    make_readme.main()
    print("pipeline complete; wallclock MC+nominal: %.0f s" % s["wallclock_s"])
