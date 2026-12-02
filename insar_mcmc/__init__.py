"""Import alias: ``insar_mcmc.<module>`` -> ``scripts/<module>.py``.

The submitted code was run from a folder called ``insar_mcmc``; some scripts
import each other under that name (e.g. ``from insar_mcmc.stage1_pure_mcmc
import ...``). In this repository the same files are in ``scripts/``. This alias
lets those imports work without editing the submitted scripts.
"""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parent.parent / "scripts")]
