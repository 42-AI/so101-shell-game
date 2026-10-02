"""Ajoute src/ au sys.path pour pytest sans installation du paquet."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
