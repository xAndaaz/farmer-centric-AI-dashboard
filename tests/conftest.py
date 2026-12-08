import sys
from pathlib import Path

# Make `utils` importable the same way `streamlit run Home.py` does
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
