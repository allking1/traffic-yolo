"""Thêm src/ vào sys.path để script chạy được mà không cần pip install -e."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
