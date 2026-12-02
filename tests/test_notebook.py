"""Bắt lỗi notebook Colab trước khi push (mỗi lần chạy trên Colab tốn công + quota)."""
import json

from IPython.core.inputtransformer2 import TransformerManager

import make_colab_notebook as mk


def test_notebook_is_regenerated():
    """notebooks/colab_train.ipynb phải khớp với scripts/make_colab_notebook.py."""
    assert mk.OUT.read_text(encoding="utf-8") == mk.render(), \
        "Notebook cũ: chạy `python scripts/make_colab_notebook.py` rồi commit."


def test_code_cells_compile_as_ipython():
    nb = json.loads(mk.OUT.read_text(encoding="utf-8"))
    tm = TransformerManager()
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        py = tm.transform_cell(src)  # chuyển !cmd, %magic thành Python thường
        compile(py, f"<cell {i}>", "exec")


def test_cells_have_no_broken_string_literals():
    """Mỗi dòng code phải có số dấu nháy đơn chẵn (bắt lỗi chuỗi bị xuống dòng giữa chừng)."""
    nb = json.loads(mk.OUT.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        for line in "".join(cell["source"]).splitlines():
            assert line.count("'") % 2 == 0, f"cell {i}: {line!r}"


def test_cells_reference_existing_repo_files():
    """Các file mà notebook gọi tới phải có trong repo."""
    text = mk.OUT.read_text(encoding="utf-8")
    for rel in ["scripts/train.py", "scripts/track_video.py", mk.CFG, "requirements.txt"]:
        assert rel in text
        assert (mk.REPO / rel).is_file(), rel
