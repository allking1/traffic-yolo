"""Bắt lỗi notebook Colab/Kaggle trước khi push (mỗi lần chạy trên GPU tốn công + quota)."""
import json

import pytest
from IPython.core.inputtransformer2 import TransformerManager

import make_colab_notebook as mk
import make_kaggle_notebook as mkk

NOTEBOOKS = [
    pytest.param(mk.OUT, lambda: mk.render(), id="colab"),
    pytest.param(mkk.OUT, lambda: mk.render(mkk.CELLS, kaggle=True), id="kaggle"),
]


@pytest.mark.parametrize("out, render", NOTEBOOKS)
def test_notebook_is_regenerated(out, render):
    """Notebook phải khớp với script sinh ra nó."""
    assert out.read_text(encoding="utf-8") == render(), \
        f"{out.name} cũ: chạy `python scripts/make_colab_notebook.py` và `make_kaggle_notebook.py` rồi commit."


def _code_cells(out):
    nb = json.loads(out.read_text(encoding="utf-8"))
    return [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]


@pytest.mark.parametrize("out, render", NOTEBOOKS)
def test_code_cells_compile_as_ipython(out, render):
    tm = TransformerManager()
    for i, src in _code_cells(out):
        compile(tm.transform_cell(src), f"<{out.name} cell {i}>", "exec")  # !cmd, %magic -> Python thường


@pytest.mark.parametrize("out, render", NOTEBOOKS)
def test_cells_have_no_broken_string_literals(out, render):
    """Mỗi dòng code phải có số dấu nháy đơn chẵn (bắt lỗi chuỗi bị xuống dòng giữa chừng)."""
    for i, src in _code_cells(out):
        for line in src.splitlines():
            assert line.count("'") % 2 == 0, f"{out.name} cell {i}: {line!r}"


def test_cells_reference_existing_repo_files():
    """Các file mà notebook gọi tới phải có trong repo."""
    for out in (mk.OUT, mkk.OUT):
        text = out.read_text(encoding="utf-8")
        refs = ["requirements.txt"]
        refs += (["scripts/kaggle_run.py"] if out == mkk.OUT
                 else ["scripts/train.py", "scripts/eval_test.py", "scripts/track_video.py", *mk.CFGS])
        for rel in refs:
            assert rel in text, f"{out.name} không gọi {rel}"
            assert (mk.REPO / rel).is_file(), rel


def test_kaggle_code_cells_are_ascii():
    """Ô code của notebook Kaggle chỉ được dùng ASCII: lần đầu (08/12) ô có tiếng Việt có dấu bị cắt hỏng khi
    đưa lên Kaggle (ô chỉ còn "(kh" -> _IncompleteInputError). Tiếng Việt chỉ để trong ô markdown."""
    for i, src in _code_cells(mkk.OUT):
        bad = sorted({ch for ch in src if ord(ch) > 127})
        assert not bad, f"kaggle cell {i} có ký tự không phải ASCII: {bad}"


def test_kaggle_cells_are_short():
    """Notebook Kaggle chỉ gọi scripts/kaggle_run.py: ít ô, ô ngắn, gõ tay được nếu import trục trặc."""
    cells = _code_cells(mkk.OUT)
    assert len(cells) == 3
    assert all(len(src.splitlines()) <= 10 for _, src in cells)


def test_kaggle_guide_has_cells_verbatim():
    """docs/kaggle_guide.md (cách B: gõ tay) phải chứa nguyên văn 3 ô code của notebook Kaggle."""
    guide = (mk.REPO / "docs" / "kaggle_guide.md").read_text(encoding="utf-8")
    for cell in (mkk.CELL_SETTINGS, mkk.CELL_CODE, mkk.CELL_RUN):
        assert cell.strip("\n") in guide, cell
