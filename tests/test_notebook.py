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
        refs = ["scripts/train.py", "scripts/eval_test.py", "requirements.txt"]
        refs += ["scripts/run_queues.py"] if out == mkk.OUT else ["scripts/track_video.py", *mk.CFGS]
        for rel in refs:
            assert rel in text, f"{out.name} không gọi {rel}"
            assert (mk.REPO / rel).is_file(), rel


def test_kaggle_queues_cover_all_experiments_once():
    """2 GPU: mỗi config đúng một hàng đợi; 1 GPU: cả 4 config trên GPU 0."""
    import run_queues
    for queues in (mkk.QUEUES_2GPU, mkk.QUEUES_1GPU):
        specs = [run_queues.parse_queue(q.split(" ", 1)[1]) for q in queues]
        cfgs = [c.as_posix() for _, cs in specs for c in cs]
        assert sorted(cfgs) == sorted(mk.CFGS)
        assert len({d for d, _ in specs}) == len(specs)
