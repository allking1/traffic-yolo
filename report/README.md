# Báo cáo Bài tập lớn IT4653: nguồn LaTeX

Bản PDF đã biên dịch: [`BaoCao_Nhom4.pdf`](BaoCao_Nhom4.pdf) (74 trang). Tư liệu làm slide (dàn ý, hình, số liệu) nằm ở [`../slides/`](../slides/).

## Biên dịch

- Tệp chính: `main.tex`, trình biên dịch pdfLaTeX.
- Tài liệu tham khảo: biblatex với `backend=bibtex`, tệp `references.bib`.
- Thứ tự chạy: pdfLaTeX → BibTeX → pdfLaTeX → pdfLaTeX (`latexmk -pdf main.tex` tự làm đủ các bước).
- Thư mục này tải nguyên lên TeXPage hoặc Overleaf là biên dịch được.

## Cấu trúc

- `main.tex`: định dạng chung, mục lục, danh mục, ghép các chương.
- `cover.tex`: trang bìa.
- `abbreviation.tex`: danh mục thuật ngữ và từ viết tắt.
- `references.bib`: 43 tài liệu tham khảo, đã đối chiếu với arXiv hoặc DOI.
- `Chuong/`: 6 chương.
- `figures/`: 15 hình (JPEG). Script sinh hình: [`scripts/report_figures.py`](../scripts/report_figures.py).
