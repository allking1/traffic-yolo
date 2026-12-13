# Slide bảo vệ BTL IT4653 — Nhóm 4

Thiết kế cho **15 phút trình bày**: 18 slide nội dung (~45 giây/slide) + 4 slide dự phòng cho phần hỏi đáp.

## Biên dịch

- Tệp chính: `Slide_Nhom4.tex`, trình biên dịch **pdfLaTeX**, chạy **2 lần** (lần 1 ghi mục lục, lần 2 hiển thị đúng).
- Tải nguyên thư mục này lên Overleaf hoặc TeXPage là biên dịch được, không cần cài thêm gì.
- Không dùng BibTeX (slide không có danh mục tài liệu tham khảo riêng).

## Cấu trúc thư mục

- `Slide_Nhom4.tex` — toàn bộ nội dung slide.
- `beamerthemeHUST.sty`, `images/` — theme HUST (FRC – FaMI Rebel Club), giữ nguyên bản gốc.
- `figures/` — 15 hình lấy từ `report/figures/` cộng 2 hình cắt thêm cho slide:
  - `gui_counts.jpg` — dải thẻ số đếm (VÀO/RA/RÒNG), cắt từ `fig5_4_gui_flow.jpg`.
  - `gui_frame.jpg` — khung hình có hộp, ID, vết và vạch, cắt từ `fig5_4_gui_flow.jpg`.

## Bố cục 18 slide

| # | Nội dung | Hình/bảng chính |
|---|---|---|
| 1 | Bài toán, ba tầng xử lý | `fig4_1_scenes` |
| 2 | Vì sao cảnh cổng trường khó | `fig4_2_camera_drift` |
| 3 | Kiến trúc hệ thống | TikZ (vẽ thẳng trong slide) |
| 4 | Dữ liệu 16 video / 1.175 ảnh, chia theo video | Bảng 4.4 + `fig4_3_labels` |
| 5 | Mặt nạ ROI và bù rung camera | Bảng 4.3 |
| 6 | Thiết kế thí nghiệm, giao thức đánh giá | Bảng 4.6 |
| 7 | Fine-tune là yếu tố lớn nhất | Bảng 4.7 + 4.8 + `fig4_9` |
| 8 | Phần tăng nằm ở cảnh tối và đông | Bảng 4.9 + `fig4_4` |
| 9 | So với họ R-CNN và RF-DETR | Bảng 4.15 |
| 10 | Tổng quát hóa sang bối cảnh mới | Bảng 4.19 + `fig4_6` |
| 11 | Phân tích lỗi | Bảng 4.22 + `fig4_5` |
| 12 | Bộ đếm qua vạch: 4 điều kiện | `fig5_2` |
| 13 | Giao diện (slide ảnh lớn) | `gui_frame`, `gui_counts` |
| 14 | Sai số đếm và ảnh hưởng của vị trí vạch | Bảng 4.24 + 4.25 |
| 15 | Hiệu năng xử lý | Bảng 4.26 + 4.27 |
| 16 | Lưu lượng thực tế tại cổng | Bảng 4.28 |
| 17 | Kết luận | — |
| 18 | Hạn chế và hướng phát triển | — |

Bốn slide dự phòng (sau trang cảm ơn, đã tắt số trang): ngưỡng conf theo kiến trúc;
YOLOv8s so với YOLO26s; vì sao R-CNN/Fast R-CNN kém; bảng trả lời câu hỏi giảng viên.

## Cắt xuống 10 phút

Bỏ slide **5, 8, 10, 11, 16** (giữ 13 slide). Phần kiến trúc so sánh và phân tích lỗi
chuyển hết sang slide dự phòng.

## Tùy chỉnh nhanh

- Đổi màu: `\usepackage[blue, 169]{beamerthemeHUST}` → `[red, 169]`.
- Đổi tỉ lệ 4:3: đổi `aspectratio=169` trong `\documentclass` **và** `169` → `43` trong tùy chọn theme.
- Thêm trang phân mục: `\hustsectionpage{Tên phần}` trước mỗi `\section`.
- Thanh kẻ trên cùng: `\useThinBar` / `\useThickBar`; logo góc dưới:
  `\useStyleFull`, `\useStyleLogoOnly`, `\useStyleHustFull`, `\useStyleHustOnly`.

## Lưu ý về chiều cao slide

Nền của theme có vạch chân trang ở khoảng 86% chiều cao, và macro
`\slideContentBotMargin` trong theme **được khai báo nhưng không dùng** — tức là
beamer không tự chặn nội dung tràn xuống phần logo. Vì vậy mọi bảng và hình trong
slide đều được bọc bằng `\fitbox` / `\fitfig` (dựa trên `adjustbox`) với
`max totalheight=0.64--0.66\textheight`. Khi thêm nội dung mới, nên dùng lại hai macro đó.
