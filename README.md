# Phân loại Intent & Emotion cho Hệ thống CSKH

Dự án sử dụng mô hình kép:
1. **Keyword-based**: (`classify_data.py`) Dùng để gán nhãn tự động cho dữ liệu huấn luyện.
2. **PhoBERT Model**: (`train/model.py`) Mô hình Deep Learning được huấn luyện từ dữ liệu trên để xử lý các trường hợp khó.

## Danh sách Labels

### 1. Emotion (Cảm xúc) - 3 loại
| Label | Mô tả |
| --- | --- |
| `tich_cuc` | Khách hàng hài lòng, khen ngợi, vui vẻ (VD: "ngon quá", "cảm ơn shop") |
| `tieu_cuc` | Khách hàng chê, phàn nàn, giận dữ (VD: "dở tệ", "giao chậm", "k hài lòng") |
| `trung_lap` | Khách hàng hỏi thông tin bình thường, không bộc lộ cảm xúc rõ rệt |

### 2. Intent (Ý định) - 11 loại
| Label | Mô tả |
| --- | --- |
| `chao_hoi_chung` | Chào hỏi, cảm ơn, tạm biệt xã giao |
| `dat_ban` | Đặt bàn trước, hỏi chỗ ngồi |
| `dat_mon_an` | Gọi món, đặt ship mang về |
| `yeu_cau_mon_an` | Customize món (ít đường, không hành, thêm sốt...) |
| `phan_hoi_tich_cuc` | Feedback khen ngợi sản phẩm/dịch vụ |
| `phan_hoi_tieu_cuc` | Feedback chê bai, khiếu nại, báo lỗi |
| `thong_tin_quan` | Hỏi địa chỉ, giờ mở cửa, wifi, chỗ gửi xe |
| `thong_tin_dich_vu` | Hỏi ship, phí giao hàng, trang trí tiệc |
| `thong_tin_phuong_thuc_thanh_toan` | Hỏi về thanh toán (CK, tiền mặt, thẻ), xin stk |
| `thong_tin_mon_an` | Hỏi giá, menu, thành phần món ăn |
| `khac` | Các câu hỏi không thuộc các nhóm trên |

## Hướng dẫn chạy
1. **Tạo dữ liệu & Gán nhãn**:
   ```bash
   python classify_data.py
   ```
   *(Tự động đọc data từ `kaggle/*.csv` và `example/*.json`, xuất ra `classified_output/data_classified.json`)*

2. **Test Model (khi đã có file model)**:
   ```bash
   python test_model.py
   ```