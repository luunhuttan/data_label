# data_label

Dự án gán nhãn dữ liệu cho chatbot đặt món ăn.

## Danh sách Labels

### Emotion Labels (3 loại)

| ID | Tên | Mô tả | Ví dụ |
| --- | --- | --- | --- |
| `positive` | Tích cực | Hài lòng, vui vẻ, biết ơn, hào hứng, khen ngợi | "Cảm ơn bạn nhiều!", "Món này ngon quá!" |
| `negative` | Tiêu cực | Tức giận, bực bội, thất vọng, phàn nàn, lo lắng | "Sao giao trễ vậy?", "Tôi rất thất vọng" |
| `neutral` | Trung tính | Hỏi thông tin, không bộc lộ cảm xúc rõ ràng | "Giá món này bao nhiêu?", "Cho tôi 2 phần cơm" |

### Intent Labels (4 loại)

| ID | Tên | Mô tả | Ví dụ |
| --- | --- | --- | --- |
| `general` | Giao tiếp chung | Chào hỏi, cảm ơn, tạm biệt, trò chuyện xã giao | "Xin chào", "Cảm ơn bạn", "Tạm biệt nhé" |
| `inquiry` | Hỏi thông tin | Hỏi về món ăn, giá cả, cửa hàng, tài khoản, chính sách | "Món này bao nhiêu?", "Mấy giờ đóng cửa?" |
| `order` | Đặt hàng & Thanh toán | Tạo/sửa/hủy đơn, theo dõi giao hàng, thanh toán, hóa đơn | "Cho tôi 2 phần cơm", "Đơn của tôi tới đâu rồi?" |
| `complaint` | Khiếu nại & Phản hồi | Phàn nàn, góp ý, yêu cầu hỗ trợ, các vấn đề khác | "Món này nguội quá", "Cho tôi gặp quản lý" |

## Cấu trúc thư mục

```
data_label/
├── labels/
│   ├── emotion/
│   │   └── emotion_labels.json
│   └── intent/
│       └── intent_labels.json
├── kaggle/
│   ├── train_data.csv
│   ├── val_data.csv
│   └── test_data.csv
├── example/
│   └── *.json
└── data_sales/
```

## Ghi chú

- **Version**: 2.0
- **Ngôn ngữ**: Tiếng Việt
- **Tổng số labels**: 7 (3 emotion + 4 intent)