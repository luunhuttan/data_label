Nội dung đề tài xây dựng hệ thống chăm sóc khách hàng thông minh dựa trên thấu cảm ý định, cảm xúc khách hàng.

Công việc chính:

Router (Classify + Sentiment Analyst)

Context-Aware Intent & Sentiment Extraction Module, dùng các model pretrained như PhoBERT, RoBERT để tiến hành phân loại và NER (trích xuất thực thể)

Output:

Output sẽ được dùng cho việc truy vấn và tài phản hồi trong hệ thống RAG.

Hybrid RAG :

Kết hợp giữa Tìm kiếm thống tin, dữ liệu khách hàng trong SQL và dữ liệu món ăn, nhà hàng, dịch vụ, chính sách,... trong Vector Database

Sau đó tổng hợp thành context đưa vào LLM

Áp dụng Self-Correcting RAG: Nếu SQL query lỗi hoặc Vector search ra kết quả có độ tương đồng thấp, hệ thống tự động hỏi lại khách hàng để làm rõ thông tin thay vì ảo giác.

Fine-tuning model:

Sử dụng model đã fine-tuning trên tập dữ liệu chăm sóc khách hàng thực tế trước đó

Fine-tuning lại model đó với tập data mới có cấu trúc mới theo đề tài

Cần xây dựng tập dữ liệu gồm cặp (Input Prompt, Desired Response).

Input Prompt: Bao gồm cả JSON phân tích cảm xúc + Dữ liệu RAG + Câu hỏi khách.

Output: Câu trả lời mẫu mực của một nhân viên CSKH 5 sao (có thấu cảm, có xin lỗi, có giải pháp).

Nghiên cứu prompt cho hệ thống RAG.
