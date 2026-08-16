# BÀI TẬP 2: PHÂN TÍCH CƠ CHẾ TOKENIZATION VÀ QUẢN LÝ CONTEXT WINDOW TRONG LLM

---

## 1. CƠ CHẾ TOKENIZATION VÀ ĐẶC THÙ XỬ LÝ TIẾNG VIỆT

### 1.1. Cơ chế Tokenization là gì?
Tokenization là quá trình phân tách một văn bản thô (raw text) thành các đơn vị nhỏ hơn gọi là **Tokens** (có thể là từ, từ con/subwords, ký tự hoặc chuỗi bytes), sau đó ánh xạ các tokens này thành các chỉ số chuỗi số (Token IDs) để mô hình ngôn ngữ lớn (LLM) có thể xử lý dưới dạng toán học.

Quy trình xử lý dòng dữ liệu văn bản trong LLM:
`Văn bản thô (Text)` -> `Tokenizer` -> `Chuỗi Token IDs` -> `Embedding Layer` -> `Transformer Layers` -> `Output Tokens` -> `Detokenizer` -> `Văn bản kết quả`

Các thuật toán Tokenization phổ biến hiện nay bao gồm:
* **BPE (Byte Pair Encoding):** Sử dụng trong các mô hình GPT, Llama, Qwen.
* **WordPiece:** Sử dụng trong BERT.
* **Unigram / SentencePiece:** Sử dụng trong T5, ALBERT.

---

### 1.2. Vì sao Tiếng Việt tiêu tốn nhiều Token hơn Tiếng Anh?

Mặc dù cùng một đoạn văn bản có dung lượng thông tin tương đương, Tiếng Việt thường tiêu tốn số lượng Token gấp **1.5 đến 2 lần** so với Tiếng Anh. Nguyên nhân xuất phát từ 3 yếu tố kỹ thuật chính:

#### 1. Sự lệch thể loại dữ liệu huấn luyện (Training Corpus Bias)
Các bộ Tokenizer phổ biến (như Tiktoken của OpenAI, Tokenizer của Llama hay Qwen) được huấn luyện chủ yếu trên tập dữ liệu đa số là Tiếng Anh (>80-90%).
* Các từ Tiếng Anh phổ biến (ví dụ: `internationalization`, `development`, `architecture`) xuất hiện với tần suất cao nên được lưu trực tiếp thành 1 token duy nhất trong Từ điển (Vocabulary) của Tokenizer.
* Tiếng Việt chiếm tỷ trọng nhỏ trong dữ liệu huấn luyện, khiến từ điển Tokenizer chứa rất ít cụm từ hoặc từ đơn Tiếng Việt hoàn chỉnh.

#### 2. Cấu trúc từ vựng và Dấu thanh trong Tiếng Việt
Tiếng Việt là ngôn ngữ đơn lập, các từ ghép được phân tách bằng khoảng trắng (ví dụ: `học sinh`, `công nghệ thông tin`, `kiến trúc`). 
Đặc biệt, Tiếng Việt sử dụng hệ thống dấu phụ và dấu thanh đa dạng (`á`, `à`, `ả`, `ã`, `ạ`, `ô`, `ơ`, `ư`, `đ`...).

#### 3. Mã hóa UTF-8 Multi-byte và Tách Subword (Byte-level BPE Fallback)
Khi Tokenizer gặp một từ Tiếng Việt có dấu không nằm trong từ điển:
* Thuật toán Byte-level BPE bắt buộc phải xé nhỏ từ đó thành các nguyên âm/ký tự gốc kết hợp với các byte biểu diễn dấu thanh trong bảng mã UTF-8.
* **Ví dụ so sánh:**
  * Tiếng Anh: Từ `technical` -> **1 Token** (`technical`).
  * Tiếng Việt: Từ `kỹ thuật` -> Bị phân tách thành **3 đến 4 Tokens** (`k`, `ỹ`, ` th`, `uật`).
  * Đoạn văn 8,000 từ Tiếng Anh tương đương ~10,000 tokens, nhưng 8,000 từ Tiếng Việt chứa nhiều dấu thanh sẽ nở ra thành ~12,000 tokens.

---

## 2. HIỆN TƯỢNG TRÀN CONTEXT WINDOW VÀ HẬU QUẢ

### 2.1. Khái niệm Context Window
Context Window (Cửa sổ ngữ cảnh) là giới hạn tổng số token tối đa mà một mô hình LLM có thể tiếp nhận và xử lý đồng thời trong một lượt tương tác (request/response). 

Tổng số token trong một Context Window bao gồm:
`Tổng Token` = `System Prompt Tokens` + `Input Document Tokens` + `User Prompt Tokens` + `Output Generated Tokens`

---

### 2.2. Phân tích bài toán thực tế
* **Kích thước Context Window mặc định của Qwen2.5-Coder:7B trên Ollama:** `8,192 tokens`.
* **Dung lượng Input Request của học viên:** ~12,000 tokens (chưa tính Prompt và số token phản hồi đầu ra).
* **Độ chênh lệch:** Vượt quá giới hạn cho phép **> 3,808 tokens**.

---

### 2.3. Hiện tượng xảy ra và Hậu quả đối với hệ thống

Khi gửi request 12,000 tokens vào mô hình có Context Window 8,192 tokens, các hiện tượng sau sẽ xảy ra:

#### 1. Hiện tượng Cắt gọt ngữ cảnh (Context Truncation / Head Clipping)
Ollama và cơ chế quản lý bộ nhớ underlying (llama.cpp) sẽ tự động cắt bỏ phần dư thừa của văn bản đầu vào để vừa vặn với kích thước 8,192 tokens. Thông thường, hệ thống sẽ cắt bỏ phần đầu văn bản (Head Clipping) hoặc cắt bớt phần giữa/cuối.

#### 2. Hậu quả về chất lượng bản tóm tắt
* **Mất mát thông tin nghiêm trọng:** Hơn 33% nội dung tài liệu bị loại bỏ hoàn toàn trước khi đưa vào các tầng Attention của Transformer.
* **Suy giảm độ chính xác và Ảo giác (Hallucination):** Mô hình không thể tổng hợp được các ý chính nằm ở phần văn bản bị cắt bỏ. Bản tóm tắt tạo ra sẽ bị phiến diện, thiếu logic hoặc tự suy đoán nội dung không có trong tài liệu.
* **Lỗi cắt đứt kết quả đầu ra (Truncated Output):** Do số token đầu vào đã chiếm trọn toàn bộ 8,192 tokens của Context Window, mô hình không còn không gian (Token Budget) để sinh ra văn bản phản hồi, dẫn đến câu trả lời bị dừng đột ngột giữa chừng hoặc trả về lỗi hết bộ nhớ.

---

## 3. GIẢI PHÁP KỸ THUẬT KHẮC PHỤC GIỚI HẠN CONTEXT WINDOW

Để giải quyết bài toán tóm tắt tài liệu 12,000 tokens trên hệ thống local mà vẫn đảm bảo độ chính xác, có 2 giải pháp kỹ thuật chính như sau:

---

### Giải pháp 1: Áp dụng Kiến trúc Chia nhỏ và Tóm tắt (Chunking & MapReduce)

#### Cơ chế hoạt động:
Thay vì gửi toàn bộ 12,000 tokens trong 1 request duy nhất, ứng dụng sẽ chia nhỏ tài liệu thành các phần nhỏ (Chunks) và thực hiện tóm tắt theo 2 bước:

1. **Giai đoạn Map (Tóm tắt từng phần):**
   * Chia tài liệu 12,000 tokens thành 4 Chunks, mỗi Chunk khoảng 3,000 tokens (kèm 200 tokens đệm trùng lặp/overlap giữa các chunk để giữ ngữ cảnh liền mạch).
   * Gửi từng Chunk kèm Prompt: *"Tóm tắt các ý chính của đoạn văn bản kỹ thuật sau: [Nội dung Chunk N]"*.
   * Mỗi request chỉ tiêu tốn ~3,200 tokens, nằm an toàn trong giới hạn 8,192 tokens.
2. **Giai đoạn Reduce (Tổng hợp bản tóm tắt cuối cùng):**
   * Thu thập 4 bản tóm tắt con từ giai đoạn Map (tổng dung lượng lúc này chỉ còn khoảng 1,500 tokens).
   * Gửi 4 bản tóm tắt con này vào LLM với Prompt: *"Dựa vào các tóm tắt thành phần dưới đây, hãy tổng hợp thành một bản tóm tắt kỹ thuật hoàn chỉnh và logic: [Danh sách 4 tóm tắt con]"*.

#### Minh họa sơ đồ xử lý:
```
[Tài liệu 12,000 Tokens]
       │
       ├──► Chunk 1 (3,000t) ──► LLM ──► Tóm tắt 1 (400t) ──┐
       ├──► Chunk 2 (3,000t) ──► LLM ──► Tóm tắt 2 (400t) ──┼──► LLM (Reduce) ──► [Bản tóm tắt hoàn chỉnh]
       ├──► Chunk 3 (3,000t) ──► LLM ──► Tóm tắt 3 (400t) ──┤
       └──► Chunk 4 (3,000t) ──► LLM ──► Tóm tắt 4 (400t) ──┘
```

#### Ưu và Nhược điểm:
* **Ưu điểm:** Không đòi hỏi nâng cấp phần cứng/VRAM của máy tính; xử lý được tài liệu có độ dài vô hạn.
* **Nhược điểm:** Tăng số lượng request gọi đến LLM (4 Map + 1 Reduce = 5 requests), thời gian xử lý lâu hơn.

---

### Giải pháp 2: Cấu hình tăng Context Window (`num_ctx`) trong Ollama

#### Cơ chế hoạt động:
Mô hình Qwen2.5-Coder:7B được thiết kế nguyên bản hỗ trợ Context Window lên đến 32,768 tokens (hoặc 128,000 tokens tùy biến thể). Giới hạn 8,192 chỉ là tham số mặc định của Ollama nhằm tiết kiệm tài nguyên bộ nhớ RAM/VRAM. Chúng ta có thể nâng tham số `num_ctx` lên `16,384` hoặc `32,768` tokens.

#### Cách thức triển khai:

##### Cách 2.1: Tạo Modelfile tùy chỉnh trong Ollama
1. Tạo một file tên là `Modelfile` với nội dung:
```dockerfile
FROM qwen2.5-coder:7b

# Nâng context window lên 16,384 tokens
PARAMETER num_ctx 16384

# Cấu hình nhiệt độ sinh văn bản tối ưu cho tóm tắt
PARAMETER temperature 0.3
```

2. Chạy lệnh tạo mô hình mới từ Modelfile:
```bash
ollama create qwen2.5-coder-16k -f Modelfile
```

3. Sử dụng mô hình `qwen2.5-coder-16k` cho ứng dụng Chatbot.

##### Cách 2.2: Cấu hình trực tiếp qua Spring AI / API Request
Nếu tích hợp qua Spring AI, thêm cấu hình vào file `application.properties`:
```properties
spring.ai.ollama.chat.options.num-ctx=16384
spring.ai.ollama.chat.options.temperature=0.3
```

#### Yêu cầu phần cứng và VRAM:
* Tăng `num_ctx` từ 8,192 lên 16,384 tokens sẽ khiến bộ nhớ KV Cache (Key-Value Cache) tăng gấp đôi.
* **Đánh giá tài nguyên:** Cần máy tính có Card đồ họa GPU từ 12GB - 16GB VRAM (hoặc 24GB+ RAM hệ thống nếu chạy hoàn toàn bằng CPU/RAM) để tránh lỗi Out Of Memory (OOM).

---

## 4. BẢNG SO SÁNH CÁC GIẢI PHÁP KỸ THUẬT

| Tiêu chí | Giải pháp 1: Chunking & MapReduce | Giải pháp 2: Tăng num_ctx trong Ollama |
| :--- | :--- | :--- |
| **Cơ chế chính** | Phân rã văn bản ở tầng ứng dụng (Software Layer) | Mở rộng bộ nhớ ở tầng hạ tầng/mô hình (Infra Layer) |
| **Yêu cầu VRAM / RAM** | Không tăng (Giữ nguyên mức tiêu thụ mặc định) | Tăng gấp 2 - 3 lần do chi phí lưu trữ KV Cache |
| **Tốc độ xử lý** | Chậm hơn (Phải chạy nhiều request nối tiếp) | Nhanh hơn (Xử lý 1 request duy nhất) |
| **Mức độ đầy đủ thông tin** | Cao (Tóm tắt chi tiết từng phần trước khi gộp) | Cao (Mô hình nhìn thấy toàn bộ tài liệu cùng lúc) |
| **Khả năng mở rộng** | Không giới hạn độ dài văn bản | Bị giới hạn bởi dung lượng phần cứng phần mềm |

---

## 5. KẾT LUẬN VÀ ĐỀ XUẤT NGHỆ THUẬT TRẢI NGHIỆM

* Đối với môi trường phần cứng hạn chế (máy laptop lập trình viên thông thường): **Giải pháp 1 (Chunking & MapReduce)** là lựa chọn tối ưu, đảm bảo ứng dụng chạy ổn định không bị trần VRAM.
* Đối với máy chủ hoặc máy trạm có VRAM lớn (>= 16GB VRAM): **Giải pháp 2 (Cấu hình `num_ctx = 16384`)** mang lại hiệu năng cao nhất, phản hồi nhanh chóng và trải nghiệm người dùng mượt mà nhất.