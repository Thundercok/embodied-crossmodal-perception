# Hồ sơ Đăng ký QVIC 2027 (Qualcomm Vietnam Innovation Challenge) — Bản Nháp Nộp Trước 31/12/2026

> **Tên hệ thống:** Embodied Cross-Modal Perception (ECP) — Trợ lý Nhận thức Đa phương thức Đeo Ngực Rảnh Tay trên Snapdragon Edge NPU cho 6 Nhóm Khuyết tật.

---

## 1. Định vị Cốt lõi: 100% Local-First Edge AI System
Thay vì đẩy luồng video lên Cloud (vi phạm độ trễ an toàn đi đường, liệt khi mất sóng hầm/thang máy, lộ ảnh khuôn mặt người đi đường và tốn chi phí API/tháng), **ECP đặt toàn bộ 95–100% trí tuệ nhân tạo chạy trực tiếp trên thiết bị (On-Device)** với **\$0 chi phí server/người dùng/tháng**. Máy chủ FastAPI chỉ đóng vai trò fallback tùy chọn khi người dùng chủ động hỏi bối cảnh phức tạp và bật cờ đồng ý.

---

## 2. Kiến trúc Phần cứng Không đồng nhất trên Snapdragon (Heterogeneous Compute Mapping)

| Thành phần AI | Đơn vị tính toán đích (Snapdragon) | Vai trò trong hệ thống |
|:---|:---|:---|
| **YAMNet Acoustic Radar (521 lớp)** | **Low-Power Audio DSP** | Nghe liên tục 24/7 phát hiện còi xe, còi ưu tiên, chuông cửa, tiếng gọi + dạy âm thanh cá nhân trong 3s |
| **Gait Blur + Luma Occlusion Gate** | **Kryo CPU SIMD** | Phát hiện camera bị áo che và chỉ mở khóa OCR/VLM tại đỉnh nhịp bước chân ít rung nhất |
| **YOLO11n INT8 + Depth-Anything-V2-Small** | **Hexagon HTP NPU (LiteRT QNN / AI Hub)** | Phát hiện 80 lớp vật cản + dựng hành lang sàn 3D RANSAC tìm bậc thang đi xuống & hướng thoáng `10h–2h` |
| **MediaPipe 21-Joint + 478-pt Face** | **Hexagon HTP / GPU Delegate** | Nhận diện ký hiệu tay 62-D liên tục + người quen có cổng đồng ý (opt-in) |
| **Intent Router + Spatial Memory + VoI** | **Kryo CPU Neuro-Symbolic (<1 ms)** | Hiểu khẩu lệnh tiếng Việt offline, nhớ vị trí đồ vật trong 8s, điều phối TTS / Phụ đề / Mã rung BLE |

---

## 3. Bốn Điểm Mới Kỹ Thuật Có Tiềm Năng Đăng Ký Sáng Chế / Giải Pháp Hữu Ích (IP Claims)
1. **Gait-Phase Synchronized NPU Duty-Cycling & Selective Blur Abstention (`ecp/vision/gait_keyframe.py`, `ecp/local_ai/power_governor.py`):** Điều tiết tần số NPU theo trạng thái di chuyển và chỉ kích hoạt OCR tại điểm dừng lắc ngực, tiết kiệm **>74%–98% công suất** so với chạy 30 FPS liên tục và triệt tiêu đọc chữ rác.
2. **Chest-Height Self-Calibrating Monocular 3D Floor-Plane & Drop-Off Detection (`ecp/vision/corridor3d.py`):** Tự hiệu chuẩn bản đồ độ sâu tương đối về mét thực từ chiều cao đeo ngực chuẩn (`1.18m`) bằng RANSAC mặt sàn, bắt được bậc thang đi xuống và vật lạ ngoài tập lớp YOLO.
3. **Kalman-Belief & Value-of-Information Cross-Modal Arbitration (`ecp/arbitration/kalman_belief.py`, `voi_scheduler.py`):** Lượng hóa xác suất va chạm $P(\text{TTC} \le 2.5\text{s})$ và chi phí chiếm kênh thính giác để giảm **100% báo nhầm** vật đứng yên, đồng thời định tuyến an toàn tuyệt đối cho cả 6 hồ sơ (ví dụ `blind_deaf` chỉ ra mã rung có cấu trúc).
4. **Hallucination-Verified Egocentric Spatial Memory & Sub-Millisecond Intent Routing (`ecp/local_ai/`):** Bộ định tuyến ý định tiếng Việt `<1 ms` kèm trí nhớ không gian 8 giây và bộ kiểm chứng số học chống bịa đặt thông số khoảng cách/hướng giờ.

---

## 4. Tóm tắt Số liệu Đối chứng & Góc xoay 2 Cuộc thi Tiếp theo
- **Số liệu thực nghiệm:** Xem đầy đủ tại [`docs/OFFLINE_VS_CLOUD_BENCHMARK.md`](OFFLINE_VS_CLOUD_BENCHMARK.md) (`100%` Recall hành lang 3D, `0.00` báo nhầm/phút, `10/10` chặn ảnh nhòe OCR).
- **Startup Challenge 2027 (28/02):** Nhấn mạnh **Unit Economics** (\$0 server/người dùng/tháng nhờ Local AI NPU).
- **Greenova Challenge 2027 (01/03):** Nhấn mạnh **ESG & Tiếp cận bình đẳng** (tái sử dụng smartphone phổ thông + dây đeo ngực thay kính chuyên dụng 3.000 USD).
