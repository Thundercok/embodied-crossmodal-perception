# Meeting Playbook — ECP v0.2 (Chuẩn bị Họp & Nộp Đơn 31/12/2026)

## 1. Elevator Pitch (20 giây)
- **Vấn đề:** App hỗ trợ người khuyết tật ghép SDK thuần túy bị 3 lỗi chí mạng khi đeo trước ngực đi đường: **kêu lặp liên tục** vào vật đứng yên, **mù trước bậc thang đi xuống**, và **đọc chữ rác** khi rung bước chân.
- **Giải pháp ECP v0.2:** Không chỉ ghép model, chúng tôi xây **3 tầng kỹ thuật lõi**: (1) **Hành lang 3D RANSAC + Gait Blur Gate**, (2) **Kalman Belief + VoI Channel Scheduler** chỉ ngắt lời khi xác suất va chạm thật sự cao, và (3) **Hộp đen 0-pixel** bảo vệ tuyệt đối quyền riêng tư.

---

## 2. Bốn Câu Hỏi Phản Biện Dễ Bị Hỏi Nhất

1. **"Đề bài là Android Kotlin/CameraX/LiteRT, sao hiện tại chạy Python/FastAPI trên Mac?"**
   - `ecp/` là **Reference Engine 0-dependency** để khóa chuẩn toán học & chạy test đối chứng trước khi port 1-1 sang Kotlin (`android/`).
   - `server/studio.py` chính là **FastAPI Backend của Đợt 2** kết hợp testbed xuất bảng số liệu **Offline vs Cloud** thật nộp đơn 31/12.

2. **"Đeo trước ngực rung lắc làm sao đọc chữ và nhận biết bậc thang xuống?"**
   - `GaitKeyframeSelector` đo độ nét Laplacian + chuyển động toàn cục để **tự từ chối ảnh nhòe** và chỉ bắn OCR tại đỉnh nhịp bước chân.
   - `corridor3d.py` khớp mặt sàn 3D bằng **RANSAC** trên bản đồ độ sâu (`Depth-Anything-V2-Small`) để bắt bậc hụt xuống (`-0.20m`) và chọn hướng đi thoáng nhất (`10h–2h`).

3. **"Làm sao không cướp kênh thính giác của người khiếm thị?"**
   - `KalmanHazardTrack` tách vật đứng yên ($P_{\text{coll}} \approx 2\%$) khỏi vật lao tới; `VoIChannelScheduler` áp dụng **cổng khóa lặp 4.5s** trừ khi khoảng cách rút ngắn đột ngột.

4. **"Xử lý ràng buộc riêng tư (khuôn mặt, ảnh, giọng nói phải đồng ý trước khi lưu) ra sao?"**
   - `PrivacySafeRingBuffer` chặn mọi trường ảnh/audio thô ở tầng kiểu dữ liệu (`PrivacyViolationError`).
   - `FamiliarFaceRegistry` và FastAPI `/api/ask` bắt buộc cờ `has_consent = True` và có nút **Xóa hết 1 chạm**.

---

## 3. Kịch Bản Demo 3 Phút Tại Bàn Họp
1. Mở Studio: `cd ~/github/embodied-crossmodal-perception && .venv/bin/python -m server.studio` (mặc định **tắt tiếng `🔇`** để không cắt ngang cuộc họp).
2. Chọn **`🎬 Mô phỏng đi bộ`** trên thanh trên cùng → cho chạy 1 vòng 16s để ban giám khảo thấy đủ 4 pha: *Nhòe bước đi (tự từ chối)* → *Đứng nét (ANE đọc biển xe buýt)* → *Xe máy lao tới 12h* → *Bậc thang 3D đi xuống*.
3. Chuyển về **`📷 Webcam sống`**:
   - Chọn `Tìm: Chai nước` → giơ chai sang trái/phải xem hướng `10h–2h`.
   - Bấm `📖 Đọc chữ (ANE vi-VT)` trước trang giấy tiếng Việt.
   - Đổi qua `6. Mù & Điếc` → chứng minh đầu ra tự động chuyển sang **100% mã rung (`HAPTIC`)**.
   - Bấm `Dump 0-px JSONL (4s)` → show file log không chứa bất kỳ pixel nào.

---

## 4. Checklist Chốt Trước 23:59 Ngày 31/12/2026
- [ ] Chốt phân công: Solo hay Dev 1 / Dev 2.
- [ ] Dùng bản nháp [`docs/QVIC_2027_APPLICATION_DRAFT.md`](QVIC_2027_APPLICATION_DRAFT.md) + bảng số liệu [`docs/OFFLINE_VS_CLOUD_BENCHMARK.md`](OFFLINE_VS_CLOUD_BENCHMARK.md) để điền form QVIC 2027.
- [ ] Giữ các commit nâng cấp ở local (chưa push public) đến khi nộp xong đơn.
