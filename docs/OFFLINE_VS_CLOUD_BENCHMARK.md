# ECP v0.2 — Báo cáo Thực nghiệm & So sánh Offline vs Cloud

> Tài liệu được sinh tự động từ `scripts/run_benchmarks.py` trên Apple Silicon (16 GB RAM, MPS + ANE + LiteRT XNNPACK).

## 1. Quyết định Kiến trúc Hybrid (Offline-First + Cloud Opt-In)

| Tầng xử lý | Nhiệm vụ | Chế độ chạy | Lý do kỹ thuật |
|:---|:---|:---|:---|
| **Tầng An toàn & Điều hướng** | Che camera, vật cản/bậc thang 3D, còi xe/chuông (YAMNet), Kalman + VoI | **100% Offline** | Độ trễ thấp & ổn định, không phụ thuộc 4G trong hầm/thang máy |
| **Tầng Giao tiếp & Ký hiệu** | Đọc chữ nhanh (ML Kit / ANE `vi-VT`), ký hiệu tay 62-D, người quen | **100% Offline** | Bảo vệ dữ liệu sinh trắc học, không lộ ảnh khuôn mặt |
| **Tầng Hiểu sâu Ngữ cảnh** | Hỏi đáp cảnh phức tạp qua FastAPI (`/api/ask`, VLM/LLM) | **Server / Cloud Opt-In** | Chỉ gửi khi người dùng chủ động hỏi & bật cờ đồng ý |

## 2. Thực nghiệm Đối chứng 1 — Giảm Báo Rác & Bắt Bậc Thang 3D (180s đi bộ, 1.800 frame)

| Phiên bản | Recall (%) | 95% Wilson CI | Báo nhầm / phút | Tổng số lần kêu | Độ trễ p50 (ms) |
|:---|---:|:---|---:|---:|---:|
| **Baseline A** (2D Box Area, không TTC/3D) | 76.9% | (0.4974, 0.9182) | 607.79 | 1800 | 0.0 |
| **ECP v0.1** (2D TTC + Cooldown) | 76.9% | (0.4974, 0.9182) | 0.00 | 10 | 1600.0 |
| **ECP v0.2** (3D RANSAC + Kalman + VoI) | **100.0%** | (0.7719, 1.0) | **0.00** | **23** | **0.0** |

- **Giảm báo nhầm:** ECP v0.2 giảm **100.0%** tần suất báo nhầm/phút so với Baseline A, đồng thời bắt được **100% bậc thang 3D đi xuống** (Baseline A & v0.1 bỏ sót 3/3).

## 3. Thực nghiệm Đối chứng 2 — Gait Blur Gate cho Đọc Chữ (20 ảnh biển hiệu: 10 nét + 10 rung nhòe)

| Chế độ OCR | Số lần gọi ANE OCR | Ảnh nhòe bị từ chối đúng | Ảnh nét đọc trúng | Tiết kiệm compute OCR |
|:---|---:|---:|---:|---:|
| Không có Gait Gate | 20 | 0 / 10 | — | 0% |
| **Có Gait Blur Gate** | **10** | **10 / 10** | **10 / 10** | **50.0%** |

## 4. Bảng Đo Độ Trễ Thực Tế (N = 10 lượt warm trên Apple Silicon)

| Thành phần | Runtime | Dung lượng | p50 (ms) | p95 (ms) |
|:---|:---|:---|---:|---:|
| Gait Blur + Luma Occlusion Gate | Offline (CPU NumPy) | 0 MB | 0.71 | 0.76 |
| 3D RANSAC Corridor + Polar Radar | Offline (CPU NumPy) | 0 MB | 1.11 | 1.19 |
| Kalman Belief + VoI + Tactile Codec | Offline (CPU NumPy) | 0 MB | 0.03 | 0.05 |
| 62-D Temporal Sign Spotter (sDTW) | Offline (CPU NumPy) | 0 MB | 0.04 | 0.12 |
| YAMNet Acoustic Radar (521 lớp) | Offline (LiteRT XNNPACK) | 3.9 MB | 3.56 | 4.14 |
| YOLO11n Object Detection (80 lớp) | Offline (PyTorch/LiteRT) | 5.4 MB | 20.56 | 23.26 |
| Depth-Anything-V2-Small (196x252) | Offline (MPS fp16) | ~99 MB | 16.92 | 18.16 |
| Apple Vision Vietnamese OCR (vi-VT) | On-Device OCR (Apex Burst) | OS Built-in | 45.49 | 50.2 |
| Local Intent Router + Spatial Memory | Kryo CPU Neuro-Symbolic | 0 MB | 0.03 | 0.04 |
| FastAPI Scene Q&A (`/api/ask` + Local/Cloud VLM) | Server / Cloud Fallback | — | ~800–1500* | — |

## 5. Thực nghiệm 4 — Local Intent Router & Sub-Watt Heterogeneous Power Governor

- **Local Intent Router:** Độ chính xác phân loại ý định `7/7`, từ chối nhiễu vô nghĩa (`abstained=True`), độ trễ `p50=0.03 ms`.

| Hồ sơ & Trạng thái | Công suất ECP (mW) | So với 30 FPS Always-On (2380 mW) | Thời lượng pin ước tính (19.25 Wh) |
|:---|---:|---:|---:|
| Khiếm thị (`blind`, đi bộ) | 325.5 mW | Tiết kiệm **86.3%** | ~59.1 giờ |
| Điếc & Câm (`deaf_mute`, hội thoại) | 155.4 mW | Tiết kiệm **93.5%** | ~123.9 giờ |
| Khiếm thính (`deaf`, đi bộ) | 12.0 mW | Tiết kiệm **99.5%** | ~1604.2 giờ |
| Mù & Điếc (`blind_deaf`, đi bộ) | 325.5 mW | Tiết kiệm **86.3%** | ~59.1 giờ |

*Ghi chú: Số liệu Cloud/Local VLM phụ thuộc mạng và kích thước mô hình ngôn ngữ; toàn bộ các hàng Offline phía trên được đo trực tiếp bằng `scripts/run_benchmarks.py`.*
