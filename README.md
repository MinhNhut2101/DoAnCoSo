# Đồ án cơ sở: Dự báo phản hồi radar Nhà Bè

Repository này chứa bản mã nguồn rút gọn của quy trình xử lý radar Nhà Bè và Himawari-9 trong tháng 08/2025, cùng các kết quả kiểm định và dự báo sau 10 phút.

## Mã nguồn chính

| Tệp | Nhiệm vụ |
|---|---|
| `src/radar_inventory.py` | Kiểm kê tệp radar, thời gian UTC và chế độ quét. |
| `src/radar_cappi.py` | Tạo trường CAPPI DBZH ở độ cao 2.000 m trên lưới 256×256. |
| `src/himawari_processor.py` | Đọc và đưa năm kênh Himawari-9 về cùng lưới radar. |
| `src/stage5_dataset_build.py` | Đóng gói mẫu radar--vệ tinh theo từng mốc của tháng. |
| `src/stage6_quality_control.py` | Kiểm tra metadata, tọa độ, mặt nạ và độ phủ DBZH. |
| `src/stage7_ridge_nowcast.py` | Tạo cặp dự báo 10 phút và đánh giá Ridge. |
| `src/unet_10min_model.py` | Định nghĩa kiến trúc Small U-Net. |
| `src/unet_10min_prepare.py` | Tạo cặp dữ liệu, chuẩn hóa và chia tập cho U-Net. |
| `src/unet_10min_train.py` | Huấn luyện hai biến thể Radar-only và Radar + Himawari. |
| `src/unet_10min_eval.py` | Tính RMSE, MAE, CSI, bootstrap và xuất hình đánh giá. |

Các tệp cấu hình chính nằm trong `config/`. `requirements.txt` ghi các thư viện Python cần thiết. Bản công bố này tập trung vào các module chính và kết quả cuối, không bao gồm dữ liệu radar gốc, dữ liệu Himawari tải về, checkpoint hoặc toàn bộ module phụ trợ nội bộ.

## Dữ liệu và cấu hình

- Radar Nhà Bè, nhiệm vụ CD2, trường `DBZH`, đơn vị dBZ.
- CAPPI 2.000 m MSL, lưới 256×256, bước 1 km, phép chiếu AEQD WGS84.
- Himawari-9 gồm các kênh B08, B13, B14, B15 và B16, đơn vị K.
- Thời gian dự báo là 10 phút, với dung sai hạn dự báo ±10 giây.
- Tập được chia theo ngày UTC để tránh rò rỉ giữa train, validation và test.

## Kết quả công bố

Các tệp trong `outputs/` là những kết quả cần thiết được chọn lọc:

- `outputs/rework_stage6/summary.json` và `filter_scenarios.csv` tổng hợp kiểm định 4.387 mẫu trên 31 ngày.
- `outputs/rework_stage7/summary.json` và `test_metrics.csv` ghi kết quả Ridge.
- `outputs/unet_10min_202508/` chứa chỉ số bản một khung.
- `outputs/unet_10min_202508_seq3/` chứa chỉ số bản ba khung.
- `outputs/unet_10min_report_figures/` chứa các hình so sánh chính.
- `outputs/unet_10min_202508_seq3/figures/forecast_examples.png` minh họa bản đồ dự báo và sai số không gian.

Trên 544 cặp test chung, kết quả U-Net là:

| Phương pháp | RMSE (dBZ) | MAE (dBZ) |
|---|---:|---:|
| Persistence | 8,764 | 6,036 |
| U-Net ba khung, Radar-only | 6,150 | 4,408 |
| U-Net ba khung, Radar + Himawari-9 | **6,078** | **4,323** |

Kết quả chỉ thuộc tháng 08/2025, tập test gồm năm ngày cuối tháng và mỗi biến thể U-Net mới chạy một seed `202508`.

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Các tệp kết quả đã được tạo sẵn trong repository. Không cần tải lại dữ liệu gốc để xem các bảng và hình đánh giá.
