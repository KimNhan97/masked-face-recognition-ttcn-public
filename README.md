# Đối sánh khuôn mặt trên ảnh và video ngoại tuyến

Nguyên mẫu đánh giá các mô hình nhận diện trên cặp ảnh và đối sánh vùng mặt với thư mục ảnh mẫu do người dùng cung cấp hợp pháp.

## Cài đặt trên Windows x64

Chạy PowerShell ở thư mục cha với Git và CPython 3.12 x64. Dùng thư mục mới để tránh ghi đè dữ liệu của lần chạy trước.

```powershell
git clone --recurse-submodules https://github.com/KimNhan97/masked-face-recognition-ttcn-public.git
cd masked-face-recognition-ttcn-public
git submodule status
py -3.12 -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python benchmark.py --identity-disjoint-only
python audit_cv.py
```

Nếu đã clone thiếu submodule, chạy `git submodule update --init --recursive`. Thư viện face-recognition-models 0.3.0 cần pkg_resources nên phải giữ setuptools 80.9.0 trong venv. Cảnh báo ngừng hỗ trợ API này có thể xuất hiện. Máy khác chưa có wheel dlib phù hợp có thể cần CMake và MSVC Build Tools để biên dịch. Các phiên bản trực tiếp trong requirements.txt dùng cho test và tái tính. Phiên bản đo gốc được lưu riêng.

## Bốn mức kiểm chứng

1. **Kiểm thử đơn vị** dùng dữ liệu nhỏ hoặc mô phỏng, không mở camera.
2. **Tái tính từ điểm có sẵn** dùng mười tệp `ketqua/benchmark/predictions_*.csv`. Lệnh với --identity-disjoint-only tái tạo benchmark_identity_disjoint.csv và fold_overlap_audit.csv theo giao thức gốc. Chạy thêm audit_cv.py để tính lại từ cột score, bỏ qua y_pred và fold_threshold. Kết quả trong runs/audit gồm audit_metrics.csv và audit_folds.csv. Bản tham chiếu nằm trong ketqua/benchmark.
3. **Suy luận lại từ ảnh** cần các tệp bên dưới. Chạy `python benchmark.py` trong bản sao riêng. Lệnh thay các CSV benchmark, dự đoán và environment_info.json. Sau đó chạy `python audit_cv.py --datasets datasets` để đối chiếu thứ tự cặp, trạng thái khẩu trang và tính lại nhóm tệp trùng SHA-256 từ ảnh. Không có ảnh thì chỉ dùng content_groups.json đã lưu. Biểu đồ lưu trong Git là ảnh tĩnh của lần đo gốc.

## Tệp ngoài Git

Đường dẫn tính từ gốc dự án. Chỉ nạp trọng số tin cậy, kiểm tra điều kiện sử dụng từng tài nguyên. Mã nguồn submodule và dữ liệu có thể có điều kiện sử dụng khác nhau.

| Tệp | Nguồn | SHA-256 của tệp đã dùng |
|---|---|---|
| yolov11n-face.pt | [akanametov/yolo-face 1.0.0](https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt) | 9420a9d4933940d2202f511d45df1750e3c1546dd9efc7a3985caae3bbbf7ed2 |
| masked-face-recognition-kd/weights/MaskInvHG_backbone.pth | [Kho trọng số MaskInv](https://drive.google.com/drive/folders/1HMpNlECooNJ3d-on8KGTBEuxUjWnrT1I) | 98b9d24341b25c954408da7a2038fec51491284215c69c2a88f689ce5ca5c8e1 |
| ElasticFace/weights/ElasticFaceArcAug_backbone.pth | [Cùng kho MaskInv](https://drive.google.com/drive/folders/1HMpNlECooNJ3d-on8KGTBEuxUjWnrT1I), kiến trúc từ ElasticFace | 096075e947b3aab1f36d90741082496e459234e9b52adfd549136b32dc1f6eca |
| FocusFace/weights/focus_face_w_pretrained.mdl | [NetoPedro/FocusFace](https://huggingface.co/netopedro/FocusFace/tree/main) | b19116001b36fc2cec423eadda18aa3f0aa5d1dc55eeb52e9e8bb17f3e4e9e7b |

- [MFR2](https://github.com/aqeelanwar/MaskTheFace) dùng datasets/mfr2/mfr2/ chứa mfr2_labels.txt, pairs.txt và các thư mục danh tính. Có 269 tệp ảnh, 266 tệp có mặt trong cặp.
- [RMFRD](https://github.com/X-zhangyang/Real-World-Masked-Face-Dataset) là nguồn của tập con riêng datasets/rmfrd_eval/ gồm manifest.csv, pairs.csv và images/ID/masked hoặc images/ID/unmasked. Có 759 đường dẫn, 662 tham gia cặp. Tải kho gốc chưa đủ tái tạo đúng tập con. Cần đúng ánh xạ ảnh và thứ tự cặp. Không có chương trình tạo tập con trong kho này.
- SRT chỉ được khảo sát lý thuyết. Kho con có EUM nhưng thiếu backbone MXNet tương ứng trong lần kiểm tra. ElasticFace-Arc là đối chứng độc lập.

## Đọc số liệu

Pair10 chia tuần tự 10 phần theo dòng. Có trùng người, ảnh và cặp giữa hiệu chỉnh và đánh giá. Strict5 chia danh tính đã sắp xếp với seed 42. Chỉ dùng cặp có cả hai đầu cùng phía trong từng fold. Không dùng cặp nối nhóm làm mẫu thử. Cặp đó vẫn có thể hiệu chỉnh ở fold khác. Hai giao thức giữ nguyên danh sách gốc để đối chiếu.

Clean5 giữ cách chia người, lấy lần xuất hiện đầu tiên của mỗi cặp không phân thứ tự, loại mọi cặp chạm bốn đường dẫn thuộc hai nhóm tệp trùng nội dung trên RMFRD_eval. Còn 514 và 578 dòng ngoài fold. So khớp byte không phát hiện mọi ảnh gần giống hoặc người từng có trong dữ liệu huấn luyện. Kiểm tra độc lập báo lỗi nếu thiếu lớp. Tệp dự đoán làm tròn điểm đến sáu chữ số thập phân. BA là trung bình TPR và TNR trên các dự đoán gộp. MeanBA là trung bình không trọng số của BA từng fold. AUC so thứ hạng điểm thô, đồng hạng tính nửa điểm. Dlib dùng điểm âm khoảng cách khi đánh giá cặp, khoảng cách dương khi chạy video.

benchmark_results.csv và benchmark_detailed.csv lưu số đo gốc trên CPU. FPS ở đây là ảnh/s của hàm trích đặc trưng. Cột RSS ghi theo MiB dù tên cột cũ dùng MB. Tệp environment_info.json mô tả lần đo cũ. Kết quả tốc độ phụ thuộc thiết bị và tải máy.

## Chạy với ảnh hoặc video của bạn

Sao chép `face_detect_config.yaml` thành `demo.local.yaml`. Đặt `source` là tệp ảnh hoặc video cục bộ, `blacklist_dir` là thư mục ảnh mẫu, `model` là trọng số phát hiện và `output_dir` là thư mục ghi kết quả riêng. Đường dẫn tương đối tính từ YAML. Tên tệp mẫu (bỏ phần mở rộng) là mã tham chiếu. Dùng mã ẩn danh khi chuẩn bị dữ liệu.

```powershell
python face_detect_demo.py --config demo.local.yaml
python run_pipeline_demo.py --config demo.local.yaml --samples 15
```

Lệnh đầu xử lý ảnh hoặc lần lượt mọi khung video và lưu các vùng cắt. Lệnh thứ hai yêu cầu video, lấy mẫu cách đều, ghi chỉ số khung yêu cầu và khung đọc được, CSV theo vùng mặt và tổng hợp. Chọn `dlib`, `kd_maskinv`, `focusface` hoặc `elasticface` ở `recognition_backend`. Đặt `recognition_threshold` theo giao thức của bạn. Dlib dùng khoảng cách L2 nhỏ hơn hoặc bằng ngưỡng. Ba mô hình còn lại dùng cosine lớn hơn hoặc bằng ngưỡng. Có thể đặt `recognition_weights` cho mô hình PyTorch. Kiểm tra khẩu trang là quy tắc dựa trên mốc môi/mũi của dlib và tỷ lệ điểm ảnh trong dải màu da khi thiếu mốc, chỉ tạo nhãn mô tả. Nguyên mẫu không thực hiện căn chỉnh năm điểm riêng sau YOLO. Đầu ra đối sánh đếm lượt dự đoán trên vùng cắt. Cần nhãn chuẩn để tính độ chính xác.
