# 모델 비교 (mask mAP50 / mAP50-95, 같은 test 3곳, imgsz 640, conf·iou 기본값)

| test | 구분 | 사진 수 | v4b | mix_1210t | mix_1210a |
|---|---|---|---|---|---|
| test_cam_1209_crop | all | 99 | 0.966 / 0.859 | 0.937 / 0.846 | 0.915 / 0.823 |
| test_cam_1209_crop | overlap | 28 | 0.919 / 0.766 | 0.843 / 0.696 | 0.799 / 0.641 |
| test_cam_1209_crop | single | 71 | 0.993 / 0.940 | 0.995 / 0.969 | 0.995 / 0.969 |
| test_cam_1130_crop | all | 88 | 0.845 / 0.755 | 0.857 / 0.708 | 0.848 / 0.699 |
| test_cam_1130_crop | overlap | 46 | 0.849 / 0.757 | 0.853 / 0.698 | 0.848 / 0.693 |
| test_cam_1130_crop | single | 42 | 0.807 / 0.749 | 0.826 / 0.758 | 0.779 / 0.698 |
| test_aihub | all | 792 | 0.971 / 0.949 | 0.969 / 0.946 | 0.956 / 0.931 |
| test_aihub | overlap | 35 | 0.760 / 0.682 | 0.807 / 0.708 | 0.733 / 0.686 |
| test_aihub | single | 757 | 0.974 / 0.955 | 0.971 / 0.952 | 0.961 / 0.938 |

## 클래스별 mask mAP50 (구분: all)

| test | 클래스 | v4b | mix_1210t | mix_1210a |
|---|---|---|---|---|
| test_cam_1209_crop | pet | 0.958 | 0.892 | 0.886 |
| test_cam_1209_crop | can | 0.995 | 0.992 | 0.986 |
| test_cam_1209_crop | glass | 0.955 | 0.947 | 0.896 |
| test_cam_1209_crop | paper | 0.990 | 0.916 | 0.919 |
| test_cam_1209_crop | vinyl | 0.932 | 0.939 | 0.888 |
| test_cam_1130_crop | pet | 0.986 | 0.921 | 0.944 |
| test_cam_1130_crop | can | 0.857 | 0.849 | 0.829 |
| test_cam_1130_crop | glass | 0.935 | 0.932 | 0.862 |
| test_cam_1130_crop | paper | 0.991 | 0.971 | 0.964 |
| test_cam_1130_crop | vinyl | 0.454 | 0.610 | 0.643 |
| test_aihub | pet | 0.960 | 0.963 | 0.946 |
| test_aihub | can | 0.986 | 0.985 | 0.966 |
| test_aihub | glass | 0.982 | 0.981 | 0.963 |
| test_aihub | paper | 0.951 | 0.942 | 0.918 |
| test_aihub | other | 0.983 | 0.984 | 0.992 |
| test_aihub | vinyl | 0.962 | 0.956 | 0.951 |
