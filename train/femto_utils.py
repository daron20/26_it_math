"""Femto Mega 예제 공통 함수 (pyorbbecsdk2 2.1.x · Orbbec SDK v2 기준)."""
import cv2
import numpy as np
from pyorbbecsdk import Context, OBFormat, OBLogLevel, Pipeline

NEAR_MM, FAR_MM = 250, 2500        # Depth 컬러맵 표시 범위 (mm)
_keep = {}                         # Context · 장치 목록을 프로그램이 끝날 때까지 붙잡아 둔다


def query_devices():
    """연결된 Orbbec 장치 목록 (DeviceList)."""
    Context.set_logger_level(OBLogLevel.ERROR)          # 콘솔 로그 줄이기
    _keep["ctx"] = Context()
    _keep["devices"] = _keep["ctx"].query_devices()
    return _keep["devices"]


def open_pipeline():
    """첫 번째 카메라의 Pipeline. 카메라가 없으면 None.

    카메라 없이 Pipeline()을 만들면 SDK가 프로세스를 바로 끝내 버리므로 장치 수를 먼저 확인한다.
    """
    devices = query_devices()
    if devices.get_count() == 0:
        print("카메라 없음 → USB 3.0 포트 · 케이블 · 12V 어댑터 확인, Orbbec Viewer 등 카메라를 쓰는 프로그램 종료")
        return None
    return Pipeline(devices.get_device_by_index(0))


def pick_profile(pipeline, sensor, width=0, height=0, fps=0, formats=(OBFormat.UNKNOWN_FORMAT,)):
    """요청한 해상도 · fps · 형식의 스트림 프로파일. 0 = 상관없음. 없으면 SDK 기본값."""
    plist = pipeline.get_stream_profile_list(sensor)
    if width or height or fps or formats != (OBFormat.UNKNOWN_FORMAT,):
        for fmt in formats:
            try:
                return plist.get_video_stream_profile(width, height, fmt, fps)
            except Exception:
                continue
        print(f"요청한 설정 없음 ({width}x{height} @{fps}) → 기본값 사용. 지원 목록: python 00_check_device.py")
    return plist.get_default_video_stream_profile()


def profile_text(p):
    return f"{p.get_width()}x{p.get_height()} @{p.get_fps()} {p.get_format().name}"


def parse_res(text):
    """'640x576' → (640, 576). 빈 문자열이면 (0, 0)."""
    if not text:
        return 0, 0
    w, h = text.lower().split("x")
    return int(w), int(h)


def frame_to_bgr(frame):
    """Color 프레임 → OpenCV BGR 이미지. 지원하지 않는 형식이면 None."""
    w, h, fmt = frame.get_width(), frame.get_height(), frame.get_format()
    data = np.frombuffer(frame.get_data(), dtype=np.uint8)
    try:
        if fmt == OBFormat.MJPG:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        if fmt == OBFormat.RGB:
            return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
        if fmt == OBFormat.BGR:
            return data.reshape(h, w, 3).copy()
        if fmt in (OBFormat.YUYV, OBFormat.YUY2):
            return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
        if fmt == OBFormat.UYVY:
            return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
        if fmt == OBFormat.NV12:
            return cv2.cvtColor(data.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
        if fmt == OBFormat.NV21:
            return cv2.cvtColor(data.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV21)
        if fmt == OBFormat.I420:
            return cv2.cvtColor(data.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)
    except (ValueError, cv2.error) as e:                   # 크기가 맞지 않는 깨진 프레임
        print("Color 변환 실패:", e)
        return None
    print("지원하지 않는 Color 형식:", fmt.name)
    return None


def depth_to_mm(depth_frame):
    """Depth 프레임 → (H, W) float32 배열, 단위 mm. 0 = 측정 없음."""
    w, h = depth_frame.get_width(), depth_frame.get_height()
    raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(h, w)
    return raw.astype(np.float32) * depth_frame.get_depth_scale()


def colorize(depth_mm, near=NEAR_MM, far=FAR_MM):
    """mm Depth → 컬러맵 BGR (가까울수록 빨강). 측정 없음(0)은 검정."""
    d = np.clip(depth_mm, near, far)
    d8 = (255 - (d - near) * (255.0 / (far - near))).astype(np.uint8)
    img = cv2.applyColorMap(d8, getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET))
    img[depth_mm <= 0] = 0
    return img


def fit(img, w, h, nearest=False):
    """비율 유지 축소 + 검은 여백 → (캔버스, 배율, x 여백, y 여백). 마우스 좌표를 원본 좌표로 되돌릴 때 사용."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    canvas = np.zeros((h, w, 3), np.uint8)
    dx, dy = (w - nw) // 2, (h - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    return canvas, s, dx, dy


def put(img, text, org, scale=0.6):
    """어두운 띠 위에 흰 글자 (영문 · 숫자만. OpenCV putText는 한글 미지원).

    OpenCV 5는 굵기에 따라 글자 폭이 달라져 '굵은 검정 + 얇은 흰색' 테두리 방식이 어긋나므로 띠를 깐다.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    x, y = org
    y0, y1 = max(y - th - 6, 0), min(y + base + 4, img.shape[0])
    x0, x1 = max(x - 5, 0), min(x + tw + 5, img.shape[1])
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, text, org, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


class FpsMeter:
    def __init__(self):
        self.t0, self.n, self.fps = None, 0, 0.0

    def tick(self):
        import time
        now = time.perf_counter()
        if self.t0 is None:
            self.t0 = now
        self.n += 1
        if now - self.t0 >= 1.0:
            self.fps, self.t0, self.n = self.n / (now - self.t0), now, 0
        return self.fps
