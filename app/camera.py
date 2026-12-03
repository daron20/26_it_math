# -*- coding: utf-8 -*-
"""
camera.py — Femto Mega 실시간 입력 → Frame.

공통자료 "02_펨토메가_연결가이드"(pyorbbecsdk2 2.1.3 · Orbbec SDK 2.10.6)의 02_view_aligned.py 방식을 그대로 따른다.
  - Depth → Color 정렬(D2C): AlignFilter(align_to_stream=COLOR_STREAM)
  - Color·Depth 둘 다 있을 때만 프레임 받기: FULL_FRAME_REQUIRE + enable_frame_sync()
  - K(Color 내부 파라미터): 스트림 시작 뒤 pipeline.get_camera_param().rgb_intrinsic

설치 (PC당 1회, it_lecture 환경):
    pip install --no-deps pyorbbecsdk2      # --no-deps 필수 (opencv 충돌 방지)
    python setup_metadata.py                # 가이드의 메타데이터 등록 (카메라마다 1회, 관리자 [예])

사용:
    with FemtoCamera() as cam:
        for frame in cam:        # Frame(rgb=BGR, depth=uint16 mm(Color에 정렬), K)
            ...

주의 (가이드 6. 문제 해결):
  - USB 3.0 포트에 직접 연결, 12V 어댑터 권장, Orbbec Viewer 등 다른 프로그램은 끄기
  - NFOV(640x576)는 0.5 m보다 가까우면 Depth 0.
    카메라 70 cm에서 높이 20 cm 넘는 물체 윗면은 0.5 m 안쪽 → "측정 보류"가 날 수 있음 (TODO: 실제로 확인)
"""
import cv2
import numpy as np

import config
from common import Frame


def _frame_to_bgr(frame, OBFormat):
    """Color 프레임 → BGR 이미지 (가이드 femto_utils.frame_to_bgr와 같음). 실패하면 None."""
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
    except (ValueError, cv2.error) as e:                       # 깨진 프레임
        print("Color 변환 실패:", e)
        return None
    print("지원하지 않는 Color 형식:", fmt.name)
    return None


class FemtoCamera:
    """Femto Mega를 열어 Frame을 계속 내보낸다. 녹화 재생과 똑같이 for 문으로 쓸 수 있다."""

    def __init__(self, color_res=None, depth_res=None, fps=None):
        self.color_res = color_res or config.CAM_COLOR_RES
        self.depth_res = depth_res or config.CAM_DEPTH_RES
        self.fps = fps or config.CAM_FPS
        self.pipeline = None
        self.K = None

    # ── 시작 / 종료 ─────────────────────────────
    def start(self):
        # 필요할 때만 불러온다 (카메라 없는 PC에서도 나머지 코드는 돌게)
        import pyorbbecsdk as ob
        self.ob = ob
        ob.Context.set_logger_level(ob.OBLogLevel.ERROR)
        # 카메라 없이 Pipeline()을 만들면 SDK가 프로세스를 끝내 버리므로 장치 수부터 확인 (가이드)
        self._ctx = ob.Context()
        self._devices = self._ctx.query_devices()
        if self._devices.get_count() == 0:
            raise RuntimeError("카메라 없음 → USB 3.0 포트 직접 연결 · 케이블 · 12V 어댑터 · Orbbec Viewer 종료 확인")
        self.pipeline = ob.Pipeline(self._devices.get_device_by_index(0))

        depth_p = self._pick(ob.OBSensorType.DEPTH_SENSOR, *self.depth_res, (ob.OBFormat.Y16,))
        color_p = self._pick(ob.OBSensorType.COLOR_SENSOR, *self.color_res,
                             (ob.OBFormat.RGB, ob.OBFormat.MJPG, ob.OBFormat.UNKNOWN_FORMAT))
        cfg = ob.Config()
        cfg.enable_stream(depth_p)
        cfg.enable_stream(color_p)
        cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)  # 둘 다 있을 때만
        try:
            self.pipeline.enable_frame_sync()                   # Color·Depth 시각 맞추기
        except Exception as e:
            print("프레임 동기화 켜기 실패 → 가이드 3. 메타데이터 등록 확인:", e)
        self.pipeline.start(cfg)
        self.align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)   # D2C
        print(f"카메라 시작: Depth {self._txt(depth_p)} | Color {self._txt(color_p)}")
        return self

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ── 프레임 읽기 ─────────────────────────────
    def read(self, timeout_ms: int = 1000):
        """Frame 1장. 이번에 못 받았으면 None (다시 부르면 됨)."""
        frames = self.pipeline.wait_for_frames(timeout_ms)
        if frames is None:
            return None
        aligned = self.align.process(frames)
        if aligned is None:
            return None
        aligned = aligned.as_frame_set()
        cf, df = aligned.get_color_frame(), aligned.get_depth_frame()
        if cf is None or df is None:
            return None
        color = _frame_to_bgr(cf, self.ob.OBFormat)
        if color is None:
            return None

        # Depth → mm (원시값 × depth_scale) → uint16
        w, h = df.get_width(), df.get_height()
        raw = np.frombuffer(df.get_data(), dtype=np.uint16).reshape(h, w)
        depth = np.clip(raw.astype(np.float32) * df.get_depth_scale(), 0, 65535).round().astype(np.uint16)
        if depth.shape != color.shape[:2]:                     # 정렬 후 크기가 다르면 Color 크기에 맞춤
            depth = cv2.resize(depth, (color.shape[1], color.shape[0]), interpolation=cv2.INTER_NEAREST)

        if self.K is None:
            self.K = self._read_K(color.shape[1], color.shape[0])
        return Frame(rgb=color, depth=depth, K=self.K)

    def __iter__(self):
        while True:
            f = self.read()
            if f is not None:
                yield f

    # ── 내부 함수 ───────────────────────────────
    def _pick(self, sensor, w, h, formats):
        """요청한 해상도·fps·형식 프로파일. 없으면 SDK 기본값 (가이드 pick_profile과 같음)."""
        plist = self.pipeline.get_stream_profile_list(sensor)
        for fmt in formats:
            try:
                return plist.get_video_stream_profile(w, h, fmt, self.fps)
            except Exception:
                continue
        print(f"요청한 설정 없음 ({w}x{h} @{self.fps}) → 기본값 사용. 지원 목록은 가이드의 00_check_device.py")
        return plist.get_default_video_stream_profile()

    @staticmethod
    def _txt(p):
        return f"{p.get_width()}x{p.get_height()} @{p.get_fps()} {p.get_format().name}"

    def _read_K(self, img_w, img_h):
        """Color 내부 파라미터 (fx, fy, cx, cy). 파라미터 해상도가 이미지와 다르면 비율로 맞춘다."""
        k = self.pipeline.get_camera_param().rgb_intrinsic
        sx, sy = img_w / k.width, img_h / k.height
        K = (k.fx * sx, k.fy * sy, k.cx * sx, k.cy * sy)
        print(f"Color 내부 파라미터 fx={K[0]:.2f} fy={K[1]:.2f} cx={K[2]:.2f} cy={K[3]:.2f} ({img_w}x{img_h})")
        if abs(sx - 1) > 1e-3 or abs(sy - 1) > 1e-3:
            print(f"  ※ 파라미터 해상도 {k.width}x{k.height} → 이미지 {img_w}x{img_h}로 비율 보정함")
        return K


# ──────────────────────────────────────────────
# 혼자 실행: 카메라 연결 확인 + 1장 저장
#   python camera.py
# → 해상도·K·Depth 유효 비율 출력, debug_out/camera/ 에 RGB·Depth 그림
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from demo_util import demo_out
    from source import imwrite_kr

    try:
        cam = FemtoCamera().start()
    except RuntimeError as e:
        raise SystemExit(f"[카메라] {e}")
    with cam:
        f = None
        for _ in range(30):                         # 처음 몇 장은 비어 있을 수 있음
            f = cam.read()
            if f is not None and (f.depth > 0).mean() > 0.1:
                break
        if f is None:
            raise SystemExit("프레임을 못 받음 → 케이블·메타데이터 등록 확인")
        valid = f.depth[f.depth > 0]
        h, w = f.depth.shape
        print(f"RGB {f.rgb.shape}, Depth {f.depth.shape} (Color에 정렬)")
        print(f"Depth 유효 {valid.size / f.depth.size:.1%}, 가운데 거리 {f.depth[h // 2, w // 2]} mm (트레이까지 약 700 mm 기대)")
        out = demo_out("camera")
        imwrite_kr(out / "rgb.png", f.rgb)
        vmax = int(valid.max()) if valid.size else 1
        d8 = cv2.convertScaleAbs(f.depth, alpha=255.0 / max(vmax, 1))
        dcol = cv2.applyColorMap(d8, cv2.COLORMAP_JET)
        dcol[f.depth == 0] = 0
        imwrite_kr(out / "depth.png", dcol)
        imwrite_kr(out / "overlay.png", cv2.addWeighted(f.rgb, 0.5, dcol, 0.5, 0))
        print(f"그림 저장: {out}  (겹쳐 본 그림에서 물체 경계가 맞으면 정렬 OK)")
