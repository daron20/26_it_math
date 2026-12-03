"""1단계 · 연결 확인: 장치 정보 · 펌웨어 · 지원 해상도 출력.

실행:  python 00_check_device.py
"""
import sys

from pyorbbecsdk import OBSensorType, Pipeline

from femto_utils import query_devices


def print_profiles(pipeline, sensor, label):
    try:
        plist = pipeline.get_stream_profile_list(sensor)
    except Exception as e:
        print(f"    {label}: 없음 ({e})")
        return
    d = plist.get_default_video_stream_profile()
    print(f"    {label} 기본값  {d.get_width()}x{d.get_height()} @{d.get_fps()} {d.get_format().name}")
    table = {}
    for i in range(plist.get_count()):
        p = plist.get_stream_profile_by_index(i).as_video_stream_profile()
        table.setdefault((p.get_width(), p.get_height(), p.get_format().name), set()).add(p.get_fps())
    for (w, h, fmt), fps in sorted(table.items()):
        print(f"      {w:>4}x{h:<4} {fmt:<5} fps {sorted(fps)}")


def main():
    devices = query_devices()
    n = devices.get_count()
    if n == 0:
        print("카메라 없음 → USB 3.0 포트 · 케이블 · 12V 어댑터 확인, Orbbec Viewer 등 카메라를 쓰는 프로그램 종료")
        return 1
    for i in range(n):
        dev = devices.get_device_by_index(i)
        info = dev.get_device_info()
        fw, conn = info.get_firmware_version(), info.get_connection_type()
        print(f"[{i}] {info.get_name()}")
        print(f"    S/N     {info.get_serial_number()}")
        print(f"    펌웨어  {fw}")
        print(f"    연결    {conn}" + ("   ← USB 2.0: USB 3.0 포트(파란색 · USB-C)로 옮길 것" if conn.upper().startswith("USB2") else ""))
        pipeline = Pipeline(dev)
        print_profiles(pipeline, OBSensorType.DEPTH_SENSOR, "Depth")
        print_profiles(pipeline, OBSensorType.COLOR_SENSOR, "Color")
    return 0


if __name__ == "__main__":
    sys.exit(main())
