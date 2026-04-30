import cv2
import numpy as np
import time
import subprocess

process = None  # 全局变量跟踪进程

def get_camera_list():
    cameras = []
    for i in range(10):  # 测试 0~9
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cameras.append(i)
            cap.release()
    return cameras

def open_exe():
    global process
    if process is None or process.poll() is not None:
        try:
            # open_path = input("open_path: ")  # 等待用户输入路径
            process = subprocess.Popen(
                ['python', 'resources/opened_test.py'],
                creationflags=subprocess.CREATE_NEW_CONSOLE
            )#实际运行时,替换为你的可执行文件路径
            print("已打开可执行文件")
        except Exception as e:
            print("无法打开可执行文件:", e)
    else:
        print("已打开，不重复打开")

def close_exe():
    global process
    if process is not None and process.poll() is None:
        try:
            process.terminate()
            process.wait(timeout=5)
            print("已关闭可执行文件")
        except Exception as e:
            print("关闭可执行文件时出错:", e)
        finally:
            process = None
    else:
        print("没有正在运行的可执行文件")

# 加载模板图像
template = cv2.imread('resources/picture.bmp')
if template is None:
    print("无法加载模板图像")
    exit()
# 转换为灰度(识别彩色注释掉下文即可)
template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

cameras = get_camera_list()
capture = cv2.VideoCapture(cameras[0], cv2.CAP_DSHOW)
#多摄像头选择
#待完成(+图形界面)

DETECT_INTERVAL = 1  # 单位：秒
last_detect_time = 0

while(1):
    ret, frame = capture.read()

    # 如果读取失败，退出循环
    if not ret:
        print("读取摄像头失败")
        break
    cv2.imshow("video", frame)  #test用,显示摄像头画面

    current_time = time.time()
    if current_time - last_detect_time >= DETECT_INTERVAL:
        # 转换为灰度
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 多尺度模板匹配
        scales = [0.25, 0.5, 0.75, 1.0]  # 不同尺度
        max_val = 0
        max_loc = (0, 0)
        best_scale = 1.0
        for scale in scales:
            resized_template = cv2.resize(template_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            if resized_template.shape[0] > frame.shape[0] or resized_template.shape[1] > frame.shape[1]:
                continue
            result = cv2.matchTemplate(frame, resized_template, cv2.TM_CCOEFF_NORMED)
            min_val, curr_max_val, min_loc, curr_max_loc = cv2.minMaxLoc(result)
            if curr_max_val > max_val:
                max_val = curr_max_val
                max_loc = curr_max_loc
                best_scale = scale
        
        # 如果匹配度高于阈值（降低到 0.7），输出识别成功
        if max_val > 0.7:
            print(f"匹配值: {max_val}, 最佳尺度: {best_scale}", "识别成功")
            open_exe()  # 打开可执行文件
        else:
            print(f"匹配值: {max_val}, 最佳尺度: {best_scale}", "识别失败")

        # 画面全黑时关闭 exe
        if np.max(frame) == 0:
            print("画面全黑，关闭可执行文件")
            close_exe()

        last_detect_time = current_time

    # 每 50ms 检测一次按键，按 ESC 退出
    c = cv2.waitKey(50)
    if c == 27:
        print("退出程序")
        break

close_exe()  # 确保退出前关闭可执行文件
capture.release()
cv2.destroyAllWindows()#test用