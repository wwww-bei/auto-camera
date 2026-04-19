import cv2
import numpy as np
import time

# 加载模板图像
template = cv2.imread('resources/picture.bmp')
if template is None:
    print("无法加载模板图像")
    exit()

# 转换为灰度
template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

def get_camera_list():
    cameras = []
    for i in range(10):  # 测试 0~9
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cameras.append(i)
            cap.release()
    return cameras

cameras = get_camera_list()
#多摄像头选择
if len(cameras) == 0 :
    print("No camera found.")
elif len(cameras) != 1:
    print("Multiple cameras found: ", cameras)
    count = int(input("Please select a camera (enter the index): "))
    capture = cv2.VideoCapture(cameras[count], cv2.CAP_DSHOW)
else:
    capture = cv2.VideoCapture(cameras[0], cv2.CAP_DSHOW)


DETECT_INTERVAL = 1  # 单位：秒
last_detect_time = 0

while(1):
    ret, frame = capture.read()
    # 分离通道
    b, g, r = cv2.split(frame)

    # 如果读取失败，退出循环
    if not ret:
        print("读取摄像头失败")
        break
    cv2.imshow("video", frame)#test用,显示摄像头画面

    current_time = time.time()
    if current_time - last_detect_time >= DETECT_INTERVAL:
        # 转换为灰度(识别彩色注释掉下文即可)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 多尺度模板匹配
        scales = [0.5, 0.75, 1.0]  # 不同尺度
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
        
        print(f"匹配值: {max_val}, 最佳尺度: {best_scale}")  # 调试输出
        
        # 如果匹配度高于阈值（降低到 0.5），输出识别成功
        if max_val > 0.5:
            print("识别成功")
        
        last_detect_time = current_time

    # 每 50ms 检测一次按键，按 ESC 退出
    c = cv2.waitKey(50)
    if c == 27:
        print("退出程序")
        break

capture.release()
cv2.destroyAllWindows()#test用