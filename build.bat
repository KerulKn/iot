@echo off
echo Building Imago Analytics as an EXE...
echo This will take a while due to the large AI libraries (YOLO, TensorFlow, OpenCV).

.\venv\Scripts\pyinstaller --noconfirm --onedir ^
--hidden-import ultralytics ^
--hidden-import supervision ^
--hidden-import deepface ^
--hidden-import cv2 ^
--hidden-import pandas ^
--hidden-import tf_keras ^
--collect-all deepface ^
--collect-all tf_keras ^
--name "Imago_Analytics" ^
main_ui.py

echo Build complete! Check the "dist\Imago_Analytics" folder.
pause
