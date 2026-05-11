cmake_minimum_required(VERSION 3.10)
project(ContourDetector)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Пути к OpenCV
set(OPENCV_DIR "C:/Users/User/source/repos/vcpkg/installed/x64-windows")
set(OpenCV_INCLUDE_DIRS "${OPENCV_DIR}/include/opencv4")

set(OpenCV_LIBRARIES
    "${OPENCV_DIR}/lib/opencv_core4.lib"
    "${OPENCV_DIR}/lib/opencv_imgproc4.lib"
    "${OPENCV_DIR}/lib/opencv_highgui4.lib"
    "${OPENCV_DIR}/lib/opencv_imgcodecs4.lib"
    "${OPENCV_DIR}/lib/opencv_videoio4.lib"
    "${OPENCV_DIR}/lib/opencv_objdetect4.lib"
    "${OPENCV_DIR}/lib/opencv_calib3d4.lib"
    "${OPENCV_DIR}/lib/opencv_features2d4.lib"
    "${OPENCV_DIR}/lib/opencv_flann4.lib"
    "${OPENCV_DIR}/lib/opencv_ml4.lib"
    "${OPENCV_DIR}/lib/opencv_photo4.lib"
    "${OPENCV_DIR}/lib/opencv_stitching4.lib"
    "${OPENCV_DIR}/lib/opencv_video4.lib"
    "${OPENCV_DIR}/lib/opencv_dnn4.lib"
)

include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(include)

# Основное приложение
add_executable(ContourDetector 
    main.cpp
    src/contour.cpp
)

target_link_libraries(ContourDetector ${OpenCV_LIBRARIES})

# Оценка качества
include_directories(third_party)

add_executable(quality 
    quality.cpp
    src/contour.cpp
)

target_link_libraries(quality ${OpenCV_LIBRARIES})