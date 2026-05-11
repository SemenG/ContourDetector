#ifndef CONTOUR_H
#define CONTOUR_H

#include <opencv2/opencv.hpp>
#include <stdexcept>

/**
 * @file contour.h
 * @brief Класс для детектирования контуров на изображениях
 */

 /**
  * @class ContourDetector
  * @brief Выполняет детектирование границ с помощью алгоритма Канни
  *
  * Класс предоставляет методы для поиска границ на изображениях
  * с возможностью настройки порогов и параметров размытия.
  */


class ContourDetector {
public:
    
    /**
     * @brief Детектирует границы на изображении
     *
     * Алгоритм: перевод в оттенки серого → размытие → детектор Канни.
     *
     * @param input Входное изображение (цветное или ч/б)
     * @param lowThreshold Нижний порог для алгоритма Канни (по умолчанию 50.0)
     * @param highThreshold Верхний порог для алгоритма Канни (по умолчанию 150.0)
     * @return cv::Mat Бинарное изображение с выделенными границами
     *
     * @throws std::invalid_argument если входное изображение пустое
     *
     * @sa detectEdgesAdvanced
     */


    static constexpr double DEFAULT_LOW_THRESH = 50.0;

    
    static constexpr double DEFAULT_HIGH_THRESH = 150.0;

    
    static constexpr int DEFAULT_BLUR_SIZE = 5;

    
    static constexpr double DEFAULT_SIGMA = 1.5;

    
    cv::Mat detectEdges(const cv::Mat& input,
        double lowThreshold = DEFAULT_LOW_THRESH,
        double highThreshold = DEFAULT_HIGH_THRESH) const;

  
    cv::Mat detectEdgesAdvanced(const cv::Mat& input,
        int blurSize = DEFAULT_BLUR_SIZE,
        double sigma = DEFAULT_SIGMA,
        double lowThreshold = DEFAULT_LOW_THRESH,
        double highThreshold = DEFAULT_HIGH_THRESH) const;
};

#endif // CONTOUR_H
