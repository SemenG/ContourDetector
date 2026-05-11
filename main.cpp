#include <iostream>
#include <opencv2/opencv.hpp>
#include "contour.h"

/**
 * @file main.cpp
 * @brief Главный модуль программы для детектирования контуров
 * @author Ваше Имя
 * @date 2025
 *
 * Программа загружает изображение в формате TIFF, выполняет
 * нормализацию, детектирование границ алгоритмом Канни
 * и отображает результаты.
 */

std::vector<std::vector<cv::Point>> findAllContours(const cv::Mat& image) {
    cv::Mat img8_normalized;
    cv::normalize(image, img8_normalized, 0, 255, cv::NORM_MINMAX);
    img8_normalized.convertTo(img8_normalized, CV_8U);

    cv::Mat gray;
    if (img8_normalized.channels() == 3) {
        cv::cvtColor(img8_normalized, gray, cv::COLOR_BGR2GRAY);
    }
    else {
        gray = img8_normalized.clone();
    }

    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 1.5);

    cv::Mat edges;
    cv::Canny(blurred, edges, 30, 90);

    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(edges, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

    return contours;
}

std::vector<std::vector<cv::Point>> findFilteredContours(const cv::Mat& image) {
    auto contours = findAllContours(image);

    std::vector<std::vector<cv::Point>> filtered;
    for (const auto& c : contours) {
        double area = cv::contourArea(c);
        if (area > 80.0 && area < 50000.0) {
            filtered.push_back(c);
        }
    }
    return filtered;
}

int main(int argc, char** argv) {
    std::string imagePath;

    if (argc > 1) {
        imagePath = argv[1];
        std::cout << "Загружаю указанный файл: " << imagePath << std::endl;
    }
    else {
        imagePath = "images/full_AGD_50_000184.tiff";
        std::cout << "Файл не указан. Используется по умолчанию: " << imagePath << std::endl;
        std::cout << "Чтобы указать файл, запустите: ContourDetector.exe \"путь_к_файлу\"" << std::endl;
    }

    cv::Mat image = cv::imread(imagePath, cv::IMREAD_UNCHANGED);
    if (image.empty()) {
        std::cout << "Ошибка загрузки изображения: " << imagePath << std::endl;
        return 1;
    }

    cv::Mat img8_normalized;
    cv::normalize(image, img8_normalized, 0, 255, cv::NORM_MINMAX);
    img8_normalized.convertTo(img8_normalized, CV_8U);

    cv::imshow("Normalized", img8_normalized);

    cv::Mat gray;
    if (img8_normalized.channels() == 3) {
        cv::cvtColor(img8_normalized, gray, cv::COLOR_BGR2GRAY);
    }
    else {
        gray = img8_normalized.clone();
    }

    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 1.5);
    cv::imshow("Gaussian Blur", blurred);

    cv::Mat edges;
    cv::Canny(blurred, edges, 30, 90);

    int nonZero = cv::countNonZero(edges);
    std::cout << "\nCanny" << std::endl;
    std::cout << "Пороги (30,90): " << nonZero << " пикселей границ" << std::endl;

    if (nonZero > 0) {
        cv::imshow("Canny", edges);
    }

    auto allContours = findAllContours(image);
    auto filteredContours = findFilteredContours(image);

    std::cout << "Найдено контуров (всего): " << allContours.size() << std::endl;
    std::cout << "Найдено контуров (после фильтрации): " << filteredContours.size() << std::endl;

    cv::Mat displayImage;
    if (img8_normalized.channels() == 3) {
        displayImage = img8_normalized.clone();
    }
    else {
        cv::cvtColor(img8_normalized, displayImage, cv::COLOR_GRAY2BGR);
    }

    cv::Mat resultImage = displayImage.clone();
    for (const auto& c : allContours) {
        cv::drawContours(resultImage, std::vector<std::vector<cv::Point>>{c}, -1, cv::Scalar(0, 255, 255), 1);
    }

    cv::imshow("Contours", resultImage);

    std::cout << "\nНажмите любую клавишу для выхода..." << std::endl;
    cv::waitKey(0);

    return 0;
}