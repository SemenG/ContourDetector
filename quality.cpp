#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "third_party/nlohmann/json.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

std::vector<std::vector<cv::Point>> loadGroundTruthContours(const std::string& jsonPath) {
    std::vector<std::vector<cv::Point>> gtContours;
    std::ifstream file(jsonPath);
    if (!file.is_open()) {
        std::cerr << "Не удалось открыть: " << jsonPath << std::endl;
        return gtContours;
    }

    json data;
    file >> data;

    if (data.contains("shapes")) {
        for (const auto& shape : data["shapes"]) {
            if (shape.contains("shape_type") && shape["shape_type"] == "polygon") {
                std::vector<cv::Point> contour;
                for (const auto& point : shape["points"]) {
                    int x = point[0].get<int>();
                    int y = point[1].get<int>();
                    contour.emplace_back(x, y);
                }
                if (contour.size() >= 3) {
                    gtContours.push_back(contour);
                }
            }
        }
    }
    return gtContours;
}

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


    std::vector<std::vector<cv::Point>> filtered;
    for (const auto& c : contours) {
        double area = cv::contourArea(c);
        if (area > 80.0 && area < 50000.0) {
            filtered.push_back(c);
        }
    }

    return filtered;
}

void calculateAdvancedMetrics(const std::vector<std::vector<cv::Point>>& predContours,
    const std::vector<std::vector<cv::Point>>& gtContours,
    const cv::Size& imageSize) {
    int N_pred = predContours.size();
    int N_true = gtContours.size();

    std::cout << "\nРЕЗУЛЬТАТЫ ОЦЕНКИ КАЧЕСТВА\n";
    std::cout << "Эталонных контуров (всего): " << N_true << std::endl;
    std::cout << "Найдено контуров (после фильтрации): " << N_pred << std::endl;

    int countError = std::abs(N_pred - N_true);
    double countErrorPercent = (N_true > 0) ? (double)countError / N_true * 100 : 0;
    std::cout << "Ошибка количества:  " << countError << " (" << countErrorPercent << "%)" << std::endl;

    cv::Mat maskTrue = cv::Mat::zeros(imageSize, CV_8U);
    cv::Mat maskPred = cv::Mat::zeros(imageSize, CV_8U);

    cv::drawContours(maskTrue, gtContours, -1, cv::Scalar(255), 1);
    cv::drawContours(maskPred, predContours, -1, cv::Scalar(255), 1);

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_CROSS, cv::Size(3, 3));

    cv::Mat trueEroded, predEroded;
    cv::erode(maskTrue, trueEroded, kernel);
    cv::erode(maskPred, predEroded, kernel);

    cv::Mat trueBoundary = maskTrue - trueEroded;
    cv::Mat predBoundary = maskPred - predEroded;

    cv::Mat weightTrue = maskTrue.clone();
    cv::Mat weightPred = maskPred.clone();

    for (int i = 0; i < weightTrue.rows; i++) {
        for (int j = 0; j < weightTrue.cols; j++) {
            if (trueBoundary.at<uchar>(i, j) > 0) {
                weightTrue.at<uchar>(i, j) = 2;
            }
            if (predBoundary.at<uchar>(i, j) > 0) {
                weightPred.at<uchar>(i, j) = 2;
            }
        }
    }

    double interWeighted = 0.0, unionWeighted = 0.0;
    for (int i = 0; i < maskTrue.rows; i++) {
        for (int j = 0; j < maskTrue.cols; j++) {
            uchar t = maskTrue.at<uchar>(i, j);
            uchar p = maskPred.at<uchar>(i, j);
            uchar wt = weightTrue.at<uchar>(i, j);
            uchar wp = weightPred.at<uchar>(i, j);

            if (t > 0 && p > 0) {
                interWeighted += (std::max(wt, wp) - 1) * 0.5 + 1;
            }
            if (t > 0 || p > 0) {
                unionWeighted += (wt + wp) / 2.0;
            }
        }
    }

    double wIoU = (unionWeighted > 0) ? interWeighted / unionWeighted : 0.0;
    std::cout << "wIoU (Weighted IoU): " << wIoU << std::endl;

    double underSeg = 0.0, overSeg = 0.0;
    double totalTrue = cv::countNonZero(maskTrue);

    for (int i = 0; i < maskTrue.rows; i++) {
        for (int j = 0; j < maskTrue.cols; j++) {
            uchar t = maskTrue.at<uchar>(i, j);
            uchar p = maskPred.at<uchar>(i, j);
            if (t > 0 && p == 0) underSeg++;
            if (t == 0 && p > 0) overSeg++;
        }
    }

    underSeg = (totalTrue > 0) ? underSeg / totalTrue : 0.0;
    overSeg = (totalTrue > 0) ? overSeg / totalTrue : 0.0;

    std::cout << "Недосегментация (US): " << underSeg << " (" << (underSeg * 100) << "% потеряно)" << std::endl;
    std::cout << "Пересегментация (OS): " << overSeg << " (" << (overSeg * 100) << "% лишних)" << std::endl;
}

int main(int argc, char** argv) {
    std::string imagesFolder = "C:/Users/User/source/repos/ContourDetector/images";

    if (argc > 1) imagesFolder = argv[1];

    std::cout << "Оценка качества построения контуров\n";
    std::cout << "Папка с изображениями: " << imagesFolder << std::endl;

    int processed = 0;

    for (const auto& entry : fs::directory_iterator(imagesFolder)) {
        if (entry.path().extension() == ".tiff" || entry.path().extension() == ".tif") {
            std::string imagePath = entry.path().string();
            std::string jsonPath = imagePath.substr(0, imagePath.find_last_of('.')) + ".json";

            if (!fs::exists(jsonPath)) {
                std::cout << "Пропускаем (нет разметки): " << entry.path().filename().string() << std::endl;
                continue;
            }

            std::cout << "\nОбработка: " << entry.path().filename().string() << " ---" << std::endl;

            cv::Mat image = cv::imread(imagePath, cv::IMREAD_UNCHANGED);
            if (image.empty()) {
                std::cerr << "Не удалось загрузить: " << imagePath << std::endl;
                continue;
            }

            cv::Mat img8_normalized;
            cv::normalize(image, img8_normalized, 0, 255, cv::NORM_MINMAX);
            img8_normalized.convertTo(img8_normalized, CV_8U);

            cv::Mat displayImage;
            if (img8_normalized.channels() == 3) {
                displayImage = img8_normalized.clone();
            }
            else {
                cv::cvtColor(img8_normalized, displayImage, cv::COLOR_GRAY2BGR);
            }

            
            auto allContours = findAllContours(image);

            
            auto filteredContours = findFilteredContours(image);

            
            auto gtContours = loadGroundTruthContours(jsonPath);

            std::cout << "Автоматических контуров (всего): " << allContours.size() << std::endl;
            std::cout << "Автоматических контуров (после фильтрации): " << filteredContours.size() << std::endl;
            std::cout << "Эталонных контуров:       " << gtContours.size() << std::endl;

            if (!gtContours.empty()) {
                calculateAdvancedMetrics(filteredContours, gtContours, image.size());
                processed++;
            }

            
            cv::Mat gtImage = displayImage.clone();
            for (const auto& c : gtContours) {
                cv::drawContours(gtImage, std::vector<std::vector<cv::Point>>{c}, -1, cv::Scalar(0, 255, 0), 2);
            }
            cv::imshow("Ground Truth", gtImage);

            
            cv::Mat predImageAll = displayImage.clone();
            for (const auto& c : allContours) {
                cv::drawContours(predImageAll, std::vector<std::vector<cv::Point>>{c}, -1, cv::Scalar(0, 255, 255), 1);
            }
            cv::imshow("Detected", predImageAll);

            cv::waitKey(0);
        }
    }

    std::cout << "\nИТОГ\n";
    std::cout << "Обработано изображений с разметкой: " << processed << std::endl;

    return 0;
}