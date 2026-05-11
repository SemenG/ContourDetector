#include "contour.h"
#include <stdexcept>

cv::Mat ContourDetector::detectEdges(const cv::Mat& input,
    double lowThreshold,
    double highThreshold) const {
    if (input.empty()) {
        throw std::invalid_argument("ContourDetector::detectEdges: input image is empty");
    }

    cv::Mat gray, blurred, edges, eightBit;

    
    if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    }
    else if (input.channels() == 1) {
        gray = input.clone();
    }
    else if (input.channels() == 4) {
        cv::cvtColor(input, gray, cv::COLOR_BGRA2GRAY);
    }
    else {
        throw std::invalid_argument("ContourDetector::detectEdges: unsupported number of channels");
    }

    
    if (gray.depth() != CV_8U) {
        gray.convertTo(eightBit, CV_8U);
    }
    else {
        eightBit = gray;
    }

    
    cv::GaussianBlur(eightBit, blurred, cv::Size(5, 5), 1.5);

    
    cv::Canny(blurred, edges, lowThreshold, highThreshold);

    return edges;
}

cv::Mat ContourDetector::detectEdgesAdvanced(const cv::Mat& input,
    int blurSize,
    double sigma,
    double lowThreshold,
    double highThreshold) const {
    if (input.empty()) {
        throw std::invalid_argument("ContourDetector::detectEdgesAdvanced: input image is empty");
    }

    if (blurSize % 2 == 0) {
        blurSize += 1;
    }

    cv::Mat gray, blurred, edges, eightBit;

    if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    }
    else if (input.channels() == 1) {
        gray = input.clone();
    }
    else if (input.channels() == 4) {
        cv::cvtColor(input, gray, cv::COLOR_BGRA2GRAY);
    }
    else {
        throw std::invalid_argument("ContourDetector::detectEdgesAdvanced: unsupported number of channels");
    }

    if (gray.depth() != CV_8U) {
        gray.convertTo(eightBit, CV_8U);
    }
    else {
        eightBit = gray;
    }

    cv::GaussianBlur(eightBit, blurred, cv::Size(blurSize, blurSize), sigma);
    cv::Canny(blurred, edges, lowThreshold, highThreshold);

    return edges;
}