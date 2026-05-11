#include <gtest/gtest.h>
#include "include/contour.h"
#include <opencv2/opencv.hpp>


static cv::Mat createTestImageWithRectangle(int width = 200, int height = 200,
    int rectX = 50, int rectY = 50,
    int rectW = 100, int rectH = 100) {
    cv::Mat img = cv::Mat::zeros(height, width, CV_8UC3);
    cv::rectangle(img, cv::Point(rectX, rectY), cv::Point(rectX + rectW, rectY + rectH),
        cv::Scalar(255, 255, 255), -1);
    return img;
}


TEST(ContourDetectorTest, ThrowsOnEmptyImage) {
    ContourDetector detector;
    cv::Mat emptyImage;

    // Ожидаем выброс std::invalid_argument
    EXPECT_THROW(detector.detectEdges(emptyImage), std::invalid_argument);
}


TEST(ContourDetectorTest, ThrowsOnWrongChannels) {
    ContourDetector detector;
    cv::Mat grayImage = cv::Mat::zeros(100, 100, CV_8UC1);  // 1 канал, а нужно 3

    EXPECT_THROW(detector.detectEdges(grayImage), std::invalid_argument);
}


TEST(ContourDetectorTest, NoThrowOnValidImage) {
    ContourDetector detector;
    cv::Mat img = createTestImageWithRectangle();

    EXPECT_NO_THROW(detector.detectEdges(img));
}


TEST(ContourDetectorTest, ResultNotEmpty) {
    ContourDetector detector;
    cv::Mat img = createTestImageWithRectangle();
    cv::Mat edges = detector.detectEdges(img);

    EXPECT_FALSE(edges.empty());
}


TEST(ContourDetectorTest, OutputIsSingleChannel) {
    ContourDetector detector;
    cv::Mat img = createTestImageWithRectangle();
    cv::Mat edges = detector.detectEdges(img);

    EXPECT_EQ(edges.channels(), 1);
    EXPECT_EQ(edges.type(), CV_8UC1);
}


TEST(ContourDetectorTest, WorksWithDifferentSizes) {
    ContourDetector detector;
    std::vector<cv::Size> sizes = {
        {50, 50}, {100, 100}, {320, 240}, {640, 480}, {1920, 1080}
    };

    for (const auto& size : sizes) {
        cv::Mat img(size, CV_8UC3, cv::Scalar(100, 100, 100));
        EXPECT_NO_THROW(detector.detectEdges(img))
            << "Failed for size " << size.width << "x" << size.height;
    }
}


TEST(ContourDetectorTest, FindsEdgesOnRectangle) {
    ContourDetector detector;
    cv::Mat img = createTestImageWithRectangle(200, 200, 50, 50, 100, 100);
    cv::Mat edges = detector.detectEdges(img);

    
    double nonZeroCount = cv::countNonZero(edges);
    EXPECT_GT(nonZeroCount, 0) << "No edges detected on rectangle image";
}


TEST(ContourDetectorTest, NoEdgesOnBlackImage) {
    ContourDetector detector;
    cv::Mat blackImage = cv::Mat::zeros(200, 200, CV_8UC3);
    cv::Mat edges = detector.detectEdges(blackImage);

    double nonZeroCount = cv::countNonZero(edges);
    EXPECT_EQ(nonZeroCount, 0) << "Black image produced false edges";
}


TEST(ContourDetectorTest, NoEdgesOnWhiteImage) {
    ContourDetector detector;
    cv::Mat whiteImage(200, 200, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::Mat edges = detector.detectEdges(whiteImage);

    double nonZeroCount = cv::countNonZero(edges);
    EXPECT_EQ(nonZeroCount, 0) << "White image produced false edges";
}


TEST(ContourDetectorTest, AdvancedMethodWorks) {
    ContourDetector detector;
    cv::Mat img = createTestImageWithRectangle();

    
    EXPECT_NO_THROW(detector.detectEdgesAdvanced(img, 3, 1.0, 30, 100));
    EXPECT_NO_THROW(detector.detectEdgesAdvanced(img, 5, 1.5, 50, 150));
    EXPECT_NO_THROW(detector.detectEdgesAdvanced(img, 7, 2.0, 70, 200));

    cv::Mat edges = detector.detectEdgesAdvanced(img, 5, 1.5, 50, 150);
    EXPECT_FALSE(edges.empty());
    EXPECT_EQ(edges.channels(), 1);
}


TEST(ContourDetectorTest, BlurSizeAutoCorrected) {
    ContourDetector detector;
    cv::Mat img = createTestImageWithRectangle();

    EXPECT_NO_THROW(detector.detectEdgesAdvanced(img, 4, 1.5, 50, 150));
}

============================================================================

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}