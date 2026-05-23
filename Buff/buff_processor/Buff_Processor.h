#pragma once
#include <map>
#include <vector>
#include <memory>
#include <string>
#include <opencv2/opencv.hpp>
#include <Eigen/Core>
#include <Eigen/Dense>
#include "./filter/buff_predictor.h"
#include "./Buff_Coordsolver.h"
#include "../../general.h"
#include <filesystem>
#include <cmath> 
#include <deque>
#include <chrono>
#include <iomanip>

namespace buff_processor
{
    namespace fs = std::filesystem;
    
    // 原始跟踪器结构体（用于旋转历史）
    struct TrackedFan
    {
        uint64_t timestamp;       // 时间戳
        Eigen::Matrix3d rotation; // 旋转矩阵
    };
    
    // 多目标跟踪器结构体
    struct TargetTracker
    {
        int id;                            // 目标ID
        cv::Point2f last_center;          // 上一帧中心点
        cv::Point2f current_center;       // 当前中心点
        Eigen::Matrix3d rotation;         // 旋转矩阵
        Eigen::Vector3d position_3d;      // 3D位置
        coordsolver::PnPInfo full_pnp_info; // 完整的PnP信息
        double speed;                     // 计算出的转速
        uint64_t timestamp;               // 时间戳
        std::deque<double> speed_history; // 速度历史
        float top_y;                       // 5个顶点中最高的y坐标（最小值）
        cv::Point2f apex[5];               // 最近一次匹配的5个顶点
        int missed_frames;                // 丢失帧数
        bool is_active;                   // 是否活跃
        bool matched_this_frame;          // 本帧是否被匹配到
        int cls;                          // 激活状态: 0=待击, 1=已击
        int last_cls;                     // 上一帧激活状态
    };

    class BuffProcessor
    {
    private:
        // 保存相关
        int frame_count = 0; // 总帧计数器（持续递增）
        int saved_count = 0; // 实际保存的帧数
        std::string output_dir = "./frames/";

        std::unique_ptr<rm_buff::Predictor> predictor_;
        std::unique_ptr<coordsolver> coordsolver_;
        std::string init_config_path = "../Buff/buff_processor/config/init_config.yaml";
        cv::Mat fan2center_ = (cv::Mat_<float>(3, 1) << 0, -0.7, -0.05);
        std::map<std::string, double> dictionary; // 调控相关
        cv::Point2f center_[3];
        double fan_length_ = 0.7;
        coordsolver::PnPInfo pnp_result;
        double speed_[2];
        Eigen::Vector2d predict_;
        std::vector<TrackedFan> tracker_; // 原始旋转历史追踪器
        cv::Point2f calculate_;
        Eigen::Vector3d center_xyz_;
        cv::Mat camera_matrix_ = cv::Mat(3, 3, CV_64F);
        
        // 多目标跟踪器成员
        std::vector<TargetTracker> target_trackers_;  // 多目标跟踪器
        int next_tracker_id_ = 0;                     // 下一个跟踪器ID
        int primary_target_id_ = -1;                  // 当前主目标ID

    public:
        bool InitConfig();
        BuffProcessor();
        ~BuffProcessor();
        bool processArmors(BuffTaskData &buffdata, MCUData &mcudata, VisionData &visiondata);
        
        void process2DPoints(BuffTaskData &buffdata, Eigen::Matrix3d &rmat_imu);
        double calculateSpinSpeed(uint64_t now, const Eigen::Matrix3d &current_rotation, const Eigen::Vector3d &position);
        
        // 多目标跟踪相关函数
        int findNearestTracker(const cv::Point2f& center, float max_dist = 50.0f);
        void updateTracker(int tracker_idx, const rm_buff::BuffObject& object, 
                          const coordsolver::PnPInfo& pnp,
                          uint64_t timestamp);
        void createNewTracker(const rm_buff::BuffObject& object,
                             const coordsolver::PnPInfo& pnp,
                             uint64_t timestamp);
        void calculateTrackerSpeed(TargetTracker& tracker);
        int selectPrimaryTarget(int exclude_id = -1);  // 选择主目标（最高目标，可排除指定ID）
        bool detectRerandomize();   // 检测是否发生重随机点亮
        void cleanupLostTrackers(uint64_t now, double max_age_ns = 2e9);
        
        void solveResult(VisionData &visiondata, Eigen::Matrix3d &rmat_imu, BuffTaskData &buffdata);
        void drawcenter(cv::Mat buff_center, cv::Mat &src, int type);
        cv::Point2f reproject(cv::Mat &xyz);
        void showImage(cv::Mat &src);
        cv::Point2f calculate_rotated_point(
            const cv::Point2f &center,
            const cv::Point2f &reference,
            double angle_offset = -M_PI / 3.0
        );
        
        // 获取当前主目标信息
        int getPrimaryTargetId() const { return primary_target_id_; }
        double getPrimaryTargetSpeed() const { 
            for (const auto& tracker : target_trackers_) {
                if (tracker.id == primary_target_id_) return tracker.speed;
            }
            return 0.0;
        }
    };
}

