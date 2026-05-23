#include "./Buff_Processor.h"
namespace buff_processor
{
    BuffProcessor::BuffProcessor()
    {
        predictor_ = std::make_unique<rm_buff::Predictor>();
        coordsolver_ = std::make_unique<coordsolver>();
        InitConfig();
    }
    BuffProcessor::~BuffProcessor()
    {
    }
    bool BuffProcessor::InitConfig()
    {
        cv::FileStorage init_config(init_config_path, cv::FileStorage::READ);
        if (!init_config.isOpened())
        {
            std::cout << "无法打开配置文件" << std::endl;
            return false;
        }

        init_config["debug"] >> dictionary["debug"];
        cv::FileNode xyz_offset_node = init_config["xyz_offset"];
        coordsolver_->xyz_offset = Eigen::Vector3d{(double)xyz_offset_node["x"], (double)xyz_offset_node["y"], (double)xyz_offset_node["z"]};
        cv::FileNode angle_offset_node = init_config["angle_offset"];
        coordsolver_->angle_offset = Eigen::Vector2d{(double)angle_offset_node["yaw"], (double)angle_offset_node["pitch"]};
        cv::FileNode tracker = init_config["tracker"];
        dictionary["max_delta_t"] = (double)tracker["max_delta_t"];
        dictionary["max_delta_t"] = dictionary["max_delta_t"] * 1e9;
        dictionary["buff_max_v"] = (double)tracker["buff_max_v"];
        cv::FileNode pred = init_config["predictor"];
        predictor_->delay_big_ = (double)pred["delay_big"];
        predictor_->delay_small_ = (double)pred["delay_small"];
        auto read_vector = pred["params_bound"];
        Eigen::MatrixXd mat_iw(2, 4);
        coordsolver_->initMatrix(mat_iw, read_vector);
        for (int i = 0; i < 4; i++)
        {
            predictor_->param_bound_[2 * i] = mat_iw(0, i);
            predictor_->param_bound_[2 * i + 1] = mat_iw(1, i);
        }
        init_config.release();
        return true;
    }

    bool BuffProcessor::processArmors(BuffTaskData &buffdata, MCUData &mcudata, VisionData &visiondata)
    {
        if (buffdata.objects.size() == 0)
        {
            std::cout << "未检测到任何目标" << std::endl;
            visiondata.is_detect = 0;
            // 所有目标丢失，重置主目标
            primary_target_id_ = -1;
            cleanupLostTrackers(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    buffdata.timestamp_cam.time_since_epoch())
                                    .count());
            return false;
        }
        else
        {
            visiondata.is_detect = 1;
        }

        std::cout << "弹速: " << mcudata.shoot_speed << std::endl;
        if (mcudata.shoot_speed >= 18 && mcudata.shoot_speed <= 30)
        {
            coordsolver_->bullet_speed = (coordsolver_->bullet_speed + mcudata.shoot_speed) / 2.0;
            predictor_->bullet_speed_ = mcudata.shoot_speed;
        }
        if (dictionary["debug"])
        {
            InitConfig();
        }

        speed_[0] = 0.0; // 显式初始化，防止垃圾值
        speed_[1] = 0.0;
        predict_[0] = 0.0;
        predict_[1] = 0.0;
        Eigen::Quaterniond quat = {mcudata.quat[0], mcudata.quat[1], mcudata.quat[2], mcudata.quat[3]};
        Eigen::Matrix3d rmat_imu = quat.toRotationMatrix();

        // 处理2D点并进行多目标跟踪
        process2DPoints(buffdata, rmat_imu);

        // 只有当有主目标且转速计算成功时才进行预测和输出
        if (primary_target_id_ != -1 && speed_[0] != 0.0)
        {
            uint64_t timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     buffdata.timestamp_cam.time_since_epoch())
                                     .count();
            double result = mcudata.mode;

            if (predictor_->update(speed_, center_xyz_.norm(), timestamp, result))
            {
                std::cout << "预测相位: " << result << std::endl;
                Eigen::Vector3d hit_point_world = {sin(result) * fan_length_, (cos(result) - 1) * fan_length_, 0};
                center_xyz_ = pnp_result.rmat * hit_point_world + center_xyz_;

                double speed_deg = speed_[0] * (180.0 / M_PI);
                cv::putText(buffdata.mat, "Speed: " + std::to_string(speed_deg) + " deg/s", 
                           cv::Point2f(72, 70), cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 255, 255}, 2);
                cv::putText(buffdata.mat, "Target ID: " + std::to_string(primary_target_id_), 
                           cv::Point2f(72, 86), cv::FONT_HERSHEY_SIMPLEX, 0.5, {255, 0, 255}, 2);

                std::cout << "------------------------------------------------------------------------------->" << std::endl;
                solveResult(visiondata, rmat_imu, buffdata);
            }
        }
        else
        {
            std::cout << "无有效主目标或转速计算失败" << std::endl;
            visiondata.is_detect = 0;
        }

        showImage(buffdata.mat);
        return true;
    }

    cv::Point2f BuffProcessor::calculate_rotated_point(
        const cv::Point2f &center,
        const cv::Point2f &reference,
        double angle_offset)
    {
        const float dx = center.x - reference.x;
        const float dy = center.y - reference.y;
        const double radius = std::hypot(dx, dy);
        const double theta = std::atan2(dy, dx);
        const double new_theta = theta + angle_offset;

        return cv::Point2f(
            static_cast<float>(radius * std::cos(new_theta)) + reference.x,
            static_cast<float>(radius * std::sin(new_theta)) + reference.y);
    }

    void BuffProcessor::drawcenter(cv::Mat buff_center, cv::Mat &src, int type)
    {
        if (type == 2)
        {
            center_[0] = coordsolver_->reproject(buff_center);
            cv::circle(src, center_[0], 7, {247, 247, 247}, 1);
            cv::circle(src, center_[0], 1, {247, 247, 247}, 2);
        }
        if (type == 0)
        {
            center_[1] = coordsolver_->reproject(buff_center);
            cv::circle(src, center_[1], 1, {0, 255, 0}, -1);
        }
    }

    // ==============================================
    // 【核心修改】多目标跟踪与主目标选择逻辑
    // ==============================================
    void BuffProcessor::process2DPoints(BuffTaskData &buffdata, Eigen::Matrix3d &rmat_imu)
    {
        uint64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           buffdata.timestamp_cam.time_since_epoch())
                           .count();

        // 步骤1：清理过期跟踪器
        cleanupLostTrackers(now);

        // 步骤2：重置所有跟踪器的匹配标记
        for (auto& tracker : target_trackers_)
        {
            tracker.matched_this_frame = false;
        }

        // 步骤3：将当前检测到的目标与跟踪器匹配
        for (const auto& object : buffdata.objects)
        {
            // 计算目标中心点（5个顶点的平均）
            cv::Point2f center(0, 0);
            for (int j = 0; j < 5; j++)
            {
                center += object.apex[j];
            }
            center.x /= 5.0f;
            center.y /= 5.0f;

            // 寻找最近的跟踪器
            int tracker_idx = findNearestTracker(center);

            if (tracker_idx != -1)
            {
                // 匹配成功，更新跟踪器
                std::vector<cv::Point2f> points_pic;
                for (int j = 0; j < 5; j++)
                {
                    points_pic.emplace_back(object.apex[j].x, object.apex[j].y);
                }
                coordsolver::PnPInfo pnp = coordsolver_->pnp(points_pic, rmat_imu, cv::SOLVEPNP_EPNP);
                
                updateTracker(tracker_idx, object, pnp, now);
                target_trackers_[tracker_idx].matched_this_frame = true;
            }
            else
            {
                std::vector<cv::Point2f> points_pic;
                for (int j = 0; j < 5; j++)
                {
                    points_pic.emplace_back(object.apex[j].x, object.apex[j].y);
                }
                coordsolver::PnPInfo pnp = coordsolver_->pnp(points_pic, rmat_imu, cv::SOLVEPNP_EPNP);
                
                createNewTracker(object, pnp, now);
                target_trackers_.back().matched_this_frame = true;
            }
        }

        // 步骤4：标记未匹配的跟踪器为丢失
        for (auto& tracker : target_trackers_)
        {
            if (!tracker.matched_this_frame)
            {
                tracker.missed_frames++;
            }
        }

        // 步骤5：锁定主目标（优先选最高，锁定后仅在重随机或连续丢失时切换）
        if (primary_target_id_ == -1)
        {
            primary_target_id_ = selectPrimaryTarget();
            if (primary_target_id_ != -1)
            {
                std::cout << "[锁定] 选定主目标 ID: " << primary_target_id_ << std::endl;
            }
        }
        else
        {
            // 检测重随机点亮
            bool rerandomized = detectRerandomize();

            // 检查主目标是否仍存活（允许连续丢失2帧）
            bool primary_alive = false;
            for (const auto& tracker : target_trackers_)
            {
                if (tracker.id == primary_target_id_ && tracker.is_active && tracker.missed_frames <= 2)
                {
                    primary_alive = true;
                    break;
                }
            }

            if (rerandomized || !primary_alive)
            {
                if (rerandomized)
                    std::cout << "[重随机] 装甲模块重随机点亮，切换目标" << std::endl;
                else
                    std::cout << "[丢失] 主目标 " << primary_target_id_ << " 连续丢失，切换目标" << std::endl;

                int old_id = primary_target_id_;
                primary_target_id_ = selectPrimaryTarget(old_id);
                if (primary_target_id_ != -1)
                {
                    std::cout << "[锁定] 新主目标 ID: " << primary_target_id_ << std::endl;
                }
            }
        }

        // 步骤6：只对主目标进行处理
        if (primary_target_id_ != -1)
        {
            for (const auto& tracker : target_trackers_)
            {
                if (tracker.id == primary_target_id_)
                {
                    // 绘制主目标边框：优先匹配实时检测，否则用缓存顶点
                    bool drawn = false;
                    for (const auto& obj : buffdata.objects)
                    {
                        cv::Point2f obj_center(0, 0);
                        for (int k = 0; k < 5; k++) obj_center += obj.apex[k];
                        obj_center.x /= 5.0f;
                        obj_center.y /= 5.0f;

                        float dx = obj_center.x - tracker.current_center.x;
                        float dy = obj_center.y - tracker.current_center.y;
                        if (std::hypot(dx, dy) < 30.0f)
                        {
                            cv::Scalar color = (obj.cls == 0) ? cv::Scalar{0, 255, 0} : cv::Scalar{255, 255, 255};
                            for (int k = 0; k < 5; k++)
                                cv::line(buffdata.mat, obj.apex[k], obj.apex[(k+1)%5], color, 1, cv::LINE_AA);
                            drawn = true;
                            break;
                        }
                    }
                    // 未匹配到实时检测时用缓存顶点（跟踪器最后匹配到的位置）
                    if (!drawn)
                    {
                        cv::Scalar color = (tracker.cls == 0) ? cv::Scalar{0, 255, 0} : cv::Scalar{255, 255, 255};
                        for (int k = 0; k < 5; k++)
                            cv::line(buffdata.mat, tracker.apex[k], tracker.apex[(k+1)%5], color, 1, cv::LINE_AA);
                    }

                    // 更新全局PnP结果
                    pnp_result = tracker.full_pnp_info;
                    center_xyz_ = tracker.position_3d;

                    // 计算转速
                    calculateSpinSpeed(now, tracker.rotation, buffdata);
                    break;
                }
            }
        }

        // 清理原始旋转历史（保留原有逻辑）
        for (unsigned int i = 0; i < tracker_.size();)
        {
            if ((now - tracker_[i].timestamp) > dictionary["max_delta_t"])
            {
                tracker_.erase(tracker_.begin() + i);
            }
            else
            {
                ++i;
            }
        }
    }

    // ==============================================
    // 多目标跟踪辅助函数实现
    // ==============================================
    int BuffProcessor::findNearestTracker(const cv::Point2f& center, float max_dist)
    {
        int nearest_idx = -1;
        float min_dist = max_dist;

        for (size_t i = 0; i < target_trackers_.size(); i++)
        {
            if (!target_trackers_[i].is_active) continue;

            float dx = center.x - target_trackers_[i].current_center.x;
            float dy = center.y - target_trackers_[i].current_center.y;
            float dist = std::hypot(dx, dy);

            if (dist < min_dist)
            {
                min_dist = dist;
                nearest_idx = i;
            }
        }

        return nearest_idx;
    }

    void BuffProcessor::updateTracker(int tracker_idx, const rm_buff::BuffObject& object, 
                                     const coordsolver::PnPInfo& pnp,
                                     uint64_t timestamp)
    {
        TargetTracker& tracker = target_trackers_[tracker_idx];
        
        // 更新位置
        tracker.last_center = tracker.current_center;
        cv::Point2f center(0, 0);
        for (int j = 0; j < 5; j++)
        {
            center += object.apex[j];
        }
        center.x /= 5.0f;
        center.y /= 5.0f;
        tracker.current_center = center;
        
        // 更新所有PnP信息
        tracker.full_pnp_info = pnp;
        tracker.rotation = pnp.rmat;
        tracker.position_3d = pnp.armor_cam;
        tracker.timestamp = timestamp;
        tracker.missed_frames = 0;
        tracker.is_active = true;

        // 记录激活状态变化
        tracker.last_cls = tracker.cls;
        tracker.cls = object.cls;

        // 存储顶点坐标
        for (int j = 0; j < 5; j++) tracker.apex[j] = object.apex[j];

        // 更新最高点（5个顶点中y最小值，EMA平滑抗抖动）
        float min_apex_y = object.apex[0].y;
        for (int j = 1; j < 5; j++)
        {
            if (object.apex[j].y < min_apex_y) min_apex_y = object.apex[j].y;
        }
        tracker.top_y = (tracker.top_y * 0.8f) + (min_apex_y * 0.2f);

        // 计算速度
        calculateTrackerSpeed(tracker);
    }

    void BuffProcessor::createNewTracker(const rm_buff::BuffObject& object,
                                        const coordsolver::PnPInfo& pnp,
                                        uint64_t timestamp)
    {
        TargetTracker tracker;
        tracker.id = next_tracker_id_++;
        
        cv::Point2f center(0, 0);
        for (int j = 0; j < 5; j++)
        {
            center += object.apex[j];
        }
        center.x /= 5.0f;
        center.y /= 5.0f;
        
        tracker.last_center = center;
        tracker.current_center = center;
        tracker.full_pnp_info = pnp;
        tracker.rotation = pnp.rmat;
        tracker.position_3d = pnp.armor_cam;
        tracker.timestamp = timestamp;
        tracker.speed = 0.0;
        float min_apex_y = object.apex[0].y;
        for (int j = 1; j < 5; j++)
        {
            if (object.apex[j].y < min_apex_y) min_apex_y = object.apex[j].y;
        }
        tracker.top_y = min_apex_y;
        tracker.missed_frames = 0;
        tracker.is_active = true;
        tracker.matched_this_frame = false;
        tracker.cls = object.cls;
        tracker.last_cls = object.cls;
        for (int j = 0; j < 5; j++) tracker.apex[j] = object.apex[j];

        target_trackers_.push_back(tracker);
        std::cout << "创建新跟踪器 ID: " << tracker.id << std::endl;
    }

    void BuffProcessor::calculateTrackerSpeed(TargetTracker& tracker)
    {
        // 简单的速度计算（可根据需要扩展）
        if (tracker.speed_history.size() >= 10)
        {
            tracker.speed_history.pop_front();
        }

        // 这里使用全局calculateSpinSpeed的结果
        tracker.speed_history.push_back(speed_[0]);
    }

    // ==============================================
    // 【核心】选择最高的目标作为主目标
    // ==============================================
    int BuffProcessor::selectPrimaryTarget(int exclude_id)
    {
        if (target_trackers_.empty())
        {
            return -1;
        }

        int highest_idx = -1;
        float min_y = std::numeric_limits<float>::max();

        // 寻找top_y最小（5个顶点中最高）的活跃且本帧匹配到的目标
        for (size_t i = 0; i < target_trackers_.size(); i++)
        {
            if (target_trackers_[i].id == exclude_id) continue;
            if (target_trackers_[i].is_active && target_trackers_[i].matched_this_frame
                && target_trackers_[i].top_y < min_y)
            {
                min_y = target_trackers_[i].top_y;
                highest_idx = i;
            }
        }

        return (highest_idx != -1) ? target_trackers_[highest_idx].id : -1;
    }

    bool BuffProcessor::detectRerandomize()
    {
        for (const auto& tracker : target_trackers_)
        {
            if (tracker.is_active && tracker.matched_this_frame
                && tracker.cls != tracker.last_cls)
            {
                std::cout << "[重随机检测] 跟踪器 " << tracker.id
                          << " cls: " << tracker.last_cls << " -> " << tracker.cls << std::endl;
                return true;
            }
        }
        return false;
    }

    void BuffProcessor::cleanupLostTrackers(uint64_t now, double max_age_ns)
    {
        // 移除丢失超过3帧或超时的跟踪器
        for (auto it = target_trackers_.begin(); it != target_trackers_.end();)
        {
            if (it->missed_frames > 3 || (now - it->timestamp) > max_age_ns)
            {
                std::cout << "移除丢失的跟踪器 ID: " << it->id << std::endl;
                it = target_trackers_.erase(it);
            }
            else
            {
                ++it;
            }
        }
    }

    void BuffProcessor::calculateSpinSpeed(uint64_t now, const Eigen::Matrix3d &current_rotation, BuffTaskData &buffdata)
    {
        Eigen::Vector3d center_xyz = center_xyz_;

        // 第一次运行时tracker_为空，直接返回并添加当前姿态
        if (tracker_.empty())
        {
            std::cout << "首次运行，添加初始姿态到历史" << std::endl;
            TrackedFan tracked_fan;
            tracked_fan.timestamp = now;
            tracked_fan.rotation = current_rotation;
            tracker_.push_back(tracked_fan);
            speed_[0] = 0.0;
            return;
        }

        // 固定时间窗口：目标250ms，最小150ms，最大500ms
        const uint64_t TARGET_DT = 250000000;  // 250ms
        const uint64_t MIN_DT    = 150000000;  // 150ms
        const uint64_t MAX_DT    = 500000000;  // 500ms

        int best_k = -1;
        uint64_t best_dt_diff = UINT64_MAX;
        double best_speed = 0.0;

        for (unsigned int k = 0; k < tracker_.size(); k++)
        {
            TrackedFan &historical_fan = tracker_[k];
            uint64_t delta_t = now - historical_fan.timestamp;

            if (delta_t < MIN_DT || delta_t > MAX_DT)
                continue;

            Eigen::Matrix3d relative_rot = historical_fan.rotation.transpose() * current_rotation;
            Eigen::AngleAxisd angle_axisd(relative_rot);
            auto rotate_axis_world = current_rotation * angle_axisd.axis();

            // 用已平滑的转速符号判断方向（抗噪声），转速≈0时用几何判断
            int sign;
            if (abs(speed_[0]) > 0.05)
                sign = (speed_[0] > 0) ? 1 : -1;
            else
                sign = (center_xyz.dot(rotate_axis_world) > 0) ? -1 : 1;

            double rotate_speed = sign * (angle_axisd.angle()) / (delta_t / 1e9);

            // 过滤异常值
            if (abs(rotate_speed) > dictionary["buff_max_v"])
                continue;

            // 选时间差最接近TARGET_DT的帧
            uint64_t dt_diff = (delta_t > TARGET_DT) ? (delta_t - TARGET_DT) : (TARGET_DT - delta_t);
            if (dt_diff < best_dt_diff)
            {
                best_dt_diff = dt_diff;
                best_k = k;
                best_speed = rotate_speed;
            }
        }

        if (best_k != -1)
        {
            tracker_.erase(tracker_.begin() + best_k);

            // 变化率限制：单帧转速变化不超过 0.3 rad/s
            double max_delta = 0.3;
            double clamped_speed = best_speed;
            if (speed_[0] != 0.0)
            {
                if (best_speed > speed_[0] + max_delta)
                    clamped_speed = speed_[0] + max_delta;
                else if (best_speed < speed_[0] - max_delta)
                    clamped_speed = speed_[0] - max_delta;
            }

            // EMA平滑：90%旧值 + 10%新值（更稳）
            speed_[0] = speed_[0] * 0.9 + clamped_speed * 0.1;
            std::cout << "[INFO] 主目标转速: "
                      << std::fixed << std::setprecision(2)
                      << speed_[0]
                      << " rad/s (" << speed_[0] * 180 / M_PI << " deg/s)" << std::endl;
        }
        else
        {
            std::cout << "转速计算失败，历史数据不足" << std::endl;
            speed_[0] = 0.0;
        }

        // 将当前姿态加入历史
        TrackedFan tracked_fan;
        tracked_fan.timestamp = now;
        tracked_fan.rotation = current_rotation;
        tracker_.push_back(tracked_fan);
    }

    void BuffProcessor::solveResult(VisionData &visiondata, Eigen::Matrix3d &rmat_imu, BuffTaskData &buffdata)
    {
        Eigen::Vector3d hit_point_cam = center_xyz_;
        std::cout << "命中点相机坐标: " << hit_point_cam << std::endl;
        calculate_ = coordsolver_->reproject(hit_point_cam);
        std::cout << "重投影点: " << calculate_ << std::endl;
        cv::circle(buffdata.mat, calculate_, 3, {0, 255, 0}, -1);

        predict_ = coordsolver_->getAttitude(hit_point_cam, rmat_imu);
        visiondata.pitch_angle = predict_(1);

        Eigen::Vector3d center_xyz_world = coordsolver_->camToWorld(center_xyz_, rmat_imu);
        float yaw_ = std::atan2(center_xyz_world(1, 0), center_xyz_world(0, 0)) * (180.0 / CV_PI) + coordsolver_->angle_offset(0);
        visiondata.yaw_angle = yaw_;

        cv::putText(buffdata.mat, "PRD:", cv::Point(7, 131), cv::FONT_HERSHEY_SIMPLEX, 1, {255, 0, 0}, 3);
        cv::putText(buffdata.mat, "pitch", cv::Point(87, 117), cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 255, 255}, 2);
        cv::putText(buffdata.mat, "|" + std::to_string(predict_(1)), cv::Point(147, 117), cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 255, 255}, 2);
        cv::putText(buffdata.mat, "yaw", cv::Point(87, 138), cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 0}, 2);
        cv::putText(buffdata.mat, "|" + std::to_string(yaw_), cv::Point(147, 138), cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 0}, 2);
    }

    void BuffProcessor::showImage(cv::Mat &src)
    {
        if (dictionary["debug"] == 1)
        {
            const std::string format = ".jpg";
            const int start_frame = 0;
            const int save_interval = 1;
            const int jpeg_quality = 95;

            if (!fs::exists(output_dir))
            {
                fs::create_directories(output_dir);
            }

            frame_count++;

            if (frame_count >= start_frame &&
                (frame_count - start_frame) % save_interval == 0)
            {
                std::ostringstream filename;
                filename << output_dir << "frame_"
                         << std::setw(4) << std::setfill('0') << saved_count
                         << format;

                std::vector<int> params;
                params.push_back(cv::IMWRITE_JPEG_QUALITY);
                params.push_back(jpeg_quality);

                if (!cv::imwrite(filename.str(), src, params))
                {
                    std::cerr << "保存失败: " << filename.str() << std::endl;
                }
                else
                {
                    std::cout << "已保存: " << filename.str() << std::endl;
                    saved_count++;
                }
            }
        }
        cv::namedWindow("buff_det_new", cv::WINDOW_NORMAL);
        cv::imshow("buff_det_new", src);
        cv::waitKey(1);
    }
}
