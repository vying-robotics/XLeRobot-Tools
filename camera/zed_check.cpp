// ZED camera check: list connected ZED cameras,
//  then open each one by serial number,
//  let exposure and depth settle,
//  save its left image and a depth view as PNG,
//  and print depth statistics (valid share, range, centre distance)
//
// Build (ZED SDK installed in /usr/local/zed):
//   g++ -O2 -std=c++17 zed_check.cpp -o zed_check -I/usr/local/zed/include -I/usr/local/cuda/include \
//       -L/usr/local/zed/lib -lsl_zed -Wl,-rpath,/usr/local/zed/lib
// Run:
//   ./zed_check            # images to /tmp/zed_<serial>_left.png and /tmp/zed_<serial>_depth.png
//   ./zed_check ~/zed      # another output folder

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <sl/Camera.hpp>
#include <string>

namespace {

constexpr int kSettleFrames = 30;  // frames grabbed before measuring, so auto exposure and depth stabilise
constexpr int kSampleStep = 8;     // depth statistics use every 8th pixel in each direction

struct DepthStats {
  float centre = 0.0f;
  double valid_percent = 0.0;
  float min = std::numeric_limits<float>::max();
  float max = 0.0f;
};

DepthStats MeasureDepth(sl::Mat& depth) {
  DepthStats stats;
  depth.getValue(depth.getWidth() / 2, depth.getHeight() / 2, &stats.centre);
  int valid = 0;
  int total = 0;
  for (size_t y = 0; y < depth.getHeight(); y += kSampleStep) {
    for (size_t x = 0; x < depth.getWidth(); x += kSampleStep) {
      float value = 0.0f;
      depth.getValue(x, y, &value);
      ++total;

      if (std::isfinite(value)) {
        ++valid;
        stats.min = std::min(stats.min, value);
        stats.max = std::max(stats.max, value);
      }
    }
  }
  stats.valid_percent = 100.0 * valid / std::max(total, 1);
  return stats;
}

void CheckCamera(const sl::DeviceProperties& device, const std::string& out_dir) {
  const std::string serial = std::to_string(device.serial_number);
  sl::Camera zed;
  sl::InitParameters params;
  params.input.setFromSerialNumber(device.serial_number);
  params.depth_mode = sl::DEPTH_MODE::NEURAL_LIGHT;
  params.coordinate_units = sl::UNIT::METER;
  params.sdk_verbose = 0;

  const sl::ERROR_CODE status = zed.open(params);
  if (status != sl::ERROR_CODE::SUCCESS) {
    std::cout << "S/N " << serial << " open failed: " << sl::toString(status) << std::endl;
    return;
  }
  const auto config = zed.getCameraInformation().camera_configuration;
  std::cout << "S/N " << serial << " opened: " << config.resolution.width << "x" << config.resolution.height << " @ "
            << config.fps << " fps, focal " << config.calibration_parameters.left_cam.fx << " px" << std::endl;

  for (int i = 0; i < kSettleFrames; ++i) zed.grab();

  if (zed.grab() == sl::ERROR_CODE::SUCCESS) {
    sl::Mat image, depth_view, depth;
    zed.retrieveImage(image, sl::VIEW::LEFT);
    zed.retrieveImage(depth_view, sl::VIEW::DEPTH);
    zed.retrieveMeasure(depth, sl::MEASURE::DEPTH);
    image.write((out_dir + "/zed_" + serial + "_left.png").c_str());
    depth_view.write((out_dir + "/zed_" + serial + "_depth.png").c_str());

    const DepthStats stats = MeasureDepth(depth);
    std::cout << "  depth: centre " << stats.centre << " m, valid " << stats.valid_percent << " %, range " << stats.min
              << "-" << stats.max << " m" << std::endl;
  } else {
    std::cout << "  grab failed after warm-up" << std::endl;
  }
  zed.close();
}

}  // namespace

int main(int argc, char** argv) {
  const std::string out_dir = argc > 1 ? argv[1] : "/tmp";
  const auto devices = sl::Camera::getDeviceList();
  std::cout << "cameras found: " << devices.size() << std::endl;
  for (const auto& device : devices) {
    std::cout << "  S/N " << device.serial_number << "  model " << sl::toString(device.camera_model) << "  state "
              << sl::toString(device.camera_state) << std::endl;
  }
  for (const auto& device : devices) CheckCamera(device, out_dir);
  return 0;
}
