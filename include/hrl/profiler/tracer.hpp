#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "hrl/hal/device.hpp"

namespace hrl {

struct TraceEvent {
  std::string name;
  std::string category;
  std::string process_name;
  std::string thread_name;
  uint32_t pid = 1;
  uint32_t tid = 1;
  double ts_us = 0.0;
  double dur_us = 0.0;
  std::string detail;
};

// Emits Chrome Trace Event JSON compatible with Perfetto UI (https://ui.perfetto.dev).
class ChromeTraceWriter {
 public:
  void AddEvent(TraceEvent event);
  void AddDeviceCommandLog(const std::string& device_label,
                           const std::vector<CommandPacket>& packets, double clock_ghz = 1.0,
                           uint32_t pid = 2);

  [[nodiscard]] Status WriteToFile(const std::string& path) const;
  [[nodiscard]] size_t EventCount() const noexcept { return events_.size(); }

 private:
  std::vector<TraceEvent> events_;
};

}  // namespace hrl
