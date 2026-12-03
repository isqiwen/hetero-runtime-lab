#include "hrl/profiler/tracer.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_map>

namespace hrl {

namespace {

std::string EscapeJson(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out.push_back(c);
        break;
    }
  }
  return out;
}

}  // namespace

void ChromeTraceWriter::AddEvent(TraceEvent event) { events_.push_back(std::move(event)); }

void ChromeTraceWriter::AddDeviceCommandLog(const std::string& device_label,
                                            const std::vector<CommandPacket>& packets,
                                            double clock_ghz, uint32_t pid) {
  std::unordered_map<std::string, uint32_t> engine_tids;
  uint32_t next_tid = 1;
  const double ns_per_cycle = 1.0 / std::max(clock_ghz, 1e-6);

  for (const auto& pkt : packets) {
    auto it = engine_tids.find(pkt.engine);
    if (it == engine_tids.end()) {
      it = engine_tids.emplace(pkt.engine, next_tid++).first;
    }

    TraceEvent ev;
    ev.name = std::string(CommandOpName(pkt.op)) + "#" + std::to_string(pkt.cmd_id);
    ev.category = pkt.engine;
    ev.process_name = device_label;
    ev.thread_name = pkt.engine;
    ev.pid = pid;
    ev.tid = it->second;
    ev.ts_us = static_cast<double>(pkt.start_cycle) * ns_per_cycle * 1e-3;
    ev.dur_us = std::max(static_cast<double>(pkt.duration_cycles) * ns_per_cycle * 1e-3, 0.001);

    std::ostringstream detail;
    detail << pkt.note;
    if (pkt.m > 0 || pkt.n > 0 || pkt.k > 0) {
      detail << " [" << pkt.m << "x" << pkt.n << "x" << pkt.k << "]";
    }
    if (pkt.bytes_moved > 0) {
      detail << " bytes=" << pkt.bytes_moved;
    }
    ev.detail = detail.str();
    events_.push_back(std::move(ev));
  }
}

Status ChromeTraceWriter::WriteToFile(const std::string& path) const {
  const std::filesystem::path fs_path(path);
  if (fs_path.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(fs_path.parent_path(), ec);
    if (ec) {
      return Status::Error(StatusCode::kInvalidArgument,
                           "Failed to create trace directory: " + ec.message());
    }
  }
  std::ofstream ofs(fs_path);
  if (!ofs.is_open()) {
    return Status::Error(StatusCode::kInvalidArgument, "Failed to open trace output: " + path);
  }

  ofs << "{\n  \"traceEvents\": [\n";
  bool first = true;

  // Emit process & thread metadata events so Perfetto displays human-readable track names.
  std::unordered_map<uint32_t, std::string> proc_names;
  std::unordered_map<uint64_t, std::string> thread_names;
  for (const auto& ev : events_) {
    if (!ev.process_name.empty()) {
      proc_names.emplace(ev.pid, ev.process_name);
    }
    if (!ev.thread_name.empty()) {
      const uint64_t key = (static_cast<uint64_t>(ev.pid) << 32U) | ev.tid;
      thread_names.emplace(key, ev.thread_name);
    }
  }

  for (const auto& [pid, pname] : proc_names) {
    if (!first) ofs << ",\n";
    first = false;
    ofs << "    {\"name\":\"process_name\",\"ph\":\"M\",\"pid\":" << pid
        << ",\"args\":{\"name\":\"" << EscapeJson(pname) << "\"}}";
  }
  for (const auto& [key, tname] : thread_names) {
    if (!first) ofs << ",\n";
    first = false;
    const uint32_t pid = static_cast<uint32_t>(key >> 32U);
    const uint32_t tid = static_cast<uint32_t>(key & 0xFFFFFFFFU);
    ofs << "    {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":" << pid << ",\"tid\":" << tid
        << ",\"args\":{\"name\":\"" << EscapeJson(tname) << "\"}}";
  }

  ofs << std::fixed << std::setprecision(4);
  for (const auto& ev : events_) {
    if (!first) ofs << ",\n";
    first = false;
    ofs << "    {\"name\":\"" << EscapeJson(ev.name) << "\",\"cat\":\"" << EscapeJson(ev.category)
        << "\",\"ph\":\"X\",\"pid\":" << ev.pid << ",\"tid\":" << ev.tid << ",\"ts\":" << ev.ts_us
        << ",\"dur\":" << ev.dur_us << ",\"args\":{\"detail\":\"" << EscapeJson(ev.detail)
        << "\"}}";
  }

  ofs << "\n  ]\n}\n";
  return Status::Success();
}

}  // namespace hrl
