#pragma once

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hrl::test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& Registry() {
  static std::vector<TestCase> cases;
  return cases;
}

struct Registrar {
  Registrar(std::string name, std::function<void()> fn) {
    Registry().push_back(TestCase{std::move(name), std::move(fn)});
  }
};

inline int RunAllTests() {
  int passed = 0;
  int failed = 0;
  for (const auto& tc : Registry()) {
    try {
      tc.fn();
      std::cout << "[  PASS  ] " << tc.name << "\n";
      ++passed;
    } catch (const std::exception& e) {
      std::cerr << "[  FAIL  ] " << tc.name << " -> " << e.what() << "\n";
      ++failed;
    }
  }
  std::cout << "\nSummary: " << passed << " passed, " << failed << " failed.\n";
  return failed == 0 ? 0 : 1;
}

}  // namespace hrl::test

#define HRL_TEST(Name)                                                 \
  static void HrlTestFn_##Name();                                      \
  static ::hrl::test::Registrar HrlTestReg_##Name(#Name, HrlTestFn_##Name); \
  static void HrlTestFn_##Name()

#define HRL_EXPECT_TRUE(cond)                                          \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::ostringstream oss;                                          \
      oss << __FILE__ << ":" << __LINE__ << " EXPECT_TRUE(" #cond ") failed"; \
      throw std::runtime_error(oss.str());                             \
    }                                                                  \
  } while (0)

#define HRL_EXPECT_EQ(a, b)                                            \
  do {                                                                 \
    const auto _a = (a);                                               \
    const auto _b = (b);                                               \
    if (!(_a == _b)) {                                                 \
      std::ostringstream oss;                                          \
      oss << __FILE__ << ":" << __LINE__ << " EXPECT_EQ(" #a ", " #b ") failed: " \
          << _a << " vs " << _b;                                       \
      throw std::runtime_error(oss.str());                             \
    }                                                                  \
  } while (0)
