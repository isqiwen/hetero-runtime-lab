add_executable(test_core unit/test_core.cpp)
target_link_libraries(test_core PRIVATE hrl::core)
target_include_directories(test_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME unit.core COMMAND test_core)

add_executable(test_backend_parity integration/test_backend_parity.cpp)
target_link_libraries(test_backend_parity PRIVATE hrl::core)
target_include_directories(test_backend_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME integration.backend_parity COMMAND test_backend_parity)
