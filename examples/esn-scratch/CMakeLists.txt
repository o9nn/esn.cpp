set(TARGET llama-esn-scratch)
add_executable(${TARGET} esn-scratch.cpp)
install(TARGETS ${TARGET} RUNTIME)
# the C++11 standard library and threads, nothing else: keep it that way
target_link_libraries(${TARGET} PRIVATE Threads::Threads)
set_target_properties(${TARGET} PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
