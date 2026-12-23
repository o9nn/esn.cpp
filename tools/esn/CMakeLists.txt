set(TARGET llama-esn)
add_executable(${TARGET} esn.cpp)
install(TARGETS ${TARGET} RUNTIME)
# the C++11 standard library and threads, nothing else: keep it that way
target_link_libraries(${TARGET} PRIVATE Threads::Threads)
set_target_properties(${TARGET} PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
