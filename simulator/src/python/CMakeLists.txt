# Python module `erforce_sim` (pybind11) wrapping the simulator core for RL.
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
if(NOT pybind11_DIR)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    )
endif()
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(erforce_sim erforce_sim.cpp)
target_link_libraries(erforce_sim PRIVATE
    amun::simulator
    shared::core
    shared::protobuf
    Qt6::Core
)
set_target_properties(erforce_sim PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
)
