add_subdirectory(config)
add_subdirectory(protobuf)
add_subdirectory(core)
add_subdirectory(amun/simulator)
add_subdirectory(simulator)

if(BUILD_PYTHON_BINDINGS)
    add_subdirectory(python)
endif()
