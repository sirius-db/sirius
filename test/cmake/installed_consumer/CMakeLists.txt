cmake_minimum_required(VERSION 3.30.4)
project(sirius_installed_consumer LANGUAGES C CXX)
set(SIRIUS_TARGET
    sirius::sirius
    CACHE STRING "Installed Sirius target to link")
if(SIRIUS_TARGET STREQUAL "sirius::sirius_static")
  find_package(sirius REQUIRED CONFIG COMPONENTS static)
else()
  find_package(sirius REQUIRED CONFIG)
endif()
add_executable(consumer main.cpp context.cpp plan.cpp)
target_link_libraries(consumer PRIVATE ${SIRIUS_TARGET})
target_compile_features(consumer PRIVATE cxx_std_23)

if(SIRIUS_TARGET STREQUAL "sirius::sirius_static")
  target_link_options(consumer PRIVATE -static-libgcc -static-libstdc++)
endif()

add_executable(c_consumer abi.c plan.c)
set_target_properties(
  c_consumer
  PROPERTIES C_STANDARD 99
             C_STANDARD_REQUIRED ON
             C_EXTENSIONS OFF)
target_link_libraries(c_consumer PRIVATE ${SIRIUS_TARGET})
if(SIRIUS_TARGET STREQUAL "sirius::sirius_static")
  set_target_properties(c_consumer PROPERTIES LINKER_LANGUAGE CXX)
  target_link_options(c_consumer PRIVATE -static-libgcc -static-libstdc++)
endif()

add_executable(c_configuration_consumer config.c)
set_target_properties(
  c_configuration_consumer
  PROPERTIES C_STANDARD 99
             C_STANDARD_REQUIRED ON
             C_EXTENSIONS OFF)
target_link_libraries(c_configuration_consumer PRIVATE ${SIRIUS_TARGET})
if(SIRIUS_TARGET STREQUAL "sirius::sirius_static")
  set_target_properties(c_configuration_consumer PROPERTIES LINKER_LANGUAGE CXX)
  target_link_options(c_configuration_consumer PRIVATE -static-libgcc
                      -static-libstdc++)
endif()

# An import-only caller leaves native archive extraction to the installed
# target.
add_executable(c_substrait_consumer substrait.c)
set_target_properties(
  c_substrait_consumer
  PROPERTIES C_STANDARD 99
             C_STANDARD_REQUIRED ON
             C_EXTENSIONS OFF)
target_include_directories(c_substrait_consumer PRIVATE ../../cpp/plan)
target_link_libraries(c_substrait_consumer PRIVATE ${SIRIUS_TARGET})
if(SIRIUS_TARGET STREQUAL "sirius::sirius_static")
  set_target_properties(c_substrait_consumer PROPERTIES LINKER_LANGUAGE CXX
                                                        LINKER_TYPE BFD)
  target_link_options(c_substrait_consumer PRIVATE -static-libgcc
                      -static-libstdc++)
endif()

add_executable(c_object_store_consumer object_store.c)
set_target_properties(
  c_object_store_consumer
  PROPERTIES C_STANDARD 99
             C_STANDARD_REQUIRED ON
             C_EXTENSIONS OFF)
target_link_libraries(c_object_store_consumer PRIVATE ${SIRIUS_TARGET})
if(SIRIUS_TARGET STREQUAL "sirius::sirius_static")
  set_target_properties(c_object_store_consumer PROPERTIES LINKER_LANGUAGE CXX)
  target_link_options(c_object_store_consumer PRIVATE -static-libgcc
                      -static-libstdc++)
endif()

add_executable(cpp_configuration_consumer config_cpp.cpp)
target_compile_features(cpp_configuration_consumer PRIVATE cxx_std_23)
target_link_libraries(cpp_configuration_consumer PRIVATE ${SIRIUS_TARGET})
if(SIRIUS_TARGET STREQUAL "sirius::sirius_static")
  target_link_options(cpp_configuration_consumer PRIVATE -static-libgcc
                      -static-libstdc++)
endif()

add_executable(cpp_object_store_consumer object_store_cpp.cpp
                                         object_store_cpp_headers.cpp)
target_compile_features(cpp_object_store_consumer PRIVATE cxx_std_23)
target_link_libraries(cpp_object_store_consumer PRIVATE ${SIRIUS_TARGET})
if(SIRIUS_TARGET STREQUAL "sirius::sirius_static")
  target_link_options(cpp_object_store_consumer PRIVATE -static-libgcc
                      -static-libstdc++)
endif()
