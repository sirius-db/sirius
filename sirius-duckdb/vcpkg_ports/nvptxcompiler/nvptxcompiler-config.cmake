include(CMakeFindDependencyMacro)
find_dependency(Threads)

if(NOT TARGET nvptxcompiler::nvptxcompiler_static)
  add_library(nvptxcompiler::nvptxcompiler_static STATIC IMPORTED)
  set_target_properties(
    nvptxcompiler::nvptxcompiler_static
    PROPERTIES IMPORTED_LOCATION
               "${CMAKE_CURRENT_LIST_DIR}/../../lib/libnvptxcompiler_static.a"
               INTERFACE_INCLUDE_DIRECTORIES
               "${CMAKE_CURRENT_LIST_DIR}/../../include"
               INTERFACE_LINK_LIBRARIES "${CMAKE_DL_LIBS};Threads::Threads")
endif()
