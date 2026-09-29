if (MSVC)
  return()
endif()

get_property(circt_libs GLOBAL PROPERTY CIRCT_ALL_LIBS)
list(REMOVE_DUPLICATES circt_libs)

list(FILTER circt_libs EXCLUDE REGEX "obj\.*")

# Standalone MLIR installations may export the component targets without the
# monolithic MLIR convenience target expected by this shared-library build.
# Recreate that interface from the exported component list when necessary.
if(NOT TARGET MLIR)
  get_property(MLIR_LIBS GLOBAL PROPERTY MLIR_ALL_LIBS)
  add_library(MLIR INTERFACE)
  target_link_libraries(MLIR INTERFACE ${MLIR_LIBS})
endif()

foreach (lib ${circt_libs})
  if(XCODE)
    # Xcode doesn't support object libraries, so we have to trick it into
    # linking the static libraries instead.
    list(APPEND _DEPS "-force_load" ${lib})
  else()
    list(APPEND _OBJECTS $<TARGET_OBJECTS:obj.${lib}>)
  endif()
endforeach ()

if(CIRCT_LINK_CIRCT_DYLIB)
  set(INSTALL_WITH_TOOLCHAIN INSTALL_WITH_TOOLCHAIN)
endif()

set(ORTOOL_LIB "")
if(ortools_FOUND)
set(ORTOOLS_LIB ortools::ortools)
endif()

set(SLANG_LIB "")
if(CIRCT_SLANG_FRONTEND_ENABLED)
set(SLANG_LIB slang_slang)
endif()

# Z3 is optional in LLVM/MLIR configurations.  Avoid passing a stale or
# unavailable library name to the linker when the package was not found.
set(Z3_LIB "")
if(Z3_FOUND)
  set(Z3_LIB ${Z3_LIBRARIES})
endif()

add_circt_library(
  CIRCT
  SHARED
  ${INSTALL_WITH_TOOLCHAIN}
  circt-shlib.cpp
  ${_OBJECTS}
  LINK_LIBS
  ${_DEPS}
  MLIR
  ${Z3_LIB}
  ${ORTOOLS_LIB}
  ${SLANG_LIB}
)
target_link_libraries(CIRCT PRIVATE ${LLVM_PTHREAD_LIB})

#message("Libraries included in libCIRCT.so: ${circt_libs}")
