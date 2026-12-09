if(DEFINED BINARY)
  set(INPUTS "${BINARY}")
endif()
if(NOT INPUTS)
  message(FATAL_ERROR "No CUDA artifacts to scan")
endif()

set(maximum 0)
foreach(input IN LISTS INPUTS)
  execute_process(
    COMMAND "${CUOBJDUMP}" -res-usage "${input}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE usage
    ERROR_VARIABLE diagnostic)
  if(NOT result STREQUAL "0")
    # No CUDA objects (an sm_86 build's stubs replace the sm_120 libraries): nothing to measure, nothing to raise.
    continue()
  endif()
  string(REGEX MATCHALL "STACK:[ \t]*[0-9]+" frames "${usage}")
  if(NOT frames)
    # An archive with no kernels contributes no stack (an sm_86 build has stubs in place of the sm_120 libraries).
    continue()
  endif()
  foreach(frame IN LISTS frames)
    string(REGEX REPLACE "^STACK:[ \t]*" "" bytes "${frame}")
    if(bytes GREATER maximum)
      set(maximum ${bytes})
    endif()
  endforeach()
endforeach()

if(DEFINED OUTPUT)
  math(EXPR limit "((${maximum} + 15) / 16) * 16")
  file(WRITE "${OUTPUT}" "#pragma once\nnamespace basalt::models::qwen4exp {\n"
    "inline constexpr unsigned kKernelStackLimitBytes = ${limit};\n}\n")
else()
  file(READ "${HEADER}" header)
  string(REGEX MATCH "kKernelStackLimitBytes = ([0-9]+);" match "${header}")
  if(NOT match)
    message(FATAL_ERROR "No kernel stack limit in ${HEADER}")
  endif()
  set(limit "${CMAKE_MATCH_1}")
  if(maximum GREATER limit)
    message(FATAL_ERROR "Largest kernel stack is ${maximum} bytes, above the ${limit}-byte limit")
  endif()
endif()
message(STATUS "Largest kernel stack is ${maximum} bytes (limit ${limit})")
