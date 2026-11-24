cmake_minimum_required(VERSION 3.21)

project(
	psonellm
	LANGUAGES    C ASM
	VERSION      1.0.0
	DESCRIPTION  "PSOneLLM"
)

# main.c plus every .c/.s under src/, recursively. CONFIGURE_DEPENDS makes the
# build re-glob on every run, so new source files are picked up without
# re-running cmake by hand.
file(GLOB_RECURSE _sources CONFIGURE_DEPENDS
	${CMAKE_CURRENT_SOURCE_DIR}/main.c
	${CMAKE_CURRENT_SOURCE_DIR}/src/*.c
	${CMAKE_CURRENT_SOURCE_DIR}/src/*.s
)

# Builds psonellm.exe (a PS-EXE). Name must stay <= 8 chars for ISO-9660.
psn00bsdk_add_executable(psonellm GPREL ${_sources})

# Headers are included relative to include/, e.g. #include "primitives/matrix.h"
target_include_directories(psonellm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Builds psonellm.bin + psonellm.cue from iso.xml
psn00bsdk_add_cd_image(
	iso        # Target name
	psonellm   # Output file name
	iso.xml    # Path to config file
	DEPENDS psonellm system.cnf
)

# Copies the CD image into image/, next to build/. Copied rather than moved:
# ninja tracks build/psonellm.bin, so moving it would force a rebuild every time.
set(IMAGE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/image)
add_custom_command(
	OUTPUT  ${IMAGE_DIR}/psonellm.bin ${IMAGE_DIR}/psonellm.cue
	COMMAND ${CMAKE_COMMAND} -E make_directory ${IMAGE_DIR}
	COMMAND ${CMAKE_COMMAND} -E copy
		${CMAKE_CURRENT_BINARY_DIR}/psonellm.bin
		${CMAKE_CURRENT_BINARY_DIR}/psonellm.cue
		${IMAGE_DIR}
	DEPENDS
		${CMAKE_CURRENT_BINARY_DIR}/psonellm.bin
		${CMAKE_CURRENT_BINARY_DIR}/psonellm.cue
	VERBATIM
)
add_custom_target(image ALL DEPENDS ${IMAGE_DIR}/psonellm.bin ${IMAGE_DIR}/psonellm.cue)
add_dependencies(image iso)
